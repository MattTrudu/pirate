"""Direct, bounded GPU dedispersion and grouping for one beam assignment.

Full maps stay on the producer's GPU unless saving them is requested. Only
compact candidate tables leave a worker. CUDA setup happens in the worker.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import gc
import os
import resource
import tempfile
import time

import numpy as np


def _field(assignment, name):
    return assignment[name] if isinstance(assignment, dict) else getattr(assignment, name)


def _stamp(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def grouping_reserve_bytes(plan, real_beams, batch, halo_size, geometries):
    """Map/tail workspace estimate; candidate-sized allocations are additional."""
    snr_bytes = np.dtype(plan.config.dtype).itemsize
    one_map = sum(int(t.ndm_out) * int(t.nt_out) * (snr_bytes + 4) for t in plan.trees)
    tails = sum(int(g.ndm) * min(int(halo_size) * int(g.time_radius), int(g.ntime))
                * (snr_bytes + 4) for g in geometries) * int(real_beams)
    return max(64 << 20, 8 * int(batch) * one_map + 2 * tails)


class AssignmentDedisperser:
    """Fixed B/A producer with an effective (possibly dummy-padded) capacity."""

    def __init__(self, source, config, grouping, assignment, gpu_id):
        import cupy as cp
        import ksgpu
        from .pirate_pybind11 import DedispersionPlan
        from .GpuDedisperser import GpuDedisperser
        from .core import BumpAllocator, CudaStreamPool
        from .kernels import GpuDequantizationKernel
        from .GrouperPipeline import GrouperSetup

        self.cp = cp
        self.source = source
        self.beam_ids = tuple(int(x) for x in _field(assignment, 'beam_ids'))
        self.gpu_id = int(gpu_id)
        self.config = config.clone()
        self.config.beams_per_gpu = int(_field(assignment, 'effective_slots'))
        self.config.validate()
        self.batch = int(self.config.beams_per_batch)
        self.active = int(self.config.num_active_batches)
        self.nbatches = int(self.config.beams_per_gpu) // self.batch
        self.plan = DedispersionPlan(self.config)
        self.nfreq, self.nt_in = int(self.plan.nfreq), int(self.plan.nt_in)
        self.trees = list(self.plan.trees)
        self.ntrees = len(self.trees)
        self.dtype = self.config.dtype
        self.time_sample_ms = self.config.time_sample_ms
        if self.nt_in % 256:
            raise ValueError('Input chunk length must be divisible by 256')
        self.stream_pool = CudaStreamPool(self.active)
        self.dd = GpuDedisperser(self.plan, self.stream_pool,
            cuda_device_id=self.gpu_id, num_consumers=1,
            nbatches_out=self.active, nbatches_wt=self.active, initial_chunk=0)
        self.setup = GrouperSetup(self.plan, list(self.dd.Dcores), grouping,
                                  cuda_device_id=self.gpu_id)
        scratch = self.active * self.batch * self.nfreq * (self.nt_in // 2 + (self.nt_in // 256) * 4)
        dd_bytes = int(self.dd.resource_tracker.get_gmem_footprint())
        reserve = grouping_reserve_bytes(self.plan, len(self.beam_ids), self.batch,
            grouping.grouping.halo_size, self.setup.geometries)
        free, total = cp.cuda.runtime.memGetInfo()
        required = dd_bytes + scratch + reserve
        self.memory = dict(device_total_bytes=int(total), free_before_buffers_bytes=int(free),
            dedispersion_gpu_bytes=dd_bytes,
            dedispersion_host_bytes=int(self.dd.resource_tracker.get_hmem_footprint()),
            quantized_scratch_bytes=scratch, grouping_reserve_bytes=reserve,
            estimated_combined_bytes=required,
            grouping_reserve_scope='map/tail workspace estimate; data-dependent candidate allocations are additional',
            peak_cupy_used_bytes=0, peak_cupy_reserved_bytes=0)
        if required > free:
            raise RuntimeError(f'GPU {gpu_id}: estimated combined dedispersion/grouping buffers '
                f'need {required} bytes but only {free} bytes are free '
                f'(effective beams={self.config.beams_per_gpu}, batch={self.batch}, '
                f'active batches={self.active}); configuration was not changed')
        self._gpu_alloc = BumpAllocator(ksgpu.af_gpu | ksgpu.af_zero, -1)
        self._host_alloc = BumpAllocator(ksgpu.af_rhost | ksgpu.af_zero, -1)
        self.dd.allocate(self._gpu_alloc, self._host_alloc)
        variance = np.ascontiguousarray(source.metadata(self.beam_ids).get_channel_variances(),
                                         dtype=np.float64)
        self.dd.fill_analytic_weights(variance)
        self.dqk = GpuDequantizationKernel(self.dtype, self.batch, self.nfreq, self.nt_in)
        self.raw_gpu = cp.empty((self.active, self.batch, self.nfreq, self.nt_in // 2), dtype=cp.uint8)
        self.coefficients_gpu = cp.empty((self.active, self.batch, self.nfreq, self.nt_in // 256, 2),
                                         dtype=cp.float16)
        self.next_input = 0
        self.closed = False
        self.sample_memory()

    def sample_memory(self):
        pool = self.cp.get_default_memory_pool()
        self.memory['peak_cupy_used_bytes'] = max(self.memory['peak_cupy_used_bytes'], pool.used_bytes())
        self.memory['peak_cupy_reserved_bytes'] = max(self.memory['peak_cupy_reserved_bytes'], pool.total_bytes())

    def submit(self, seq, packed, coefficients):
        if seq != self.next_input:
            raise ValueError(f'Nonconsecutive producer input {seq}; expected {self.next_input}')
        stream = self.cp.cuda.get_current_stream()
        slot = seq % self.active
        with self.dd.get_input(seq, stream=stream) as array:
            self.raw_gpu[slot].set(packed, stream=stream)
            self.coefficients_gpu[slot].set(coefficients, stream=stream)
            self.dqk.launch(array, self.coefficients_gpu[slot], self.raw_gpu[slot], stream=stream)
        self.next_input += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        # An exception may have unwound the caller's Device context already.
        # Synchronize the owning device, including on a nonzero-GPU failure.
        with self.cp.cuda.Device(self.gpu_id):
            self.cp.cuda.get_current_stream().synchronize()
            # Keep allocators/streams alive until the native producer stops.
            self.dd = None
            self.raw_gpu = self.coefficients_gpu = None


def process_assignment(input_path, config_filename, grouper_filename, assignment,
                       gpu_id, *, max_chunks=None, maps_dir=None,
                       result_path=None, verbose=False):
    """Search an assignment and spool a valid compact candidate catalogue.

    Return a small pickle-safe descriptor, never native handles or GPU arrays.
    Stage timings are host wall times, including waits, rather than isolated
    CUDA kernel measurements. No full-map host transfers occur without saving.
    """
    import cupy as cp
    from .pirate_pybind11 import DedispersionConfig
    from .GrouperConfig import load_grouper_config
    from .GrouperPipeline import CatalogRecorder
    from .ArgmaxMetadata import ARGMAX_ENCODING
    from .OfflineSearchSource import ObservationSource
    from .run_offline_dedisperser import _write_snr_asdf
    from .utils import atomic_print

    started = time.perf_counter()
    assignment_index = int(_field(assignment, 'index'))
    ids = tuple(int(x) for x in _field(assignment, 'beam_ids'))
    config = DedispersionConfig.from_yaml(str(config_filename))
    grouping = load_grouper_config(grouper_filename)
    if int(config.beams_per_batch) != int(grouping.execution.beam_batch_size):
        raise ValueError('Dedispersion and grouping batch sizes must match')
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks < 1):
        raise ValueError('max_chunks must be a positive integer')
    before = _stamp(input_path)
    engine = None
    current = 'initialization'
    timings = dict(startup_s=0., reading_s=0., input_submission_s=0.,
                   output_grouping_s=0., map_writing_s=0.,
                   grouping_finalization_s=0., catalogue_writing_s=0.)
    maps = None if maps_dir is None else Path(maps_dir)
    if maps is not None:
        maps.mkdir(parents=True, exist_ok=True)
    if result_path is None:
        descriptor, generated_path = tempfile.mkstemp(prefix='pirate-assignment-', suffix='.asdf')
        os.close(descriptor)
        result_path = generated_path
    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with cp.cuda.Device(int(gpu_id)), ObservationSource(input_path) as source:
            if source.ntime % int(config.time_samples_per_chunk):
                raise ValueError('Observation length must contain complete unpadded input chunks')
            engine = AssignmentDedisperser(source, config, grouping, assignment, gpu_id)
            real_chunks = source.ntime // engine.nt_in
            chunks = real_chunks if max_chunks is None else min(max_chunks, real_chunks)
            complete = chunks == real_chunks
            recorder = CatalogRecorder(engine.setup,
                config_yaml=engine.config.to_yaml_string(), plan_yaml=engine.plan.to_yaml_string(),
                argmax_encoding=ARGMAX_ENCODING, pipeline='offline')
            batch_ids = [ids[first:first + engine.batch]
                         for first in range(0, int(engine.config.beams_per_gpu), engine.batch)]
            processors = [engine.setup.processor(real_ids, 0,
                lambda window, real_ids=real_ids: recorder.consume(real_ids, window))
                if real_ids else None for real_ids in batch_ids]
            cp.cuda.get_current_stream().synchronize()
            timings['startup_s'] = time.perf_counter() - started
            processing_start = time.perf_counter()
            progress_at = processing_start
            pending = deque()

            def consume(seq, chunk, batch):
                nonlocal current
                current = f'chunk {chunk}, batch {batch}, output/grouping'
                tick = time.perf_counter()
                real_ids = batch_ids[batch]
                with engine.dd.get_output(seq, stream=cp.cuda.get_current_stream()) as outputs:
                    if int(outputs.ichunk_zero_based) != chunk or int(outputs.ibeam) != batch * engine.batch:
                        raise RuntimeError('Producer output coordinates differ from the scheduled input')
                    if real_ids:
                        count = len(real_ids)
                        snr = [array[:count] for array in outputs.out_max]
                        argmax = [array[:count] for array in outputs.out_argmax]
                        processors[batch].process_chunk(snr, argmax, chunk)
                        if maps is not None:
                            write_start = time.perf_counter()
                            for local, beam in enumerate(real_ids):
                                frame = source.frame_view(beam, chunk, engine.nt_in)
                                frame.observation_metadata.update(total_input_chunks=real_chunks,
                                    processed_input_chunks=chunks, complete_observation=complete)
                                _write_snr_asdf(str(maps / f'frame_b{beam}_t{chunk}_snrmap.asdf'),
                                    source.filename, frame, engine,
                                    [cp.asnumpy(array[local]) for array in snr],
                                    [cp.asnumpy(array[local]) for array in argmax],
                                    producer_start_time_chunk_index=0)
                            timings['map_writing_s'] += time.perf_counter() - write_start
                    engine.sample_memory()
                timings['output_grouping_s'] += time.perf_counter() - tick

            for chunk in range(chunks):
                for batch, real_ids in enumerate(batch_ids):
                    current = f'chunk {chunk}, batch {batch}, reading/input'
                    tick = time.perf_counter()
                    if len(real_ids) == engine.batch:
                        block = source.observation.read_quantized(chunk * engine.nt_in,
                            (chunk + 1) * engine.nt_in, beam_ids=real_ids)
                        packed, coefficients = block.data, block.scales_offsets
                    else:
                        packed = np.full((engine.batch, engine.nfreq, engine.nt_in // 2), 0x88, np.uint8)
                        coefficients = np.zeros((engine.batch, engine.nfreq, engine.nt_in // 256, 2), np.float16)
                        if real_ids:
                            block = source.observation.read_quantized(chunk * engine.nt_in,
                                (chunk + 1) * engine.nt_in, beam_ids=real_ids)
                            packed[:len(real_ids)] = block.data
                            coefficients[:len(real_ids)] = block.scales_offsets
                    timings['reading_s'] += time.perf_counter() - tick
                    seq = chunk * engine.nbatches + batch
                    tick = time.perf_counter()
                    engine.submit(seq, packed, coefficients)
                    timings['input_submission_s'] += time.perf_counter() - tick
                    pending.append((seq, chunk, batch))
                    if len(pending) >= engine.active:
                        consume(*pending.popleft())
                now = time.perf_counter()
                if verbose or now - progress_at >= 30:
                    atomic_print(f'GPU {gpu_id} assignment {assignment_index}: '
                                 f'{chunk + 1}/{chunks} input chunks submitted; '
                                 f'{len(ids)} real beams, {engine.config.beams_per_gpu - len(ids)} dummy slots')
                    progress_at = now
            while pending:
                consume(*pending.popleft())
            tick = time.perf_counter()
            for processor in processors:
                if processor is not None:
                    processor.finish(physical_end=complete)
            cp.cuda.get_current_stream().synchronize()
            timings['grouping_finalization_s'] = time.perf_counter() - tick
            timings['processing_s'] = time.perf_counter() - processing_start
            engine.sample_memory()
            memory = dict(engine.memory,
                host_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            producer = dict(config_yaml=engine.config.to_yaml_string(),
                requested_config_yaml=config.to_yaml_string(), plan_yaml=engine.plan.to_yaml_string(),
                dcores=[int(x) for x in engine.dd.Dcores], argmax_encoding=ARGMAX_ENCODING)
            source_metadata = dict(filename=source.filename, ntime_unpadded=source.ntime,
                sample_ns=source.sample_ns, first_bin_unix_ns_twice=source.time_unix_ns_twice,
                sequence_clock='observation_local_bin_edges',
                beams=[source.beams[beam] for beam in ids],
                processing=source.header.get('processing', {}))
            if _stamp(input_path) != before:
                raise RuntimeError('Input observation changed during the search')
            current = 'catalogue writing'
            tick = time.perf_counter()
            recorder.write(result_path, [processor for processor in processors if processor is not None],
                           complete=complete)
            timings['catalogue_writing_s'] = time.perf_counter() - tick
            descriptor = dict(path=str(result_path.resolve()), assignment_index=assignment_index,
                gpu_id=int(gpu_id), beam_ids=list(ids),
                effective_slots=int(engine.config.beams_per_gpu),
                beams_per_batch=engine.batch, num_active_batches=engine.active,
                chunks_processed=chunks, total_input_chunks=real_chunks, complete=complete,
                producer=producer, source_observation=source_metadata,
                memory=memory, timings=timings,
                timing_scope='host wall time; output_grouping_s includes output waits and optional map writing')
            engine.close()
            engine = None
            del processors, recorder
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            timings['total_s'] = time.perf_counter() - started
            return descriptor
    except Exception as exc:
        raise RuntimeError(f'GPU {gpu_id}, assignment {assignment_index}, beams {list(ids)}, '
                           f'{current}: {exc}') from exc
    finally:
        if engine is not None:
            engine.close()


__all__ = ['AssignmentDedisperser', 'grouping_reserve_bytes', 'process_assignment']
