"""CPU checks of worker buffer ownership, dummy exclusion and failures.

Numerical GPU integration is tested separately in Slurm. This fake producer
requires map consumption before release and bounds unreleased batches by A.
"""
from contextlib import contextmanager, nullcontext
import importlib.util
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import numpy as np

PREFIX = '_offline_search_gpu_orchestration'
spec = importlib.util.spec_from_file_location(PREFIX + '.engine',
    Path(__file__).parents[1] / 'OfflineSearchGpu.py')
engine_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine_module)


class WorkerOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.input = self.folder / 'input.asdf'
        self.input.write_bytes(b'unchanged fixture')
        self.output = self.folder / 'candidate.asdf'
        self.state = NS(submitted=[], released=[], reads=[], processors=[], maps=[],
                        engines=[], sources=[], writes=[], transfers=0,
                        fail_grouping=False, mutate_input=False)

    def execute(self, *, max_chunks=None, save=False):
        state, test = self.state, self

        class Config:
            beams_per_batch, num_active_batches, beams_per_gpu = 2, 2, 4
            time_samples_per_chunk = 256

            @classmethod
            def from_yaml(cls, filename):
                return cls()

            def to_yaml_string(self):
                return 'beams_per_gpu: 4\nbeams_per_batch: 2\n'

        class Source:
            def __init__(self, filename):
                self.filename = str(filename)
                self.ntime, self.nfreq, self.sample_ns = 1024, 2, 1000000
                self.time_unix_ns_twice = 2000000000001000000
                self.header, self.beams = {'processing': {}}, {9: {'beam_id': 9}}
                self.observation, self.closed = self, False
                state.sources.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def read_quantized(self, start, stop, beam_ids):
                test.assertEqual(tuple(beam_ids), (9,))
                state.reads.append((start, stop, tuple(beam_ids)))
                if state.mutate_input:
                    test.input.write_bytes(b'input changed during read')
                return NS(data=np.ones((1, 2, 128), np.uint8),
                          scales_offsets=np.ones((1, 2, 1, 2), np.float16))

            def frame_view(self, beam, chunk, size):
                return NS(beam_id=beam, time_chunk_index=chunk, observation_metadata={})

        class Processor:
            def __init__(self, ids):
                self.ids, self.chunks, self.finished = tuple(ids), [], None
                state.processors.append(self)

            def process_chunk(self, snr, argmax, chunk):
                test.assertIsNotNone(state.engines[-1].dd.live_output)
                test.assertEqual(self.ids, (9,))
                test.assertEqual(snr[0].shape, (1, 2, 4))
                test.assertEqual(argmax[0].shape, (1, 2, 4))
                if state.fail_grouping:
                    raise ValueError('grouping fixture failure')
                self.chunks.append(chunk)

            def finish(self, *, physical_end):
                self.finished = physical_end

        class Producer:
            Dcores = [1]
            live_output = None

            @contextmanager
            def get_output(self, seq, *, stream):
                test.assertIsNone(self.live_output)
                test.assertEqual(seq, len(state.released))
                self.live_output = seq
                try:
                    yield NS(ichunk_zero_based=seq // 2, ibeam=(seq % 2) * 2,
                        out_max=[np.ones((2, 2, 4), np.float32)],
                        out_argmax=[np.zeros((2, 2, 4), np.uint32)])
                finally:
                    state.released.append(seq)
                    self.live_output = None

        class FakeEngine:
            def __init__(self, source, config, grouping, assignment, gpu_id):
                self.config = config
                self.batch, self.active, self.nbatches = 2, 2, 2
                self.nfreq, self.nt_in = 2, 256
                self.memory = {'estimated_combined_bytes': 1}
                self.plan = NS(to_yaml_string=lambda: 'plan: fixture\n')
                self.setup = NS(processor=lambda ids, start, callback: Processor(ids))
                self.dd, self.closed = Producer(), False
                state.engines.append(self)

            def submit(self, seq, packed, coefficients):
                test.assertLess(len(state.submitted) - len(state.released), self.active)
                test.assertIsNone(self.dd.live_output)
                test.assertEqual(seq, len(state.submitted))
                if seq % 2 == 0:
                    test.assertTrue(np.all(packed[0] == 1))
                    test.assertTrue(np.all(coefficients[0] == 1))
                else:
                    test.assertTrue(np.all(packed == 0x88))
                    test.assertTrue(np.all(coefficients == 0))
                test.assertTrue(np.all(packed[1] == 0x88))
                test.assertTrue(np.all(coefficients[1] == 0))
                state.submitted.append(seq)

            def sample_memory(self):
                pass

            def close(self):
                self.closed = True

        class Recorder:
            def __init__(self, *args, **kwargs):
                pass

            def consume(self, *args):
                pass

            def write(self, path, processors, *, complete):
                state.writes.append((list(processors), complete))
                Path(path).write_bytes(b'compact fixture catalogue')

        def transfer(array):
            state.transfers += 1
            return array.copy()

        def write_map(path, source_path, frame, producer, snr, argmax, **kwargs):
            state.maps.append((Path(path).name, frame.beam_id, frame.time_chunk_index,
                               dict(frame.observation_metadata)))

        def module(**values):
            result = ModuleType('test_stub')
            result.__dict__.update(values)
            return result

        stream = NS(synchronize=lambda: None)
        grouping = NS(execution=NS(beam_batch_size=2))
        dependencies = {
            PREFIX: module(__path__=[]),
            'cupy': module(cuda=NS(Device=lambda gpu: nullcontext(),
                                  get_current_stream=lambda: stream),
                           asnumpy=transfer,
                           get_default_memory_pool=lambda: NS(free_all_blocks=lambda: None)),
            PREFIX + '.pirate_pybind11': module(DedispersionConfig=Config),
            PREFIX + '.GrouperConfig': module(load_grouper_config=lambda path: grouping),
            PREFIX + '.GrouperPipeline': module(CatalogRecorder=Recorder),
            PREFIX + '.ArgmaxMetadata': module(ARGMAX_ENCODING='fixture'),
            PREFIX + '.OfflineSearchSource': module(ObservationSource=Source),
            PREFIX + '.run_offline_dedisperser': module(_write_snr_asdf=write_map),
            PREFIX + '.utils': module(atomic_print=lambda *args: None),
        }
        assignment = NS(index=0, beam_ids=(9,), effective_slots=4)
        with patch.dict(sys.modules, dependencies), patch.object(engine_module, 'AssignmentDedisperser', FakeEngine):
            return engine_module.process_assignment(self.input, 'dedisp.yml', 'group.yml', assignment, 0,
                max_chunks=max_chunks, maps_dir=self.folder/'maps' if save else None,
                result_path=self.output)

    def test_active_queue_real_only_views_and_no_map_transfer(self):
        result = self.execute()
        self.assertEqual(self.state.submitted, list(range(8)))
        self.assertEqual(self.state.released, list(range(8)))
        self.assertEqual(len(self.state.processors), 1)
        self.assertEqual(self.state.processors[0].chunks, [0, 1, 2, 3])
        self.assertIs(self.state.processors[0].finished, True)
        self.assertEqual(self.state.transfers, 0)
        self.assertEqual(len(self.state.reads), 4)
        self.assertEqual(result['beam_ids'], [9])
        self.assertEqual(result['effective_slots'], 4)
        self.assertTrue(self.state.engines[0].closed and self.state.sources[0].closed)

    def test_prefix_saved_maps_have_only_real_beams_and_true_end_provenance(self):
        result = self.execute(max_chunks=2, save=True)
        self.assertEqual(self.state.submitted, list(range(4)))
        self.assertIs(self.state.processors[0].finished, False)
        self.assertEqual([row[0] for row in self.state.maps],
                         ['frame_b9_t0_snrmap.asdf', 'frame_b9_t1_snrmap.asdf'])
        for _, beam, chunk, source in self.state.maps:
            self.assertEqual(source['total_input_chunks'], 4)
            self.assertEqual(source['processed_input_chunks'], 2)
            self.assertIs(source['complete_observation'], False)
        self.assertFalse(result['complete'])
        self.assertEqual(self.state.transfers, 4)

    def test_grouping_failure_releases_output_closes_worker_and_writes_no_catalogue(self):
        self.state.fail_grouping = True
        with self.assertRaisesRegex(RuntimeError, 'GPU 0.*assignment 0.*grouping fixture failure'):
            self.execute()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.state.released, [0])
        self.assertTrue(self.state.engines[0].closed and self.state.sources[0].closed)

    def test_changed_source_is_rejected_before_catalogue_publication(self):
        self.state.mutate_input = True
        with self.assertRaisesRegex(RuntimeError, 'Input observation changed'):
            self.execute()
        self.assertFalse(self.output.exists())
        self.assertTrue(self.state.engines[0].closed)

    def test_close_selects_owner_device_after_caller_context_unwinds(self):
        active, events = [0], []

        @contextmanager
        def device(gpu):
            previous = active[0]
            active[0] = gpu
            events.append(('enter', gpu))
            try:
                yield
            finally:
                events.append(('exit', gpu))
                active[0] = previous

        def synchronize():
            self.assertEqual(active[0], 3)
            events.append(('sync', active[0]))

        engine = engine_module.AssignmentDedisperser.__new__(engine_module.AssignmentDedisperser)
        engine.cp = NS(cuda=NS(Device=device,
                              get_current_stream=lambda: NS(synchronize=synchronize)))
        engine.closed = False
        engine.gpu_id = 3
        engine.dd = engine.raw_gpu = engine.coefficients_gpu = object()
        engine.close()
        engine.close()  # Cleanup remains idempotent.
        self.assertEqual(events, [('enter', 3), ('sync', 3), ('exit', 3)])
        self.assertEqual(active[0], 0)
        self.assertIsNone(engine.dd)
        self.assertIsNone(engine.raw_gpu)
        self.assertIsNone(engine.coefficients_gpu)


if __name__ == '__main__':
    unittest.main()
