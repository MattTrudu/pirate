"""Offline worker scheduling and deterministic compact-catalogue assembly."""
from copy import deepcopy
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import tempfile
import time
import traceback


def _worker(tasks, results, gpu_id, settings, initial_assignment):
    """Spawn target: CUDA state is created only in this fresh process."""
    try:
        from .OfflineSearchGpu import process_assignment
        assignment = initial_assignment
        while True:
            if assignment is None:
                return
            result = process_assignment(
                settings['input'], settings['dedispersion_config'],
                settings['grouper_config'], assignment, gpu_id,
                max_chunks=settings['max_chunks'], maps_dir=settings['maps_dir'],
                result_path=str(Path(settings['scratch']) / f'assignment-{assignment.index:06d}.asdf'),
                verbose=settings['verbose'])
            results.put(('ok', result))
            assignment = tasks.get()
    except BaseException:
        results.put(('error', dict(gpu_id=gpu_id, traceback=traceback.format_exc())))
        raise


def execute_assignments(assignments, gpu_ids, settings):
    """Give whole assignments to available device workers; propagate failures."""
    ctx = mp.get_context('spawn')
    tasks, results = ctx.Queue(), ctx.Queue()
    workers = []
    count = min(len(gpu_ids), len(assignments))
    try:
        for assignment in assignments[count:]:
            tasks.put(assignment)
        for _ in range(count):
            tasks.put(None)
        for gpu_id, initial in zip(gpu_ids[:count], assignments[:count]):
            process = ctx.Process(target=_worker, args=(tasks, results, gpu_id, settings, initial))
            process.start()
            workers.append(process)
        completed = {}
        while len(completed) < len(assignments):
            try:
                status, result = results.get(timeout=0.25)
            except queue.Empty:
                failed = [p for p in workers if p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError('Offline GPU worker exited unsuccessfully: ' +
                                       ', '.join(f'pid={p.pid}, exit={p.exitcode}' for p in failed))
                if all(not p.is_alive() for p in workers):
                    raise RuntimeError('Offline workers stopped without returning every assignment')
                continue
            if status != 'ok':
                raise RuntimeError(f"Offline GPU {result['gpu_id']} failed:\n{result['traceback']}")
            index = int(result['assignment_index'])
            if index in completed or index not in range(len(assignments)):
                raise RuntimeError(f'Unexpected or duplicate assignment result: {index}')
            completed[index] = result
            print(f"Completed assignment {index}: GPU {result['gpu_id']}, "
                  f"beams {list(assignments[index].beam_ids)}", flush=True)
        for process in workers:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f'Offline worker pid={process.pid} exited {process.exitcode}')
        return [completed[index] for index in range(len(assignments))]
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
        for process in workers:
            process.join()
        tasks.close()
        results.close()


def merge_catalogues(descriptors, output, *, source_observation, execution):
    """Merge validated host tables in assignment order, remapping all IDs."""
    import asdf
    import numpy as np
    from .OfflineProducer import canonical_producer_key
    from .TriggerCatalog import (CatalogBatch, validate_trigger_catalog_tree,
                                 write_trigger_catalog)

    batches, coverage, startup, windows, producers = [], [], [], [], []
    event_offset = candidate_offset = window_offset = 0
    metadata = None
    reference = None
    complete = True
    real_beams = set()
    for descriptor in sorted(descriptors, key=lambda item: int(item['assignment_index'])):
        with asdf.open(descriptor['path'], lazy_load=False) as af:
            tree = af.tree
            validate_trigger_catalog_tree(tree)
            md = tree['metadata']
            producer = md['producer']
            key = canonical_producer_key(**{name: producer[name] for name in
                ('config_yaml', 'plan_yaml', 'dcores', 'argmax_encoding')})
            process_key = {k: v for k, v in md['processing'].items() if k != 'complete'}
            if metadata is None:
                metadata = deepcopy(dict(md))
                reference = (key, process_key)
            elif (key, process_key) != reference:
                raise ValueError('Worker scientific producer or grouping metadata disagree')
            events = {k: np.array(v, copy=True) for k, v in tree['events'].items()}
            members = {k: np.array(v, copy=True) for k, v in tree['members'].items()}
            events['event_id'] += event_offset
            events['representative_candidate_id'] += candidate_offset
            members['event_id'] += event_offset
            members['candidate_id'] += candidate_offset
            events['grouping_window_id'] += window_offset
            members['grouping_window_id'] += window_offset
            batches.append(CatalogBatch(events, members))
            beam_ids = [int(row['beam_id']) for row in md['startup_by_beam']]
            if real_beams.intersection(beam_ids):
                raise ValueError('A real beam occurs in multiple worker results')
            real_beams.update(beam_ids)
            coverage.extend(zip(map(int, tree['coverage']['beam_id']),
                                map(int, tree['coverage']['source_chunk_index'])))
            startup.extend(deepcopy(md['startup_by_beam']))
            for window in md['grouping_windows']:
                window = deepcopy(dict(window))
                window['grouping_window_id'] = int(window['grouping_window_id']) + window_offset
                windows.append(window)
            producers.append(dict(producer_id=len(producers), beam_ids=beam_ids,
                                  assignment_index=int(descriptor['assignment_index']),
                                  **deepcopy(dict(producer))))
            complete &= bool(md['processing']['complete'])
            event_offset += len(events['event_id'])
            candidate_offset += len(members['candidate_id'])
            window_offset = len(windows)
    if metadata is None:
        raise ValueError('No worker catalogues to merge')
    metadata['startup_by_beam'] = startup
    metadata['grouping_windows'] = windows
    metadata['processing']['complete'] = complete
    metadata['producer_assignments'] = producers
    metadata['source_observation'] = deepcopy(source_observation)
    metadata['offline_search_execution'] = deepcopy(execution)
    metadata.pop('offline_search_assignment', None)
    return write_trigger_catalog(output, batches, coverage=coverage, metadata=metadata)


def _check_map_directory(path):
    """An overwrite applies only to an owned directory of known map products."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f'Map output must be a real directory: {path}')
    pattern = re.compile(r'frame_b\d+_t\d+_snrmap\.asdf')
    if any(not p.is_file() or p.is_symlink() or not pattern.fullmatch(p.name)
           for p in path.iterdir()):
        raise ValueError(f'Refusing to replace unrelated contents in map directory: {path}')


def run_offline_search(input_path, dedispersion_config, grouper_config, output, *,
                       gpus='0', save_maps=False, max_chunks=None,
                       overwrite=False, verbose=False):
    """Validate first, execute bounded GPU assignments, publish one catalogue."""
    from .OfflineSearchInput import (validate_observation, validate_gpu_ids,
                                    validate_output_paths)
    from .GrouperConfig import load_grouper_config
    from .pirate_pybind11 import DedispersionConfig

    started = time.perf_counter()
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks <= 0):
        raise ValueError('max_chunks must be a positive integer')
    config = DedispersionConfig.from_yaml(str(dedispersion_config))
    grouping = load_grouper_config(str(grouper_config))
    info = validate_observation(input_path, config, grouping)
    gpu_ids = validate_gpu_ids(gpus)
    output = Path(output).expanduser().absolute()
    maps = validate_output_paths(input_path, output, save_maps=save_maps, overwrite=overwrite,
                                protected_paths=(dedispersion_config, grouper_config))
    if save_maps:
        _check_map_directory(maps)
    # Resource discovery follows scientific/config preflight; workers own contexts.
    import ksgpu
    gpu_ids = validate_gpu_ids(gpus, visible_count=ksgpu.get_cuda_num_devices())
    watched = [Path(path).resolve() for path in (input_path, dedispersion_config, grouper_config)]
    def stamps():
        return [(p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in watched]
    original_stamps = stamps()
    output.parent.mkdir(parents=True, exist_ok=True)
    for assignment in info.assignments:
        print(f'Assignment {assignment.index}: {list(assignment.beam_ids)}, '
              f'{assignment.effective_slots} slots, {assignment.dummy_slots} dummy, '
              f'batch={assignment.beams_per_batch}, active={assignment.num_active_batches}', flush=True)
    with tempfile.TemporaryDirectory(prefix='.' + output.stem + '.offline-', dir=output.parent) as folder:
        scratch = Path(folder)
        staged_maps = scratch / 'maps'
        if save_maps:
            staged_maps.mkdir()
        settings = dict(input=str(Path(input_path).resolve()),
            dedispersion_config=str(Path(dedispersion_config).resolve()),
            grouper_config=str(Path(grouper_config).resolve()),
            max_chunks=max_chunks, maps_dir=str(staged_maps) if save_maps else None,
            scratch=str(scratch), verbose=bool(verbose))
        descriptors = execute_assignments(info.assignments, gpu_ids, settings)
        if stamps() != original_stamps:
            raise RuntimeError('Input observation or configuration changed during the search')
        execution = dict(gpu_ids=list(gpu_ids), max_chunks=max_chunks,
                         requested_beams_per_gpu=int(config.beams_per_gpu),
                         beams_per_batch=int(config.beams_per_batch),
                         num_active_batches=int(config.num_active_batches),
                         save_maps=bool(save_maps),
                         assignments=[{k:v for k,v in d.items() if k != 'path'} for d in descriptors],
                         elapsed_before_catalogue_s=time.perf_counter()-started)
        staged_catalogue = scratch / 'candidates.asdf'
        merge_catalogues(descriptors, staged_catalogue,
                         source_observation=dict(filename=info.filename, **info.metadata),
                         execution=execution)
        backup = scratch / 'previous_maps'
        published_maps = False
        try:
            if save_maps:
                _check_map_directory(maps)
                if maps.exists():
                    if not overwrite:
                        raise FileExistsError(f'Map output already exists: {maps}')
                    os.rename(maps, backup)
                os.rename(staged_maps, maps)
                published_maps = True
            if overwrite:
                os.replace(staged_catalogue, output)
            else:
                # Atomic no-clobber commit point; safe against concurrent writers.
                os.link(staged_catalogue, output)
                staged_catalogue.unlink()
        except BaseException:
            if published_maps:
                os.rename(maps, staged_maps)
            if backup.exists():
                os.rename(backup, maps)
            raise
    print(f'Completed {output}: {len(info.beam_ids)} real beams, '
          f'{min(info.nchunks, max_chunks) if max_chunks else info.nchunks} input chunks/beam, '
          f'{time.perf_counter()-started:.3f} s total', flush=True)
    return str(output)
