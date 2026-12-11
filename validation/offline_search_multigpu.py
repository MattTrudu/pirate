"""Focused two-device check against a completed independent single-device run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cupy as cp

from pirate_frb.OfflineSearch import run_offline_search
from validation.offline_search_gpu import compare_catalogs, read_catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline_dir.resolve()
    baseline_report = json.loads((baseline / 'result.json').read_text())
    assert baseline_report['result'] == 'PASS'
    assert baseline_report['legacy_reference_matches'], 'Baseline must include the independent legacy path'
    for name in ('observation.asdf', 'dedispersion.yml', 'grouper.yml', 'streaming.asdf'):
        assert (baseline / name).is_file(), f'Missing baseline product: {name}'
    visible = int(cp.cuda.runtime.getDeviceCount())
    assert visible >= 2, f'Two visible devices are required, found {visible}'
    hardware = []
    for device in range(visible):
        properties = cp.cuda.runtime.getDeviceProperties(device)
        name = properties['name']
        if isinstance(name, bytes):
            name = name.decode()
        hardware.append(dict(device_id=device, name=name,
            global_memory_bytes=int(properties['totalGlobalMem']),
            multiprocessors=int(properties['multiProcessorCount']),
            compute_capability=[int(properties['major']), int(properties['minor'])]))
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    output = folder / 'two-gpus.asdf'
    run_offline_search(baseline / 'observation.asdf', baseline / 'dedispersion.yml',
                       baseline / 'grouper.yml', output, gpus='0,1')
    elapsed = time.perf_counter() - started
    combined = read_catalog(output)
    compare_catalogs(read_catalog(baseline / 'streaming.asdf'), combined)
    descriptors = combined['metadata']['offline_search_execution']['assignments']
    used = sorted({int(item['gpu_id']) for item in descriptors})
    assert used == [0, 1], f'Both GPU workers must execute an assignment; used {used}'
    assert combined['metadata']['processing']['complete']
    report = dict(result='PASS', baseline_directory=str(baseline),
        baseline_validation='single-device, saved maps, prefix, independent legacy reference, regressions',
        visible_gpu_count=visible, requested_gpus=[0, 1], used_gpus=used,
        catalogue_matches_independent_baseline=True,
        detected_events=len(combined['events']['event_id']), wall_seconds=elapsed,
        hardware=hardware,
        assignments=[{key: item[key] for key in (
            'assignment_index', 'gpu_id', 'beam_ids', 'effective_slots', 'beams_per_batch',
            'num_active_batches', 'timings', 'memory', 'timing_scope')}
            for item in descriptors])
    (folder / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
