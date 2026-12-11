"""Allocated-GPU end-to-end checks; fixtures/products stay outside the checkout."""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import inspect
import json
from pathlib import Path
import shutil
import time

import asdf
import cupy as cp
import ksgpu
import numpy as np
import yaml

from intensity_search_tools.io.pirate_asdf import PirateObservationWriter
from pirate_frb import DedispersionPlan
from pirate_frb.core import XEngineMetadata, AssembledFrame
from pirate_frb.OfflineMapReader import OfflineMapReader
from pirate_frb.OfflineSearch import run_offline_search, execute_assignments
from pirate_frb.OfflineSearchInput import validate_observation
from pirate_frb.GrouperConfig import load_grouper_config
from pirate_frb.OfflineSearchSource import ObservationSource
from pirate_frb.TriggerCatalog import validate_trigger_catalog_tree
from pirate_frb.run_offline_dedisperser import _process_beam
from pirate_frb.run_offline_grouper import run_offline_grouper
from pirate_frb.varmap.tests import _make_test_config


def read_catalog(path):
    with asdf.open(path, lazy_load=False) as af:
        validate_trigger_catalog_tree(af.tree)
        return deepcopy(dict(af.tree))


def compare_catalogs(first, second):
    """Compare physical candidate rows and memberships after canonical ordering."""
    for table_name in ('events', 'members'):
        a, b = first[table_name], second[table_name]
        keys = ('beam_id', 'source_chunk_index', 'tree', 'idm', 'itime', 'argmax_token')
        ai = np.lexsort(tuple(np.asarray(a[key]) for key in reversed(keys)))
        bi = np.lexsort(tuple(np.asarray(b[key]) for key in reversed(keys)))
        assert len(ai) == len(bi), (table_name, len(ai), len(bi))
        for key in keys + ('edge_flags', 'snr', 'dm', 'toa_sample_abs', 'width_samp',
                           'freq_lo_MHz', 'freq_hi_MHz'):
            av, bv = np.asarray(a[key])[ai], np.asarray(b[key])[bi]
            if av.dtype.kind == 'f':
                np.testing.assert_allclose(av, bv, rtol=3e-6, atol=5e-6,
                                           err_msg=f'{table_name}.{key}')
            else:
                np.testing.assert_array_equal(av, bv, err_msg=f'{table_name}.{key}')
        # The membership schema and source provenance are checked by the real
        # validator; these signatures additionally catch changed associations.
        if table_name == 'events':
            np.testing.assert_array_equal(np.asarray(a['member_count'])[ai],
                                          np.asarray(b['member_count'])[bi])
    for name in ('beam_id', 'source_chunk_index'):
        np.testing.assert_array_equal(first['coverage'][name], second['coverage'][name])


def create_fixture(folder):
    config = _make_test_config(6, [2, 1], num_primary_trees=2, max_width=4, nfreq=8)
    config.time_samples_per_chunk = 256
    config.beams_per_gpu = 6
    config.beams_per_batch = 2
    config.num_active_batches = 2
    config.validate()
    plan = DedispersionPlan(config)
    dedispersion = folder / 'dedispersion.yml'
    dedispersion.write_text(config.to_yaml_string())
    grouping_settings = dict(
        peakfinding=dict(snr_threshold=10., dm_reach=2, waist_bins=1),
        grouping=dict(halo_size=2, dm_tolerance=1.5, time_tolerance=1.5),
        execution=dict(beam_batch_size=2, timeout_ms=0, timeout_policy='discard'))
    grouper = folder / 'grouper.yml'
    grouper.write_text(yaml.safe_dump(grouping_settings))
    beam_ids = [2, 5, 9, 12, 30, 41, 80]
    ntime = 6 * 256
    random = np.random.default_rng(212)
    codes = random.integers(-1, 2, size=(len(beam_ids), 8, ntime), dtype=np.int8)
    # A dispersed, narrow pulse spanning the 512-sample input boundary.
    # The S/N comparison is to the independent legacy path, not a claim that
    # a finite trial/profile bank recovers an ideal continuous template S/N.
    centres = np.linspace(400., 800., 9)
    centres = (centres[:-1] + centres[1:]) / 2
    dm = 1.5
    shifts = np.rint(4148.808 * dm * (400.**-2 - centres**-2) / .001).astype(int)
    for frequency, delay in enumerate(shifts):
        codes[0, frequency, 518-delay:522-delay] = 7
        codes[-1, frequency, 1030-delay:1034-delay] = 7
    # A fixed-time flat-spectrum pulse gives an unambiguous DM-near-zero
    # event on another beam, away from the startup region.
    codes[2, :, 1280:1284] = 7
    md = XEngineMetadata.make_fiducial([8], [400., 800.], beam_ids, 1.)
    edge_ns = 1793357959992029490
    md.unix_ns_at_seq_0 = edge_ns
    md.dt_ns_per_seq = 1
    md.seq_per_frb_time_sample = 1_000_000
    md.noise_variance = [2. / 3.]  # Variance of uniform integer {-1,0,1} noise.
    md.validate()
    metadata = dict(sample_ns=1_000_000, time_unix_ns_twice=2*edge_ns+1_000_000,
        ntime_unpadded=ntime, xengine_metadata=yaml.safe_load(md.to_yaml_string()),
        beams=[dict(beam_id=beam, ra_deg=83.6331+.001*beam, dec_deg=22.0145) for beam in beam_ids],
        processing=dict(validation_fixture=True))
    nibbles = codes.astype(np.uint8) & 15
    packed = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    coefficients = np.zeros((8, ntime//256, 2), np.float16)
    coefficients[..., 0] = 1
    path = folder / 'observation.asdf'
    with PirateObservationWriter(path, metadata) as writer:
        for beam in range(len(beam_ids)):
            writer.write_quantized(beam, 0, 0, packed[beam], coefficients)
        writer.finalize()
    return path, dedispersion, grouper, config, beam_ids, grouping_settings


def legacy_reference(folder, source_path, config, grouping_settings):
    reference = folder / 'legacy'
    reference.mkdir()
    with ObservationSource(source_path) as source:
        for beam_id in source.beam_ids:
            metadata = source.metadata([beam_id])
            filenames = []
            for chunk in range(source.ntime // 256):
                raw = source.observation.read_quantized(chunk*256, (chunk+1)*256, beam_ids=[beam_id])
                frame = AssembledFrame.make_uninitialized(metadata, 256, beam_id, chunk)
                np.asarray(frame.data)[:] = raw.data[0]
                np.asarray(frame.scales_offsets)[:] = raw.scales_offsets[0]
                filename = reference / f'frame_b{beam_id}_t{chunk}.asdf'
                frame.write_asdf(str(filename))
                filenames.append(str(filename))
            _process_beam(beam_id, filenames, config, save=True)
    settings = deepcopy(grouping_settings)
    settings['execution']['beam_batch_size'] = 1
    config_path = folder / 'legacy-grouper.yml'
    config_path.write_text(yaml.safe_dump(settings))
    output = folder / 'legacy-candidates.asdf'
    run_offline_grouper(reference, config_path, output=output)
    return read_catalog(output)


def regressions():
    names = ('test_offline_grouper', 'test_offline_grouper_streaming',
             'test_offline_maps_capacity')
    completed = []
    for name in names:
        module = importlib.import_module('pirate_frb.tests.' + name)
        for label, function in inspect.getmembers(module, inspect.isfunction):
            if label.startswith('test_') and function.__module__ == module.__name__:
                function()
                completed.append(name + '.' + label)
    return completed


def preflight_and_worker_failures(folder, source, dedispersion, grouper, config, grouping_settings):
    """Bad inputs fail before device queries; a child failure reaches the parent."""
    from pirate_frb.tests.test_offline_grouper import _rewrite_map
    bad_grouping = deepcopy(grouping_settings)
    bad_grouping['execution']['beam_batch_size'] = 30
    mismatch = folder/'mismatched-grouper.yml'
    mismatch.write_text(yaml.safe_dump(bad_grouping))
    bad_length = folder/'incomplete.asdf'
    shutil.copy2(source, bad_length)
    _rewrite_map(bad_length, lambda tree: tree.update(ntime_unpadded=1535))
    cases = [(source, dedispersion, mismatch, 'Batch-size mismatch'),
             (bad_length, dedispersion, grouper, 'ntime_unpadded')]
    for field, value, message in (('time_sample_ms', 2., 'sampling interval'),
                                  ('zone_nfreq', [7], 'zone_nfreq'),
                                  ('zone_freq_edges', [401., 800.], 'zone_freq_edges')):
        changed = config.clone()
        setattr(changed, field, value)
        filename = folder/f'mismatched-{field}.yml'
        filename.write_text(changed.to_yaml_string())
        cases.append((source, filename, grouper, message))
    original_query = ksgpu.get_cuda_num_devices
    def forbidden_device_query():
        raise AssertionError('Invalid metadata reached GPU availability/allocation')
    try:
        ksgpu.get_cuda_num_devices = forbidden_device_query
        for index, (path, dconfig, gconfig, expected) in enumerate(cases):
            output = folder/f'invalid-{index}.asdf'
            try:
                run_offline_search(path, dconfig, gconfig, output)
            except ValueError as error:
                assert expected in str(error), str(error)
            else:
                raise AssertionError('Invalid input accepted')
            assert not output.exists()
    finally:
        ksgpu.get_cuda_num_devices = original_query
    info = validate_observation(source, config, load_grouper_config(grouper))
    scratch = folder/'failed-worker'
    scratch.mkdir()
    settings = dict(input=str(source), dedispersion_config=str(folder/'missing-config.yml'),
                    grouper_config=str(grouper), max_chunks=None, maps_dir=None,
                    scratch=str(scratch), verbose=False)
    started = time.perf_counter()
    try:
        execute_assignments(info.assignments[:1], (0,), settings)
    except RuntimeError as error:
        assert 'missing-config' in str(error), str(error)
    else:
        raise AssertionError('Spawned worker error did not reach its parent')
    assert time.perf_counter()-started < 120 and not list(scratch.glob('*.asdf'))
    return dict(preflight_rejections=len(cases), worker_failure_propagates=True)


def injected_recoveries(tree, config, beam_ids):
    events = tree['events']
    plan = DedispersionPlan(config)
    result = []
    for beam, expected_time in ((beam_ids[0], 520.), (beam_ids[-1], 1032.)):
        found = []
        for index in np.flatnonzero(np.asarray(events['beam_id']) == beam):
            branch = plan.trees[int(events['tree'][index])]
            time_tolerance = float(plan.nt_in)/int(branch.nt_out) + 8.
            dm_tolerance = max(.1, float(branch.dm_max-branch.dm_min)/int(branch.ndm_out))
            if abs(float(events['toa_sample_abs'][index])-expected_time) <= time_tolerance and (
                    abs(float(events['dm'][index])-1.5) <= dm_tolerance):
                found.append(dict(beam_id=beam, snr=float(events['snr'][index]),
                    dm=float(events['dm'][index]), toa_sample_abs=float(events['toa_sample_abs'][index]),
                    dm_tolerance=dm_tolerance, time_tolerance_samples=time_tolerance))
        assert found, f'Injected pulse missing or outside plan-resolution tolerance on beam {beam}'
        result.append(max(found, key=lambda row: row['snr']))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--skip-legacy', action='store_true')
    parser.add_argument('--skip-regressions', action='store_true')
    args = parser.parse_args()
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=False)
    ksgpu.set_cuda_device(0)
    start = time.perf_counter()
    source, dedispersion, grouper, config, beams, group_settings = create_fixture(folder)
    failures = preflight_and_worker_failures(folder, source, dedispersion, grouper, config, group_settings)
    output = folder / 'streaming.asdf'
    run_offline_search(source, dedispersion, grouper, output, save_maps=True)
    streamed = read_catalog(output)
    assert set(streamed['coverage']['beam_id']) == set(beams)
    assert len(streamed['events']['event_id']) > 0, 'No injected pulse was detected'
    recovered = injected_recoveries(streamed, config, beams)
    assert len(list((folder/'streaming_maps').glob('*_snrmap.asdf'))) == len(beams) * 6
    loader = OfflineMapReader(folder/'streaming_maps')
    assert len(loader.producer_assignments) == 2, 'Final effective capacity was not exercised'
    assert loader.reaches_physical_end(tuple(beams), tuple(range(6)))
    regrouped = folder / 'regrouped.asdf'
    run_offline_grouper(folder/'streaming_maps', grouper, output=regrouped)
    regrouped_tree = read_catalog(regrouped)
    assert regrouped_tree['metadata']['source_observation']['first_bin_unix_ns_twice'] == (
        streamed['metadata']['source_observation']['time_unix_ns_twice'])
    assert regrouped_tree['metadata']['source_observation']['beam_ids'] == beams
    compare_catalogs(streamed, regrouped_tree)

    no_maps = folder / 'without-maps.asdf'
    run_offline_search(source, dedispersion, grouper, no_maps)
    assert not (folder/'without-maps_maps').exists()
    compare_catalogs(streamed, read_catalog(no_maps))

    prefix = folder / 'prefix.asdf'
    run_offline_search(source, dedispersion, grouper, prefix, max_chunks=4, save_maps=True)
    prefix_tree = read_catalog(prefix)
    assert not prefix_tree['metadata']['processing']['complete']
    prefix_regrouped = folder / 'prefix-regrouped.asdf'
    run_offline_grouper(folder/'prefix_maps', grouper, output=prefix_regrouped)
    prefix_saved = read_catalog(prefix_regrouped)
    assert not prefix_saved['metadata']['processing']['complete']
    compare_catalogs(prefix_tree, prefix_saved)

    legacy = None
    if not args.skip_legacy:
        legacy = legacy_reference(folder, source, config, group_settings)
        compare_catalogs(streamed, legacy)
    devices = int(cp.cuda.runtime.getDeviceCount())
    hardware = []
    for device in range(devices):
        properties = cp.cuda.runtime.getDeviceProperties(device)
        name = properties['name']
        if isinstance(name, bytes):
            name = name.decode()
        hardware.append(dict(device_id=device, name=name,
            global_memory_bytes=int(properties['totalGlobalMem']),
            multiprocessors=int(properties['multiProcessorCount']),
            compute_capability=[int(properties['major']), int(properties['minor'])]))
    multi = None
    if devices >= 2:
        multi_output = folder / 'two-gpus.asdf'
        run_offline_search(source, dedispersion, grouper, multi_output, gpus='0,1')
        multiple = read_catalog(multi_output)
        compare_catalogs(streamed, multiple)
        descriptors = multiple['metadata']['offline_search_execution']['assignments']
        multi = dict(requested_gpus=[0, 1], used_gpus=sorted({int(x['gpu_id']) for x in descriptors}),
                     catalogue_matches_single_gpu=True)
        assert multi['used_gpus'] == [0, 1], 'Both GPU workers must execute an assignment'
    checks = [] if args.skip_regressions else regressions()
    report = dict(result='PASS', wall_seconds=time.perf_counter()-start,
        real_beam_ids=beams, samples_per_beam=1536, input_chunks=6,
        requested_beams_per_gpu=6, batch_size=2, active_batches=2,
        final_assignment_real_beams=1, final_assignment_slots=4,
        detected_events=len(streamed['events']['event_id']),
        saved_maps_match_streaming=True, save_flag_preserves_candidates=True,
        legacy_reference_matches=legacy is not None, prefix_semantics_match=True,
        producer_capacity_variants=2, visible_gpu_count=devices, multi_gpu=multi,
        failure_checks=failures, injected_recoveries=recovered,
        hardware=hardware,
        streamed_assignments=[{key: item[key] for key in (
            'assignment_index', 'gpu_id', 'beam_ids', 'effective_slots', 'beams_per_batch',
            'num_active_batches', 'timings', 'memory', 'timing_scope')}
            for item in streamed['metadata']['offline_search_execution']['assignments']],
        regression_checks=checks)
    (folder/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
