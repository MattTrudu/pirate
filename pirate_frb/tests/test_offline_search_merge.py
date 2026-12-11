"""CPU table merging, producer compatibility and map-directory ownership."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest

import asdf
import numpy as np
import yaml


def load_modules():
    directory = Path(__file__).parents[1]
    package = ModuleType('_offline_merge_cpu_test')
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    result = {}
    for basename in ('ArgmaxMetadata', 'TriggerCatalog', 'OfflineProducer', 'OfflineSearch'):
        name = package.__name__ + '.' + basename
        spec = importlib.util.spec_from_file_location(name, directory / (basename + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        result[basename] = module
    return result


modules = load_modules()
catalog = modules['TriggerCatalog']
search = modules['OfflineSearch']
encoding = modules['ArgmaxMetadata'].ARGMAX_ENCODING


def fixture(path, *, assignment_index, beam_id, capacity=100, cadence=1.,
            complete=True, threshold=10.):
    """A host-only catalogue with two members and a nonzero representative ID.

    Minimal producer YAML is intentional: this tests already-decoded host-table
    assembly. Actual native producer reconstruction is covered by map/GPU tests.
    """
    config_yaml = yaml.safe_dump(dict(beams_per_gpu=capacity, beams_per_batch=2,
                                     num_active_batches=2, time_sample_ms=cadence))
    plan_yaml = yaml.safe_dump(dict(beams_per_gpu=capacity, nfreq=4, nt_in=1024,
                                   mega_ringbuf=dict(total_beams=capacity)))
    metadata = catalog.make_catalog_metadata(
        config_yaml=config_yaml, plan_yaml=plan_yaml, dcores=(1,), argmax_encoding=encoding,
        snr_threshold=threshold, dm_reach_by_tree=(1,), waist_bins_by_tree=(0,),
        time_radius_by_tree=(1,), requested_time_radius_by_tree=(1,), halo_size=2,
        effective_grouping_halo_columns_by_tree=(2,), dm_tolerance=1.5, time_tolerance=1.5,
        beam_batch_size=2, timeout_ms=0, timeout_policy='discard',
        grouping_windows=[dict(grouping_window_id=0, beam_ids=[beam_id],
                               owner_source_chunk_index=0, timed_out=False, output_status='complete')],
        startup_by_beam=[dict(beam_id=beam_id, status='authoritative', producer_start_chunk_index=0)],
        complete=complete)
    metadata['offline_search_assignment'] = dict(assignment_index=assignment_index)
    members = {name: np.zeros(2, dtype=dtype) for name, dtype in catalog.MEMBER_DTYPES.items()}
    members['candidate_id'][:] = [0, 1]
    members['beam_id'][:] = beam_id
    members['snr'][:] = [12., 17.]
    members['dm'][:] = [2., 2.1]
    members['width_samp'][:] = members['width_ms'][:] = 1.
    members['freq_lo_MHz'][:] = 400.
    members['freq_hi_MHz'][:] = 800.
    members['dm_step'][:] = members['time_step_samples'][:] = 1.
    events = {name: np.zeros(1, dtype=dtype) for name, dtype in catalog.EVENT_DTYPES.items()}
    for name in events.keys() & members.keys():
        events[name][0] = members[name][1]
    events['event_id'][0] = 0
    events['representative_candidate_id'][0] = 1
    events['member_count'][0] = 2
    catalog.write_trigger_catalog(path, [catalog.CatalogBatch(events, members)],
                                  coverage=[(beam_id,0)], metadata=metadata)
    return dict(assignment_index=assignment_index, path=str(path), gpu_id=assignment_index)


class MergeCatalogueTests(unittest.TestCase):
    def test_deterministic_offsets_links_and_capacity_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = fixture(root/'a.asdf', assignment_index=0, beam_id=9, capacity=100)
            second = fixture(root/'b.asdf', assignment_index=1, beam_id=2, capacity=38)
            source = dict(filename='source.asdf', ntime_unpadded=1024)
            for name, descriptors in [('forward', [first,second]), ('reverse', [second,first])]:
                search.merge_catalogues(descriptors, root/(name+'.asdf'),
                                        source_observation=source, execution=dict(gpu_ids=[0,1]))
            with asdf.open(root/'forward.asdf', lazy_load=False) as left, asdf.open(root/'reverse.asdf', lazy_load=False) as right:
                catalog.validate_trigger_catalog_tree(left.tree)
                for table in ('events','members','coverage'):
                    for column in left[table]:
                        np.testing.assert_array_equal(left[table][column],right[table][column])
                np.testing.assert_array_equal(left['events']['beam_id'],[9,2])
                np.testing.assert_array_equal(left['events']['event_id'],[0,1])
                np.testing.assert_array_equal(left['events']['representative_candidate_id'],[1,3])
                np.testing.assert_array_equal(left['members']['candidate_id'],[0,1,2,3])
                np.testing.assert_array_equal(left['members']['event_id'],[0,0,1,1])
                np.testing.assert_array_equal(left['members']['grouping_window_id'],[0,0,1,1])
                self.assertEqual(left['metadata']['source_observation'],source)
                self.assertNotIn('offline_search_assignment',left['metadata'])
                producers=left['metadata']['producer_assignments']
                self.assertEqual([p['beam_ids'] for p in producers],[[9],[2]])
                self.assertEqual([yaml.safe_load(p['config_yaml'])['beams_per_gpu'] for p in producers],[100,38])

    def test_scientific_and_grouping_mismatches_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            first=fixture(root/'a.asdf',assignment_index=0,beam_id=9)
            for options in [dict(cadence=.98304),dict(threshold=11.)]:
                second=fixture(root/'b.asdf',assignment_index=1,beam_id=2,**options)
                target=root/'merged.asdf'
                with self.assertRaisesRegex(ValueError,'metadata disagree'):
                    search.merge_catalogues([first,second],target,source_observation={},execution={})
                self.assertFalse(target.exists())

    def test_duplicate_real_beam_is_rejected_and_incomplete_is_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            first=fixture(root/'a.asdf',assignment_index=0,beam_id=9)
            duplicate=fixture(root/'b.asdf',assignment_index=1,beam_id=9)
            with self.assertRaisesRegex(ValueError,'multiple worker results'):
                search.merge_catalogues([first,duplicate],root/'bad.asdf',source_observation={},execution={})
            partial=fixture(root/'c.asdf',assignment_index=1,beam_id=2,complete=False)
            search.merge_catalogues([first,partial],root/'partial.asdf',source_observation={},execution={})
            with asdf.open(root/'partial.asdf') as result:
                self.assertFalse(result['metadata']['processing']['complete'])
                self.assertEqual(len(result['metadata']['startup_by_beam']),2)

    def test_no_workers_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'No worker catalogues'):
            search.merge_catalogues([], 'unused.asdf',source_observation={},execution={})


class MapOwnershipTests(unittest.TestCase):
    def test_recognised_products_only_and_unrelated_files_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            maps=Path(directory)/'maps'
            search._check_map_directory(maps)
            maps.mkdir()
            owned=maps/'frame_b9_t0_snrmap.asdf'
            owned.write_text('map')
            search._check_map_directory(maps)
            unrelated=maps/'notes.txt'
            unrelated.write_text('keep')
            with self.assertRaisesRegex(ValueError,'unrelated contents'):
                search._check_map_directory(maps)
            self.assertEqual(unrelated.read_text(),'keep')
            self.assertEqual(owned.read_text(),'map')

    def test_symlink_products_and_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            maps=root/'maps'
            maps.mkdir()
            target=root/'source.asdf'
            target.write_text('data')
            (maps/'frame_b9_t0_snrmap.asdf').symlink_to(target)
            with self.assertRaises(ValueError):
                search._check_map_directory(maps)
            link=root/'maps-link'
            link.symlink_to(maps,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'real directory'):
                search._check_map_directory(link)
            self.assertEqual(target.read_text(),'data')


if __name__ == '__main__':
    unittest.main()
