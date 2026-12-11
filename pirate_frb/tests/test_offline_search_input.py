"""CPU preflight and pointing contracts, runnable without importing CUDA PIRATE."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest


def load_modules():
    directory = Path(__file__).parents[1]
    package = ModuleType('_offline_input_cpu_test')
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    modules = []
    for basename in ('OfflineSearchInput', 'OfflineSearchSource'):
        name = package.__name__ + '.' + basename
        spec = importlib.util.spec_from_file_location(name, directory / (basename + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


contract, source_module = load_modules()


def configurations():
    dedisp = NS(beams_per_gpu=100, beams_per_batch=2, num_active_batches=2,
                time_samples_per_chunk=1024, zone_nfreq=[4],
                zone_freq_edges=[400., 800.], time_sample_ms=1.)
    grouper = NS(execution=NS(beam_batch_size=2))
    return dedisp, grouper


def observation(ntime=10240, stored=10240):
    return NS(filename='/input/observation.asdf', header={
                  'xengine_metadata': {'zone_nfreq': [4], 'zone_freq_edges': [400., 800.]}},
              beam_ids=(9, 2, 8), ntime=ntime, observation=NS(ntime_stored=stored),
              nfreq=4, sample_ns=1_000_000, time_unix_ns_twice=2_000_000_000_000_000_000)


class InputContractTests(unittest.TestCase):
    def test_assignment_order_and_minimum_padding(self):
        ids = tuple(range(1000, 1274, 2))
        groups = contract.processing_assignments(ids, 100, 2, 2)
        self.assertEqual(tuple(len(group.beam_ids) for group in groups), (100, 37))
        self.assertEqual(tuple(value for group in groups for value in group.beam_ids), ids)
        self.assertEqual(groups[1].effective_slots, 38)
        self.assertEqual(groups[1].dummy_slots, 1)
        self.assertEqual(groups[1].nbatches, 19)

    def test_active_minimum_and_fully_dummy_batch(self):
        assignment, = contract.processing_assignments([7], 100, 2, 2)
        self.assertEqual(assignment.effective_slots, 4)
        self.assertEqual(assignment.nbatches, 2)
        self.assertEqual(assignment.dummy_slots, 3)
        for batch, active, expected in [(25, 2, 50), (50, 2, 100)]:
            group, = contract.processing_assignments(range(37), 100, batch, active)
            self.assertEqual(group.effective_slots, expected)
            self.assertEqual(group.beams_per_batch, batch)
            self.assertEqual(group.num_active_batches, active)

    def test_invalid_assignment_geometry_and_ids(self):
        for values in [(99, 2, 2), (100, 2, 51), (0, 2, 2), (100, True, 1)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                contract.processing_assignments([1], *values)
        for ids in [[], [1, 1], [-1], [True], [1.2], [2**31]]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                contract.processing_assignments(ids, 100, 2, 2)

    def test_compatible_metadata_and_unchanged_config(self):
        d, g = configurations()
        snapshot = vars(d).copy()
        info = contract._check_metadata(observation(), d, g)
        self.assertEqual(info.nchunks, 10)
        self.assertEqual(info.beam_ids, (9, 2, 8))
        self.assertEqual(info.assignments[0].effective_slots, 4)
        self.assertEqual(vars(d), snapshot)

    def test_padded_storage_does_not_mask_incompatible_real_length(self):
        d, g = configurations()
        with self.assertRaisesRegex(ValueError, 'ntime_unpadded=10000.*9 complete chunks and 784 remaining'):
            contract._check_metadata(observation(10000, 10240), d, g)

    def test_batch_mismatch_reports_both_values(self):
        d, g = configurations()
        g.execution.beam_batch_size = 30
        with self.assertRaisesRegex(ValueError, 'dedispersion.beams_per_batch=2; grouper.execution.beam_batch_size=30'):
            contract._check_metadata(observation(), d, g)

    def test_scientific_mismatches_report_expected_and_actual(self):
        d, g = configurations()
        d.zone_nfreq = [5]
        d.zone_freq_edges = [400., 801.]
        with self.assertRaises(ValueError) as caught:
            contract._check_metadata(observation(), d, g)
        message = str(caught.exception)
        self.assertIn('configuration expects [5], observation contains [4]', message)
        self.assertIn('configuration expects [400.0, 801.0], observation contains [400.0, 800.0]', message)
        self.assertIn('nfreq', message)

    def test_sampling_interval_units_and_tolerance(self):
        d, g = configurations()
        obs = observation()
        obs.sample_ns = 983040
        with self.assertRaisesRegex(ValueError, '1000000.0 ns.*983040 ns'):
            contract._check_metadata(obs, d, g)
        d.time_sample_ms = .9830399999999999
        self.assertEqual(contract._check_metadata(obs, d, g).sample_ns, 983040)
        d.time_sample_ms = .983041
        with self.assertRaisesRegex(ValueError, 'sampling interval'):
            contract._check_metadata(obs, d, g)

    def test_quantization_alignment(self):
        d, g = configurations()
        d.time_samples_per_chunk = 1000
        with self.assertRaisesRegex(ValueError, '256-bin'):
            contract._check_metadata(observation(), d, g)

    def test_gpu_list_uses_visible_logical_ids(self):
        self.assertEqual(contract.validate_gpu_ids('0, 2', 3), (0, 2))
        self.assertEqual(contract.validate_gpu_ids([1, 0]), (1, 0))
        for value in ['', '0,', '0,0', '-1', '1.5', [True], [1, 1]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                contract.validate_gpu_ids(value)
        with self.assertRaisesRegex(ValueError, 'CUDA_VISIBLE_DEVICES'):
            contract.validate_gpu_ids('2', 2)

    def test_output_collision_and_no_directory_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'intensity.asdf'
            source.write_text('source')
            output = root / 'new' / 'candidates.asdf'
            self.assertEqual(contract.validate_output_paths(source, output, True), root / 'new/candidates_maps')
            self.assertFalse(output.parent.exists())
            with self.assertRaisesRegex(ValueError, 'aliases'):
                contract.validate_output_paths(source, source, overwrite=True)
            link = root / 'linked.asdf'
            link.hardlink_to(source)
            with self.assertRaisesRegex(ValueError, 'aliases'):
                contract.validate_output_paths(source, link, overwrite=True)
            output = root / 'candidates.asdf'
            output.write_text('previous')
            with self.assertRaises(FileExistsError):
                contract.validate_output_paths(source, output)
            contract.validate_output_paths(source, output, overwrite=True)
            maps = root / 'candidates_maps'
            maps.mkdir()
            with self.assertRaises(FileExistsError):
                contract.validate_output_paths(source, output, save_maps=True)
            self.assertEqual(source.read_text(), 'source')

    def test_map_overwrite_cannot_remove_protected_input_or_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            maps = root / 'candidates_maps'
            maps.mkdir()
            source = root / 'intensity.asdf'
            source.write_text('observation')
            contained = maps / 'frame_b9_t0_snrmap.asdf'
            contained.write_text('protected data')
            output = root / 'candidates.asdf'
            # A map-shaped filename must never make an input safe to replace.
            with self.assertRaisesRegex(ValueError, 'contains protected input observation'):
                contract.validate_output_paths(contained, output, save_maps=True, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'contains protected configuration'):
                contract.validate_output_paths(source, output, save_maps=True, overwrite=True,
                                               protected_paths=(contained,))
            # The path remains valid when the directory is not being replaced.
            contract.validate_output_paths(contained, output, save_maps=False, overwrite=True)
            self.assertEqual(contained.read_text(), 'protected data')

    def test_map_protection_resolves_symlinked_parent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            actual = root / 'actual'
            actual.mkdir()
            maps = actual / 'candidates_maps'
            maps.mkdir()
            contained = maps / 'frame_b9_t0_snrmap.asdf'
            contained.write_text('protected data')
            alias = root / 'alias'
            alias.symlink_to(actual, target_is_directory=True)
            source = root / 'intensity.asdf'
            source.write_text('observation')
            # Either the output parent or the protected file's parent can alias
            # the same physical map directory.
            for protected, output in [(contained, alias / 'candidates.asdf'),
                                      (alias / 'candidates_maps' / contained.name,
                                       actual / 'candidates.asdf')]:
                with self.subTest(protected=protected, output=output):
                    with self.assertRaisesRegex(ValueError, 'contains protected input observation'):
                        contract.validate_output_paths(protected, output, save_maps=True, overwrite=True)
                    with self.assertRaisesRegex(ValueError, 'contains protected configuration'):
                        contract.validate_output_paths(source, output, save_maps=True, overwrite=True,
                                                       protected_paths=(protected,))

    def test_candidate_output_cannot_replace_configuration_or_hardlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, config = root / 'input.asdf', root / 'dedispersion.yml'
            source.write_text('observation')
            config.write_text('configuration')
            link = root / 'candidates.asdf'
            link.hardlink_to(config)
            for output in (config, link):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'aliases the configuration'):
                    contract.validate_output_paths(source, output, overwrite=True,
                                                   protected_paths=(config,))
            self.assertEqual(config.read_text(), 'configuration')


class ClockTests(unittest.TestCase):
    def test_first_bin_centre_is_projected_to_left_edge_exactly(self):
        edge, cadence = 1793357959992029490, 163840
        result = source_module.observation_clock(2 * edge + cadence, cadence, 5120)
        self.assertEqual(result['unix_ns_at_seq_0'], edge)
        self.assertEqual(result['dt_ns_per_seq'], 5120)
        self.assertEqual(result['seq_per_frb_time_sample'], 32)
        fallback = source_module.observation_clock(2 * edge + 1_000_000, 1_000_000, 5120)
        self.assertEqual(fallback['dt_ns_per_seq'], 1)
        self.assertEqual(fallback['seq_per_frb_time_sample'], 1_000_000)

    def test_unrepresentable_half_nanosecond_and_overflow(self):
        with self.assertRaisesRegex(ValueError, 'first-bin left edge'):
            source_module.observation_clock(101, 2)
        with self.assertRaisesRegex(ValueError, 'signed int64'):
            source_module.observation_clock(2**66, 2)


class OnDiskSourceTests(unittest.TestCase):
    def test_real_reader_validation_and_fixed_tracking_resolution(self):
        try:
            import numpy as np
            from intensity_search_tools.io.pirate_asdf import PirateObservationWriter
            from intensity_search_tools.processing.pointing import telescope_geometry
        except ImportError:
            self.skipTest('requires the optional intensity-search-tools dependency')
        sample, edge = 1_000_000, 1767225600000000000
        md = dict(sample_ns=sample, time_unix_ns_twice=2*edge+sample,
            ntime_unpadded=2048,
            xengine_metadata=dict(telescope_geometry(), version=2, beamset=0,
                zone_nfreq=[4], zone_freq_edges=[400.,800.], noise_variance=[1.],
                unix_ns_at_seq_0=edge, dt_ns_per_seq=1, seq_per_frb_time_sample=sample,
                freq_channels=[], beam_ids=[9,2], beam_positions_x=[0.,0.], beam_positions_y=[0.,0.]),
            beams=[dict(beam_id=9,mode='fixed',ra_deg=1.,dec_deg=2.,beam_position_x=.01,beam_position_y=.02,
                        coordinate_unix_ns_twice=2*edge+sample),
                   dict(beam_id=2,mode='tracking',ra_deg=83.63,dec_deg=22.01)], processing={})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'observation.asdf'
            with PirateObservationWriter(path, md) as writer:
                packed = np.zeros((4,1024), np.uint8)
                coeff = np.zeros((4,8,2),np.float16)
                coeff[...,0] = 1
                for beam in range(2):
                    writer.write_quantized(beam,0,0,packed,coeff)
                writer.finalize()
            d,g = configurations()
            info = contract.validate_observation(path,d,g)
            self.assertEqual(info.nchunks,2)
            with source_module.ObservationSource(path) as source:
                at0 = source.metadata_dict([2,9],0,1024)
                at1 = source.metadata_dict([2,9],1024,1024)
                self.assertEqual(at0['beam_ids'],[2,9])
                self.assertEqual(at0['unix_ns_at_seq_0'],edge)
                self.assertEqual(at0['beam_positions_x'][1],.01)
                self.assertEqual(at1['beam_positions_y'][1],.02)
                self.assertNotEqual(at0['beam_positions_x'][0],at1['beam_positions_x'][0])
                source.metadata = lambda ids,start=0,count=1: NS(**source.metadata_dict(ids,start,count))
                view = source.frame_view(9,1,1024)
                self.assertEqual(view.observation_metadata['total_input_chunks'],2)
                self.assertEqual(view.observation_metadata['beam']['mode'],'fixed')
                self.assertEqual(view.observation_metadata['beam']['beam_position_x'],.01)
                self.assertEqual(view.observation_metadata['sequence_clock'],'observation_local_bin_edges')
                with self.assertRaisesRegex(ValueError, 'outside'):
                    source.pointings(2048,1024)


if __name__ == '__main__':
    unittest.main()
