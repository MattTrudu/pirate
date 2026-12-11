"""Saved observation-map capacities and physical-end provenance."""
import tempfile

from ..OfflineMapReader import OfflineMapReader
from ..pirate_pybind11 import DedispersionPlan
from .test_offline_grouper import _rewrite_map, _write_toy_acquisition


def test_capacity_variants_and_prefix_provenance():
    with tempfile.TemporaryDirectory(prefix="pirate-map-capacity-") as directory:
        fixture = _write_toy_acquisition(directory)
        config = fixture.producer.config.clone()
        config.beams_per_gpu = 4
        config.validate()
        plan = DedispersionPlan(config)
        for (beam, _chunk), path in fixture.files.items():
            def update(tree):
                if beam == 11:
                    tree['config_yaml'] = config.to_yaml_string()
                    tree['plan_yaml'] = plan.to_yaml_string()
                tree['source_observation'] = dict(
                    ntime_unpadded=int(plan.nt_in) * 5, total_input_chunks=5)
            _rewrite_map(path, update)
        loader = OfflineMapReader(directory)
        assert len(loader.producer_assignments) == 2
        assert [item['beam_ids'] for item in loader.producer_assignments] == [[7], [11]]
        assert loader.physical_end_by_beam == {7: 5, 11: 5}
        assert loader.source_observation['ntime_unpadded'] == int(plan.nt_in) * 5
        assert loader.source_observation['beam_ids'] == [7, 11]
        assert not loader.reaches_physical_end((7, 11), (0, 1, 2))
        for path in fixture.files.values():
            _rewrite_map(path, lambda tree: tree['source_observation'].update(
                ntime_unpadded=int(plan.nt_in) * 3, total_input_chunks=3))
        loader = OfflineMapReader(directory)
        assert loader.reaches_physical_end((7, 11), (0, 1, 2))
        assert not loader.reaches_physical_end((7, 11), (0, 1))


def test_inconsistent_observation_end_is_rejected():
    with tempfile.TemporaryDirectory(prefix="pirate-map-end-") as directory:
        fixture = _write_toy_acquisition(directory, beams=(7,))
        for (_beam, chunk), path in fixture.files.items():
            count = 3 if chunk == 0 else 4
            _rewrite_map(path, lambda tree: tree.update(source_observation=dict(
                ntime_unpadded=int(fixture.plan.nt_in) * count, total_input_chunks=count)))
        try:
            OfflineMapReader(directory)
        except ValueError as exc:
            assert 'source observation identity or length differs' in str(exc)
        else:
            raise AssertionError('Conflicting observation ends accepted')


def test_inconsistent_source_epoch_is_rejected():
    with tempfile.TemporaryDirectory(prefix="pirate-map-clock-") as directory:
        fixture = _write_toy_acquisition(directory, beams=(7,))
        for (_beam, chunk), path in fixture.files.items():
            _rewrite_map(path, lambda tree: tree.update(source_observation=dict(
                ntime_unpadded=int(fixture.plan.nt_in) * 3, total_input_chunks=3,
                first_bin_unix_ns_twice=1000 + int(chunk == 2))))
        try:
            OfflineMapReader(directory)
        except ValueError as exc:
            assert 'source observation identity or length differs' in str(exc)
        else:
            raise AssertionError('Conflicting source epochs accepted')
