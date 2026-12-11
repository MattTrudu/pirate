"""CPU-only producer-compatibility checks, directly executable without CUDA."""
import importlib.util
from pathlib import Path
import unittest

import yaml

spec = importlib.util.spec_from_file_location(
    "_offline_producer", Path(__file__).parents[1] / "OfflineProducer.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
canonical_producer_key = module.canonical_producer_key


class ProducerCompatibilityTests(unittest.TestCase):
    def key(self, capacity=100, config_extra=None, plan_extra=None, dcores=(1, 2)):
        config = dict(beams_per_gpu=capacity, beams_per_batch=2, num_active_batches=2,
                      zone_nfreq=[4, 8], zone_freq_edges=[300, 600, 1500], time_sample_ms=1.,
                      time_samples_per_chunk=1024)
        plan = dict(beams_per_gpu=capacity, beams_per_batch=2, num_active_batches=2,
                    nfreq=12, nt_in=1024, trees=[dict(ndm_out=8, nt_out=32)],
                    mega_ringbuf=dict(total_beams=capacity, memory=capacity * 100),
                    dedispersion_outputs=f"{capacity} GB/s")
        config.update(config_extra or {})
        plan.update(plan_extra or {})
        return canonical_producer_key(yaml.safe_dump(config), yaml.safe_dump(plan), dcores, "v3")

    def test_final_assignment_capacity_is_operational(self):
        self.assertEqual(self.key(), self.key(38))

    def test_scientific_and_batch_fields_stay_strict(self):
        for change in (dict(zone_nfreq=[3, 9]), dict(time_sample_ms=.98304),
                       dict(beams_per_batch=1), dict(num_active_batches=1)):
            with self.subTest(change=change):
                self.assertNotEqual(self.key(), self.key(config_extra=change))

    def test_decoder_and_tree_shape_stay_strict(self):
        self.assertNotEqual(self.key(), self.key(dcores=(2, 2)))
        self.assertNotEqual(self.key(), self.key(plan_extra=dict(trees=[dict(ndm_out=16, nt_out=32)])))

    def test_metadata_cannot_disagree_about_actual_capacity(self):
        with self.assertRaisesRegex(ValueError, "beams_per_gpu disagree"):
            self.key(plan_extra=dict(beams_per_gpu=4))

    def test_invalid_capacity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.key(capacity=True)


if __name__ == "__main__":
    unittest.main()
