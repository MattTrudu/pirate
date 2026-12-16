"""Verify all six CHORD profiles against the imported PIRATE build, without GPU allocations."""

from pathlib import Path

import pirate_frb
from pirate_frb import DedispersionConfig, DedispersionPlan
from pirate_frb.kernels import CoalescedDdKernel2


# The order is sixteenths, eighths, quarters, halves and full band.
PROFILES = {
    "full_band": ([0, 0, 0, 0, 1], [0, 0, 0, 0]),
    "halves": ([0, 0, 0, 3, 1], [0, 1, 1, 1]),
    "quarters": ([0, 0, 7, 3, 1], [0, 1, 2, 2]),
    "eighths": ([0, 8, 7, 3, 1], [0, 1, 2, 3]),
    "sixteenths": ([5, 8, 7, 3, 1], [0, 1, 2, 3]),
    "standard": ([5, 9, 7, 3, 1], [0, 1, 2, 3]),
}


def check_profiles():
    print(f"Checking PIRATE from {pirate_frb.__file__}")
    keys = CoalescedDdKernel2.registry_keys()
    for name, (counts, triggers) in PROFILES.items():
        path = Path(__file__).with_name(f"{name}.yml")
        config = DedispersionConfig.from_yaml(str(path))
        if (config.frequency_subband_counts != counts
                or [t.num_early_triggers for t in config.primary_trees] != triggers
                or [t.max_width for t in config.primary_trees] != [32, 16, 8, 4]):
            raise ValueError(f"{path} has unexpected sub-bands or primary trees")

        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        for tree in plan.trees:
            # Match CoalescedDdKernel2::_make_key() for this tree's weight spacing.
            samples_per_weight = tree.nt_ds // tree.nt_wt
            tinner = max(1, 32 * (32 // plan.nbits) // samples_per_weight)
            key = dict(dtype=config.dtype, dd_rank=tree.dd_rank, Tinner=tinner,
                       Wmax=tree.primary_tree.max_width,
                       subband_counts=tree.frequency_subbands.subband_counts)
            if key not in keys:
                raise RuntimeError(f"{path.name} needs {key}. Rebuild PIRATE and check the import path.")
        print(f"{path.name}: windows={sum(counts)}, trees checked={len(plan.trees)}")


if __name__ == "__main__":
    check_profiles()
