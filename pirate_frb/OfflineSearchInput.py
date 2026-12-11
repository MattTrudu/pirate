"""CPU-side contracts for observation-file offline searches.

No CUDA or native PIRATE module is imported here. Observation payloads stay lazy;
preflight checks inspect validated metadata and array headers only.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path
import math
import os


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class BeamAssignment:
    """Real beam identities and the minimum compatible GPU slot geometry."""
    index: int
    beam_ids: tuple[int, ...]
    effective_slots: int
    beams_per_batch: int
    num_active_batches: int

    @property
    def real_beams(self):
        return len(self.beam_ids)

    @property
    def dummy_slots(self):
        return self.effective_slots - self.real_beams

    @property
    def nbatches(self):
        return self.effective_slots // self.beams_per_batch


def processing_assignments(beam_ids, beams_per_gpu, beams_per_batch, num_active_batches):
    """Partition every real beam exactly once, preserving the input order."""
    capacity = _integer(beams_per_gpu, "beams_per_gpu", 1)
    batch = _integer(beams_per_batch, "beams_per_batch", 1)
    active = _integer(num_active_batches, "num_active_batches", 1)
    if capacity % batch:
        raise ValueError(f"beams_per_gpu={capacity} must be divisible by beams_per_batch={batch}")
    if active * batch > capacity:
        raise ValueError(f"num_active_batches * beams_per_batch={active * batch} exceeds beams_per_gpu={capacity}")
    ids = tuple(_integer(value, "beam ID") for value in beam_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("observation beam IDs must be nonempty and unique")
    if any(value > 2**31 - 1 for value in ids):
        raise ValueError("beam IDs must fit the grouper's signed int32 representation")
    assignments = []
    for first in range(0, len(ids), capacity):
        real = ids[first:first + capacity]
        slots = batch * max((len(real) + batch - 1) // batch, active)
        assignments.append(BeamAssignment(len(assignments), real, slots, batch, active))
    return tuple(assignments)


def validate_gpu_ids(gpus, visible_count=None):
    """Parse logical visible CUDA IDs without querying or initializing CUDA."""
    if isinstance(gpus, str):
        pieces = gpus.split(',')
        if any(not value.strip().isdecimal() for value in pieces):
            raise ValueError("--gpus must contain comma-separated nonnegative CUDA device IDs")
        ids = tuple(int(value.strip()) for value in pieces)
    elif isinstance(gpus, (list, tuple)):
        ids = tuple(_integer(value, "GPU ID") for value in gpus)
    else:
        raise ValueError("--gpus must contain comma-separated nonnegative CUDA device IDs")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("--gpus must contain at least one distinct CUDA device ID; duplicates are invalid")
    if visible_count is not None:
        count = _integer(visible_count, "visible GPU count")
        missing = [value for value in ids if value >= count]
        if missing:
            raise ValueError(f"GPU IDs {missing} are unavailable: {count} CUDA devices are visible; IDs are local to CUDA_VISIBLE_DEVICES")
    return ids


def validate_output_paths(input_path, output_path, save_maps=False, overwrite=False,
                          protected_paths=()):
    """Check collisions without creating files; return the derived map directory."""
    source, output = Path(input_path).resolve(), Path(output_path).absolute()
    maps = output.with_name(output.stem + '_maps')
    protected = [(source, 'input observation')]
    protected.extend((Path(path).resolve(), 'configuration') for path in protected_paths)
    # Replacing an existing map directory also removes every file below it.
    # Resolve both sides so aliases through parent-directory symlinks cannot
    # hide a protected observation/configuration inside that directory.
    if save_maps:
        resolved_maps = maps.resolve()
        for path, label in protected:
            if path == resolved_maps or resolved_maps in path.parents:
                raise ValueError(f"Map output {maps} contains protected {label}: {path}")
    targets = [output] + ([maps] if save_maps else [])
    for target in targets:
        for path, label in protected:
            if target.resolve() == path or (target.exists() and target.samefile(path)):
                raise ValueError(f"Output {target} aliases the {label}: {path}")
        if target.is_symlink():
            raise ValueError(f"Refusing a symbolic-link output: {target}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Output exists: {target}; use --overwrite to replace command outputs")
    if output.exists() and not output.is_file():
        raise ValueError(f"Candidate output must be a file: {output}")
    if save_maps and maps.exists() and not maps.is_dir():
        raise ValueError(f"Map output must be a directory: {maps}")
    # Find the nearest existing ancestor, without creating a directory during
    # validation or relying on a writable permission bit alone.
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError(f"Output parent is not a writable directory: {ancestor}")
    return maps


@dataclass(frozen=True)
class ObservationInfo:
    filename: str
    metadata: dict
    beam_ids: tuple[int, ...]
    ntime_unpadded: int
    ntime_stored: int
    nfreq: int
    sample_ns: int
    time_unix_ns_twice: int
    chunk_samples: int
    nchunks: int
    assignments: tuple[BeamAssignment, ...]


def _check_metadata(source, dedispersion, grouper):
    batch = _integer(dedispersion.beams_per_batch, "dedispersion.beams_per_batch", 1)
    group_batch = _integer(grouper.execution.beam_batch_size, "grouper.execution.beam_batch_size", 1)
    if batch != group_batch:
        raise ValueError(f"Batch-size mismatch: dedispersion.beams_per_batch={batch}; grouper.execution.beam_batch_size={group_batch}. Set both configurations to the same value")
    assignments = processing_assignments(source.beam_ids, dedispersion.beams_per_gpu,
                                         batch, dedispersion.num_active_batches)
    chunk = _integer(dedispersion.time_samples_per_chunk, "time_samples_per_chunk", 1)
    if chunk % 256:
        raise ValueError(f"time_samples_per_chunk={chunk} must be divisible by the 256-bin quantization block")
    ntime = _integer(source.ntime, "ntime_unpadded", 1)
    full, remainder = divmod(ntime, chunk)
    if remainder:
        raise ValueError(f"Observation length mismatch: ntime_unpadded={ntime}; required time_samples_per_chunk={chunk}; {full} complete chunks and {remainder} remaining bins. Input is not padded or truncated automatically")
    xmd = source.header['xengine_metadata']
    actual_counts = tuple(int(value) for value in xmd['zone_nfreq'])
    expected_counts = tuple(int(value) for value in dedispersion.zone_nfreq)
    mismatches = []
    if actual_counts != expected_counts:
        mismatches.append(f"zone_nfreq: configuration expects {list(expected_counts)}, observation contains {list(actual_counts)}")
    actual_edges = tuple(float(value) for value in xmd['zone_freq_edges'])
    expected_edges = tuple(float(value) for value in dedispersion.zone_freq_edges)
    # 1e-9 MHz = 1 mHz: tolerance is for binary float round trips only.
    if len(actual_edges) != len(expected_edges) or any(
            not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1.e-9)
            for actual, expected in zip(actual_edges, expected_edges)):
        mismatches.append(f"zone_freq_edges (MHz): configuration expects {list(expected_edges)}, observation contains {list(actual_edges)}")
    try:
        expected_ns = Decimal(str(dedispersion.time_sample_ms)) * 1_000_000
        if not expected_ns.is_finite() or expected_ns <= 0:
            raise ValueError
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError("time_sample_ms must describe a finite positive sampling interval") from exc
    # Permit less than one millionth of a nanosecond of representation error.
    if abs(expected_ns - source.sample_ns) > Decimal('0.000001'):
        mismatches.append(f"sampling interval: configuration expects {dedispersion.time_sample_ms} ms ({expected_ns} ns), observation contains {source.sample_ns} ns")
    if source.nfreq != sum(expected_counts):
        mismatches.append(f"nfreq: configuration expects {sum(expected_counts)}, observation contains {source.nfreq}")
    if mismatches:
        raise ValueError("Observation/configuration mismatch:\n" + '\n'.join(mismatches))
    return ObservationInfo(source.filename, source.header, source.beam_ids, ntime,
                           int(source.observation.ntime_stored), source.nfreq, source.sample_ns,
                           source.time_unix_ns_twice, chunk, full, assignments)


def validate_observation(input_path, dedisp_config, grouper_config):
    """Inspect the whole observation contract without reading full array payloads."""
    # Keep the source dependency and optional intensity tools lazy. Source does
    # not import the native metadata type until a GPU worker requests metadata().
    from .OfflineSearchSource import ObservationSource
    validator = getattr(dedisp_config, 'validate', None)
    if validator is not None:
        validator()
    with ObservationSource(input_path) as source:
        return _check_metadata(source, dedisp_config, grouper_config)
