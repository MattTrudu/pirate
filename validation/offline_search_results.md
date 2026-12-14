# Offline search validation

The implementation is based on `c7269d69` and adds the combined
`run_offline_search` observation-file workflow. The original checkout and
existing observation files are preserved.

## CPU checks

The focused suite passes **33 tests** in 3.371 seconds:

```sh
python -m unittest \
    pirate_frb.tests.test_offline_search_input \
    pirate_frb.tests.test_offline_search_merge \
    pirate_frb.tests.test_offline_search_gpu_orchestration \
    pirate_frb.tests.test_offline_producer -v
```

These cover strict observation/configuration checks, exact timing and pointing
projection, noncontiguous beam scheduling, active-batch buffer ownership,
dummy exclusion, deterministic catalogue merging and ID links, prefix
semantics, producer compatibility and protected output paths. Path checks
include inputs/configurations contained in a maps directory and aliases
through symbolic links or hard links.

## GPU and installation checks

Slurm job **10039834 passed** on `fc10905`, using one H100 MIG 1g.10gb device
(16 SMs, 10,468,982,784 bytes). Slurm elapsed time was 2m23s; the harness itself
took 81.617 seconds, including cold imports/JIT and repeated searches.

The seven noncontiguous beam IDs were `[2,5,9,12,30,41,80]`; each had 1,536 bins
at 1 ms, split into six 256-bin inputs. Capacity was six, batch size two and
active-batch count two. The final assignment used one real beam and four
effective slots, including one fully dummy batch. The output contained eight
events and 42 saved maps, all belonging to real beams.

The following comparisons passed, checking physical event/member rows and
coverage with floating S/N tolerances of `rtol=3e-6, atol=5e-6`:

- Streaming versus saved-map regrouping.
- Map saving enabled versus disabled.
- Streaming versus the legacy frame writer, dedisperser and grouper.
- Four-chunk prefix versus regrouping its saved maps, both marked incomplete.

Five invalid-input cases failed before GPU discovery. A spawned worker failure
propagated to its parent without publishing a catalogue. All **16 native
grouper/loader regression checks passed**, including differing effective beam
capacities and inconsistent epoch/end rejection.

The two dispersed pulses crossed input boundaries. The injected DM was 1.5;
the applicable plan's DM trial step was 0.20568.

| Beam | Recovered S/N | Recovered DM | Expected sample | Recovered sample |
|---|---:|---:|---:|---:|
| 2 | 42.9991 | 1.67157 | 520 | 522.25397 |
| 80 | 43.6429 | 1.67157 | 1032 | 1034.25397 |

Recovery was within the trial-grid tolerances (one DM step and 12 time bins).
Noise variance was explicitly 2/3, matching the uniform integer noise fixture.
This checks agreement with the established search, rather than claiming exact
continuous-template recovery from the coarse, finite trial bank.

The JSON report and products are under
`/project/6004619/mtrudu/offline_search_validation_20261211/job-10039834/`.
The focused two-device comparison **10041547 passed** on `fc10519`, using two
physical NVIDIA H100 80GB HBM3 GPUs (132 SMs and 85,031,190,528 bytes each).
Both GPU workers processed an assignment: GPU 0 handled the first six real
beams, while GPU 1 handled beam 80 with four effective slots. The combined
catalogue contained the same eight events and matched the independent
single-device baseline's event/member rows and coverage using the comparison
tolerances above. This verifies actual processing on both devices and the
merged result for the tested geometry.

The search took 47.717 seconds including worker startup/JIT. Slurm elapsed time
was 2m06s, with a recorded batch peak RSS of 1,252,248 KiB. Products and the
hardware, timing and memory report are under
`/project/6004619/mtrudu/offline_search_validation_20261211/multigpu-10041547/`.
All three final validation jobs completed with exit code `0:0`.

`offline_search_install.sbatch` builds and installs a wheel into a separate
validation environment, invokes the installed console command, and compares
its candidates with the source-checkout result. Set `OFFLINE_SEARCH_REFERENCE`
to the passing source-validation directory when submitting this job. The
isolated installed-command check **10041553 passed** on an H100 MIG device.
It installed the wheel into a separate environment, passed all 33 focused tests
there (12.354 seconds), then ran the installed console executable. Its GPU
search took 31.777 seconds, produced eight events, and matched the source-run
catalogue. The assertion on `pirate_frb.__file__` confirmed that the new installed
package, rather than the source checkout, was being imported. Products and
`result.json` are under
`/project/6004619/mtrudu/offline_search_validation_20261211/installed-10041553/`.

The initial installation attempt (10041197) built/installed the wheel but could not import
the editable `ksgpu` dependency: adding its old site-packages directory does not
execute that directory's `.pth` hook. The corrected script exposes the existing
`ksgpu` checkout explicitly while requiring PIRATE itself to load from the new
isolated installation.

The validation wheel **reuses unchanged compiled PIRATE binaries** from the
compatible existing build. It does not validate a fresh C++/CUDA rebuild. The
normal Makefile still declares the new Python modules and tests for packaging.

## Measurement scope

The tiny fixture checks correctness and orchestration. It is not a production
CHORD throughput benchmark. Reported stage durations are host wall times;
output/grouping includes producer waits and, when requested, map writes.
Native allocation tracking covers dedispersion buffers. The grouper workspace
reserve is an estimate, with data-dependent candidate allocations additional;
CuPy pool measurements are sampled rather than an exhaustive GPU high-water
trace. Compact candidate catalogues grow in host memory with the number of
detected candidates.

This workflow retains analytic weighting from supplied noise variances. It
does not implement exact significance corrections for arbitrary missing data.
