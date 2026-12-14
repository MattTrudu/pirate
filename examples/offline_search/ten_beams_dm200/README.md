# Ten-beam DM-200 observation

This portable recipe reproduces the full-size workload prepared on Fir for
testing `run_offline_search` on another CHORD compute system. The YAML files
contain relative paths. Generated observations and catalogues belong in a
separate working directory.

Use this PIRATE testing branch together with
[`intensity-search-tools` at `9b729af`](https://github.com/MattTrudu/intensity-search-tools/tree/9b729af5fb57c1894bff1a58f777e9b535dee703)
(`feature/baseband2fil`). Build/install the native dependencies for the target
GPU and CUDA environment following [PIRATE installation](../../../notes/install.md).
Install the simulator in that environment, or use a separate CPU environment
for generation. The search environment also needs its observation reader.

## Workload

| Parameter | Value |
| --- | --- |
| Beams | Ten tracking beams: one on-source, nine on a 0.25-degree ring |
| Beam response | Existing Pathfinder primary/coherent beam model |
| Frequency grid | 28,160 nonuniform channels, 300--1500 MHz |
| Time bins | Exactly 1 ms |
| Requested duration | 80 s minimum |
| Actual duration | 81.92 s: 40 complete chunks of 2,048 bins |
| Stored samples per beam | 81,920, all containing simulated data |
| Data packing | Signed int4 with float16 scale/offset pairs per 256 bins |
| File size | Approximately 11.9 GB |
| Noise seed / CPU workers | 12345 / 10 |
| FRB | DM 200 pc cm^-3, Gaussian FWHM 5 ms, flat spectrum, no scattering |
| FRB time reference | Pulse centre at 40 s at the full-band low edge, 300 MHz |
| Input S/N | 100 before beam attenuation |
| Search execution | Ten beams per GPU, two per batch, two active batches |

The same physical FRB is seen through all ten beam responses, with independent
noise in each beam. S/N varies by beam and need not equal the input ideal S/N
after beam attenuation and searching a discrete pulse bank. The simulator's
`width_sigma_ms` is Gaussian sigma; its value in this recipe gives 5 ms FWHM.

The supplied dedispersion YAML retains the standard full CHORD tree settings.
It controls the simulator's frequency grid, cadence and chunk length. The
duration extension contains valid generated data, with zero physical padding.

## Generate on CPUs

From the PIRATE repository root, choose a working directory outside the source
checkout and copy the three YAMLs:

```sh
test_dir=/path/to/work/pirate-10beam-test
mkdir -p "$test_dir"
cp examples/offline_search/ten_beams_dm200/*.yml "$test_dir/"
cd "$test_dir"
simulate_search.py --config simulation.yml
```

Run the simulator in a CPU compute allocation with ten workers/CPUs. The Fir
job requested 32 GiB host RAM and used node-local scratch for mapped arrays.
Allow at least 25 GB free when the staged arrays and final ASDF share the same
filesystem. With the enabled `log` setting, `observation.asdf.json` records generation
stages. The ASDF file itself contains the noise variances, seed and sampling
provenance needed by the reader.

To compare search performance on exactly the same data, transfer the previously
generated ASDF instead and use the matching dedispersion/grouper YAMLs here.

## Search in a GPU allocation

The Fir job requested one full H100 80GB, eight CPUs and 128 GiB host RAM.
Host history buffers are a significant part of the full search configuration;
check the target allocation's host RAM as well as GPU memory. Inspect the
native resource estimate within the target GPU allocation:

```sh
cd "$test_dir"
python -m pirate_frb show dedisperser --resources dedispersion.yml
run_offline_search observation.asdf \
    --dedispersion-config dedispersion.yml \
    --grouper-config grouper.yml \
    --output candidates.asdf --gpus 0
```

The native estimate covers the dedisperser. Leave additional memory for
grouping, input buffers and candidate arrays. The combined command also checks
its GPU buffer estimate before allocating the producer's large buffers.
Adapt scheduler account, resource requests and environment setup to CHORD.
Full S/N maps are optional; the command above writes the compact catalogue.

For the comparison, record software revisions and GPU model; generation,
staging and search times separately; peak host RAM and GPU memory; catalogue
coverage and recovered candidates per beam near DM 200 and 40 s. There should
be 400 covered beam/chunk pairs. Retain the candidate quality flags when
assessing pulse recovery. See the [offline-search guide](../../../docs/source/offline_search.md)
and [existing validation results](../../../validation/offline_search_results.md)
for timing and boundary conventions.
