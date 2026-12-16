# CHORD sub-band searches

Choose one dedispersion YAML below for the eight-beam streaming example in
[intensity-search-tools](https://github.com/MattTrudu/intensity-search-tools/tree/a26123dc1dabed3a28210501f0769c1ea21aac32/examples/streaming_eight_beams).
All six use 28,160 channels over 300–1500 MHz, 1 ms samples, 2,048 samples per
chunk, eight beams per GPU, two beams per batch and four active batches.

| YAML | Counts from sixteenths to full band | Windows per primary tree | Early triggers for widths 32, 16, 8, 4 |
| --- | --- | ---: | --- |
| [full_band.yml](full_band.yml) | `[0, 0, 0, 0, 1]` | 1 | `[0, 0, 0, 0]` |
| [halves.yml](halves.yml) | `[0, 0, 0, 3, 1]` | 4 | `[0, 1, 1, 1]` |
| [quarters.yml](quarters.yml) | `[0, 0, 7, 3, 1]` | 11 | `[0, 1, 2, 2]` |
| [eighths.yml](eighths.yml) | `[0, 8, 7, 3, 1]` | 19 | `[0, 1, 2, 3]` |
| [sixteenths.yml](sixteenths.yml) | `[5, 8, 7, 3, 1]` | 24 | `[0, 1, 2, 3]` |
| [standard.yml](standard.yml) | `[5, 9, 7, 3, 1]` | 25 | `[0, 1, 2, 3]` |

Each search includes the full band and the wider windows. For example,
`quarters.yml` searches the full band, three overlapping halves and seven
overlapping quarters. The fractions refer to dispersion delay across the
band. Their widths in MHz vary. The standard CHORD search includes one
additional eighth compared with `sixteenths.yml`.

All profiles retain four primary DM trees. An early trigger needs a window
at the corresponding level, so the first three profiles use fewer early
triggers. To isolate the effect of changing the windows, set
`num_early_triggers` to zero on **all four trees** in copies of **all**
profiles being compared. Both choices are compiled. Keep the simulation
YAML, seed, noise backend and grouper fixed between runs.

## Update and check the build

Use a GPU environment with [PIRATE's native dependencies](../../../notes/install.md)
and CuPy. In a clean, editable PIRATE checkout on `test/chord-offline-search`,
run the following from the repository root.

```sh
git pull --ff-only
git submodule update --init --recursive
make -j 4
python examples/offline_search/chord_subbands/check_profiles.py
```

The check loads the installed PIRATE module and looks up every primary and
early-trigger kernel without allocating search buffers. If you have local
edits to `makefile_helper.py`, keep that checkout and build a separate clone
of the testing branch. For a new checkout, follow the editable install
steps in the installation guide so the simulator imports the new build.

## Run a simulation

Use `intensity-search-tools` on `feature/baseband2fil` (tested at
`a26123dc`) in the same environment. After installing or updating the
simulator, run `python -m pip install -e .` from its repository root to
build the noise extension and register `simulate_and_search.py`.

From the PIRATE root, with the simulator checkout alongside it and one GPU
available, run the following with a fresh output path.

```sh
example=../intensity-search-tools/examples/streaming_eight_beams
profiles=examples/offline_search/chord_subbands
profile=quarters
simulate_and_search.py \
    --config "$example/simulation.yml" \
    --dedispersion-config "$profiles/$profile.yml" \
    --grouper-config "$example/grouper.yml" \
    --gpu 0 --output "$profile.asdf" --log
```

Change `profile` to select another row. The explicit dedispersion path
overrides the one in `simulation.yml`. Switching profiles needs no rebuild.
The simulator streams data to PIRATE in memory and writes a candidate
catalogue and a JSON report.

## What to check

With seed 12345 on an NVIDIA A40, each profile processed all 40 chunks in
each of eight beams. Each recovered the pulse in all eight beams within
0.1 pc cm⁻³ of DM 200 and 10 ms of 40 seconds at the full-band low edge.
The quarters run also returned a candidate in beam 0 at DM 188.74, 39.508 s
and S/N 10.05. Match candidates to the injection by beam, DM and time
before counting recoveries. A bright broadband pulse is a smoke test.
Use spectrally restricted injections to measure how narrower windows affect
completeness.
