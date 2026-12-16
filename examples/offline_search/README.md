# Combined offline observation search

For CHORD simulations, see the [six sub-band profiles](chord_subbands/README.md)
and the [ten-beam injection example](ten_beams_dm200/README.md).

This example supplies a supported subscale dedispersion configuration and a
separate matching grouper configuration. It requires the normal PIRATE GPU
environment and the `intensity_search_tools` Python package. Run GPU searches in
a compute allocation on a cluster.

The configuration uses the existing toy kernel family: 640 channels spanning
400–800 MHz, 1 ms sampling and 256 samples per input chunk. It is an introductory
fixture, not a production CHORD search profile.

From the repository root, optionally create a small seeded, one-beam noise
observation with the current simulator:

```sh
simulate_search.py \
    --output observation.asdf \
    --start-utc 2026-01-01T00:00:00Z \
    --duration 16 \
    --seed 137 \
    --dedispersion-config examples/offline_search/dedispersion.yml
```

No pulses are requested, so this is a smoke fixture rather than an injection
recovery test. The simulator rounds the duration up to complete chunks of real
simulated data. Existing files are not overwritten by default.

Search it on one visible GPU:

```sh
run_offline_search observation.asdf \
    --dedispersion-config examples/offline_search/dedispersion.yml \
    --grouper-config examples/offline_search/grouper.yml \
    --output candidates.asdf \
    --gpus 0
```

Add `--save-maps` to produce `candidates_maps/frame_b<ID>_t<CHUNK>_snrmap.asdf`.
Then the existing standalone grouper can rerun on those saved maps:

```sh
python -m pirate_frb run offline_grouper candidates_maps \
    examples/offline_search/grouper.yml \
    --device 0 --output regrouped_candidates.asdf
```

The combined search requires matching dedispersion and grouping batch sizes.
The standalone regrouping run may choose a different grouper batch size. All
grouping remains per beam. Multi-GPU selection uses `--gpus 0,1`, but this
one-beam fixture has only one assignment and therefore does not demonstrate
multi-GPU throughput.

See [the offline search guide](../../docs/source/offline_search.md) for validation,
dummy-beam padding, prefix handling and output provenance.
