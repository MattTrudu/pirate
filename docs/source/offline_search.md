# Offline search of an intensity observation

`run_offline_search` reads one multi-beam intensity ASDF observation, performs
GPU dedispersion and per-beam candidate grouping, and writes one candidate ASDF.
It streams maps directly between the two stages on the selected GPU. It does
not require intermediate map files, a running server, or the online transport.

Install PIRATE in its normal GPU environment and install
[intensity-search-tools](https://github.com/MattTrudu/intensity-search-tools)
in the same environment. The observation dependency is imported only by the
observation-search path; its Python namespace is `intensity_search_tools`.
An existing PIRATE native build may be reused for Python adapter validation, but
that is distinct from validating a complete fresh native rebuild. Validation
reports should identify which was performed.

```sh
run_offline_search observation.asdf \
    --dedispersion-config dedispersion.yml \
    --grouper-config grouper.yml \
    --output candidates.asdf \
    --gpus 0
```

The command is also available as `python -m pirate_frb.run_offline_search`.
The `examples/offline_search/` directory supplies two separate YAML files and a
command to generate a small aligned noise fixture. The source files are also
available as downloads: {download}`example README <../../examples/offline_search/README.md>`,
{download}`dedispersion YAML <../../examples/offline_search/dedispersion.yml>` and
{download}`grouper YAML <../../examples/offline_search/grouper.yml>`.

## Input validation

The input is a versioned intensity observation produced by `baseband2pirate` or
`simulate_search.py`, not a directory of legacy frame files. The existing
standalone offline commands retain their legacy workflows.

Frequency-zone counts and edges and the sampling interval must agree with the
dedispersion configuration. The command reports expected and actual values
instead of silently changing the search configuration. Frequency comparisons
permit only a 1e-9 MHz absolute rounding tolerance. Cadence comparison permits
less than 1e-6 ns of decimal representation error, so 983.04 us and 1 ms are
different cadences.

The unpadded time length must be a positive multiple of
`time_samples_per_chunk`. The chunk length must also satisfy the existing plan
constraints and 256-bin quantization alignment. Physical storage padding does
not make an incompatible `ntime_unpadded` valid. No automatic time padding,
truncation or source-file modification is performed, even for a prefix run.

Both YAML files retain their existing schemas. In this combined command,
`dedispersion.beams_per_batch` must equal
`grouper.execution.beam_batch_size`. A mismatch is an error before processing.
The standalone grouper can still choose its own batch size when reading saved
maps.

## Beam capacity and devices

All stored real beams are processed in their stored order. IDs are preserved
and need not be contiguous. `beams_per_gpu` is the maximum real-beam assignment
size; it is not a requirement on the observation's total beam count.

Workers take whole assignments through the observation before taking another
assignment. With one GPU, 250 beams and a capacity of 100, the assignments are
100, 100 and 50. Multiple selected GPUs share those assignments. CUDA device IDs
are logical IDs within the devices visible to the process, including Slurm's
`CUDA_VISIBLE_DEVICES` restrictions.

For a final assignment containing `R` real beams, batch size `B` and
`A = num_active_batches`, the effective slot count is
`B * max(ceil(R/B), A)`. The configured batch and active-batch counts are retained.
For example, 37 real beams with `B=2, A=2` use 38 slots. Dummy slots contain
missing data and are excluded from candidate rows, catalogue coverage and saved
maps. Grouping remains strictly per real beam.

The command checks memory for both processing stages. It reports an allocation
failure rather than silently reducing the selected execution settings. More
GPUs do not imply proportional speedup: input storage and host-to-device
transfers can limit throughput.

## Options and output products

| Option | Behaviour |
|---|---|
| `--gpus 0,1` | Select distinct visible CUDA IDs; default `0`. |
| `--save-maps` | Save per-beam/per-chunk S/N and argmax maps; default off. |
| `--max-chunks N` | Process at most the first N input chunks per real beam; default all. |
| `--overwrite` | Replace this command's existing output products; default off. |
| `--verbose` | Enable detailed diagnostics; default off. |

`--output /path/candidates.asdf` names one catalogue for all real beams. It uses
the existing event/member tables, with beam IDs, processed coverage, source
timing and processing provenance. Assignment-specific producer configurations
are retained, including the effective beam capacities. IDs and ordering are
independent of GPU completion order.

With `--save-maps`, the sibling directory `/path/candidates_maps/` contains:

```text
frame_b<BEAM_ID>_t<CHUNK_INDEX>_snrmap.asdf
```

These maps use the existing standalone grouper format. The loader accepts
compatible differences in producer beam capacity while retaining scientific
grid, token-encoding and decoding checks. Prefix provenance records the real
observation end so regrouping saved maps does not mistake a limited prefix for
a complete observation.

Without `--save-maps`, full S/N and argmax maps are not copied to host memory or
written to disk. Only compact candidate tables and necessary diagnostics cross
that boundary. Final output publication is atomic. Overwrite does not authorize
removal of unrelated files in a map directory.

## Scientific boundary behaviour

The search uses the existing fast analytic weights based on the supplied noise
variances. Missing input codes still decode to zero; this command does not add
exact significance correction for arbitrary gaps or incomplete coverage, and
it does not renormalize input intensities or change prior dispersion processing.

Each beam's dedispersion and grouper history persists across consecutive chunks.
Existing startup-validity rules are retained. No extra missing intensity chunks
are fed after EOF to drain the dedisperser. At the physical end the grouper
finalizes its own pending candidate state using the established rules. A
`--max-chunks` prefix is marked incomplete and does not receive physical-end
finalization when it stops before the true end.

The observation's doubled integer UNIX-nanosecond centre timestamp is preserved
and projected onto the decoder's left-edge clock without floating epoch loss.
The derived sequence is explicitly observation-local, not an invented hardware
FPGA counter. Fixed and tracking pointings are resolved with the observation
reader's mode-aware helpers.
