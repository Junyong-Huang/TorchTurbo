# LingBot-VLA-V2 6B GPU parallelism profile

Scope: the GPU reference topology, the parallel-degree search grid, and the
benchmark entry point used to establish the step-time baseline on a GPU
cluster. The CPU acceptance path (truncated 2-layer fp32) is documented in the
SFT smoke config; this page covers the L3 topology only. MFU, the profiler
window and the ranking report are documented in `perf_profiling.md`.

The 28 GB checkpoint is never downloaded. The benchmark builds the model from
`hf/lingbot-vla-v2-6b/config.json` plus `backbone_config.json` with random
weights, which measures the training step rather than the weight load.

## Reference topology

| Knob | Value | Source |
| --- | --- | --- |
| FSDP2 shard degree | 16 | adaptation brief |
| world size | 16 | one process per device |
| precision | bfloat16 | adaptation brief |
| activation checkpointing | on | adaptation brief |
| `torch.compile` | on | adaptation brief |
| seq len | 2048 | workload ceiling |
| EP / SP | 1 / 1 | first adaptation; short-sequence decision |

The profile lives in `configs/perf/lingbot_vla_v2_6b_gpu.yaml`. The baseline
topology must also be a member of the search grid, which is asserted when the
profile loads. That keeps the grid and the L3 acceptance command aligned.

Sequence parallelism stays off. `max_seq_len=2048` and
`tokenizer_max_length=75` are far below the 8192-token threshold where a
Ulysses all-to-all amortizes; see `short_sequence_sp.md`. EP stays at 1 because
the fused expert split is reserved for a later adaptation.

## Search grid

The grid is the Cartesian product of:

- shard degree: `1, 2, 4, 8, 16`
- activation checkpointing: `off, on`
- `torch.compile`: `off, on`

That is 20 candidates, run one at a time with the same 2048-token batch. The
world size stays at 16 for every candidate, so the sweep compares shard
degrees on the same device count. A shard degree below 16 runs hybrid sharded
data parallel: FSDP2 shards within the shard group and all-reduces gradients
across the replicate groups. The baseline (`shard=16, checkpointing=on,
compile=on`) is one of them. Resolve the grid and the per-candidate commands
with:

```bash
python tools/lingbot_vla_v2_6b/perf_search.py --check
python tools/lingbot_vla_v2_6b/perf_search.py --json --emit-commands
```

`--check` asserts that the baseline still renders the L3 acceptance command and
exits non-zero if the profile drifts. It only reads local config files, so it
runs on a laptop CPU.

## Benchmark entry point

```bash
bash scripts/bench/lingbot_vla_v2_6b.sh \
    --fsdp-shard 16 --bf16 --grad-checkpoint --use-compile \
    --seq-len 2048 --report reports/perf/lingbot_vla_v2_6b.json
```

The wrapper starts one `torchrun` process per rank, resolves the topology
through `tools/lingbot_vla_v2_6b/bench.py`, and writes a JSON report. Each
measured step covers zero-grad, forward, the combined language plus
flow-matching action loss, backward and AdamW, with a CUDA synchronize around
the step. Per-step times are reduced with a max all-reduce so the report shows
the slowest rank. The report records the timing distribution, tokens per
second, the loss endpoints and the environment.

After the timed steps the harness profiles a short window (two steps by
default) and writes a chrome trace next to the report. Profiling is on by
default; `--no-profile` skips it, `--profile-steps` changes the window,
`--trace` changes the trace path and `--peak-tflops` overrides the device peak
used for MFU. See `perf_profiling.md` for the metric definitions.

`--dry-run` validates flags and prints the resolved plan without building the
model, for example:

```bash
PYTHON=python bash scripts/bench/lingbot_vla_v2_6b.sh \
    --fsdp-shard 16 --bf16 --grad-checkpoint --use-compile \
    --seq-len 2048 --report reports/perf/lingbot_vla_v2_6b.json --dry-run
```

## What the baseline does and does not cover

- The Qwen3-VL backbone and the flow-matching action head are measured. The
  36-layer token-MoE action expert is not instantiated by the adapter yet, so
  its compute is absent from the baseline; the report records this under
  `scope`.
- Only the text and vision transformer blocks are FSDP2 units. The tied
  input/output embedding and the action projections stay replicated: the
  vocabulary matmul runs outside the embedding's FSDP unit, and sharding a tied
  weight would expose a sharded parameter to it. The replicated parameters get
  their own AdamW optimizer because a single optimizer would mix DTensor and
  plain parameters in one foreach kernel.
- The loss uses a synthetic batch (random token ids, padded state, action
  chunk). No media tensors are fed, so the vision tower is built but not
  executed. The step still exercises the full vocabulary matmul, the flow
  matching head and the backward pass.
- Throughput is reported as tokens per second. MFU uses a 6*N*T
  dense-equivalent estimate and the peak table (or `--peak-tflops`); the
  profiler reports the collective share of device time. Both are defined in
  `perf_profiling.md`.

## Local CPU check

The same step loop runs on the truncated CPU profile, which is how the harness
is validated without a GPU:

```bash
python tools/lingbot_vla_v2_6b/bench.py \
    --report /tmp/lingbot_cpu_bench.json --seq-len 32 --fsdp-shard 1 \
    --dtype float32 --layers 1 --warmup-steps 0 --measure-steps 1 \
    --device cpu --no-profile
```

On the laptop CPU this writes a complete report with one measured step. The
result is a harness check, not a performance number. Drop `--no-profile` to
exercise the profiler path as well; CPU device time is zero by definition, but
the trace and the summary are still written.
