# LingBot-VLA-V2 6B GPU profiling and performance report

Scope: the step-time baseline, the MFU definition, the profiler window and the
tool that ranks the parallel-degree search. The topology and search grid are
documented in `perf_search.md`; this page covers what the GPU run measures and
how to read the numbers.

No performance target exists yet. The goal is a reproducible baseline plus the
data needed to choose a topology later.

## Baseline report

`scripts/bench/lingbot_vla_v2_6b.sh` writes `reports/perf/<name>.json` with:

| Section | Content |
| --- | --- |
| `steps.step_time_ms` | median, mean, p90, min, max and stddev over the measured steps; the FSDP2 cluster time is the max across ranks |
| `steps.tokens_per_second` | tokens processed per wall-clock second, using the cluster step time |
| `steps.cluster_step_time_ms` | per-step max across ranks, reported only for multi-process runs |
| `mfu` | parameter count, dense-equivalent FLOPs, achieved TFLOP/s per device, peak and MFU |
| `profiling` | profiler step count, chrome trace path, collective share and heaviest device kernels |
| `environment` | torch/CUDA versions, device name, host, world size |

The timing covers zero-grad, forward, the combined language plus flow-matching
action loss, backward and the AdamW step, with a device synchronize around the
step. Warmup steps absorb `torch.compile` and allocator warmup.

## MFU definition

MFU uses `6 * N * T` model FLOPs per device:

- `N` is the measured parameter count of the instantiated model (Qwen3-VL
  backbone plus the flow-matching action head).
- `T` is `batch_size * seq_len` for one step.
- Each device is treated as computing the full model. FSDP2 all-gathers the
  parameters and every rank computes its local data, so the per-device FLOPs do
  not shrink with the shard degree.

`achieved_tflops_per_device = 6 * N * T / step_seconds`, and
`mfu = achieved_tflops_per_device / peak_tflops_per_device`.

The estimate is intentionally simple. It ignores attention score/value FLOPs
and counts gradient-checkpoint recompute as zero; a checkpointed run does one
extra forward, so the true hardware utilization is up to about 1.33x higher.
The report repeats this string under `mfu.approximation`.

The peak table covers common cluster parts (B200, H200/H100/H800, A100/A800,
L40S/L40, RTX 4090, A10G) and is a vendor-spec convenience. Pass
`--peak-tflops` when the device is missing or the deployed clock differs; the
report records `peak_source` as `override` or `device-table:<label>`.

## Profiler window

After the timed steps, the harness runs a short `torch.profiler` window over
`--profile-steps` steps (default 2). Profiling is on by default; pass
`--no-profile` to skip it. Every rank runs the profiled steps so collectives
stay in sync, and rank 0 writes the chrome trace to `<report stem>.trace.json`
(override with `--trace`).

The report derives two numbers from the profiler:

- `collective_time_ms_per_step`: summed NCCL kernel device time per step.
- `collective_share`: NCCL kernel time divided by all kernel device time.

`collective_share` is a kernel-time ratio, not serialized wall time. FSDP2
prefetches the next unit's all-gather while the current unit computes and
overlaps the reduce-scatter with the backward pass, so part of that kernel time
runs concurrently with compute. The report carries the same note under
`profiling.overlap`. Use the ratio to compare candidates (shard degree,
checkpointing, compile), not as a communication-stall measurement.

The local CPU smoke path exercises the same profiler code. CPU-only profiling
reports zero device time, which is expected: the metric is device (GPU) time.

## Ranking the search

Each candidate writes its own report under `reports/perf/search/`. Aggregate
them with:

```bash
python tools/lingbot_vla_v2_6b/perf_report.py \
    --reports-dir reports/perf/search \
    --baseline reports/perf/lingbot_vla_v2_6b.json \
    --output reports/perf/lingbot_vla_v2_6b_summary.json \
    --markdown reports/perf/lingbot_vla_v2_6b_summary.md
```

The tool orders candidates by median step time, records the speedup against
the baseline, marks the best candidate and refuses duplicate candidates or
reports from different model keys. Trace files are ignored, so a directory
holding both reports and traces is safe to point at.

Search workflow:

1. Run the baseline command once.
2. Emit the candidate commands:
   `python tools/lingbot_vla_v2_6b/perf_search.py --emit-commands`.
3. Run each candidate on the GPU cluster (each command fixes world size 16 and
   varies the shard degree, checkpointing and compile flags).
4. Aggregate the reports with `perf_report.py` and attach the summary to the
   adaptation record.

## Recorded optimization levers

- Shard degree: 1, 2, 4, 8, 16 at a fixed 16-device world. Degrees below 16
  run hybrid sharded data parallel, so the replicate groups all-reduce
  gradients in addition to the intra-group shard collectives.
- Activation checkpointing: trades recompute for activation memory.
- `torch.compile`: trades warmup and compile time for steady-state kernel
  quality; the first warmup step absorbs the compile.
- Communication overlap: FSDP2 prefetch and reduce-scatter overlap are on by
  default and are the only overlap optimization recorded here. There is no
  sequence-parallel collective to overlap because the 2048-token workload keeps
  SP off.

## Limits of the baseline

- The 36-layer token-MoE action expert is not instantiated by the adapter yet;
  the measured model is the Qwen3-VL backbone plus the action head. The report
  records this under `scope`, and the MFU uses the measured parameter count, so
  it is not inflated by the missing expert.
- The tied input/output embedding and the action projections are replicated,
  not FSDP2 units, because the vocabulary matmul runs outside the embedding's
  FSDP unit. Their optimizer work is timed by a separate AdamW instance.
- All ranks use the same synthetic batch. The synthetic bench therefore
  measures per-device compute and shard communication, not data-parallel
  throughput scaling.
- The synthetic batch has no media tensors, so the vision tower is built but
  not executed. The step still runs the full vocabulary matmul, the flow
  matching head and the backward pass.
