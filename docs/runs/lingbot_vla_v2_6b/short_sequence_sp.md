# LingBot-VLA-V2 6B short-sequence parallelism decision

Scope: why the first adaptation does not enable Ulysses sequence parallelism
or context parallelism (CP), how the decision is enforced in code, and when to
revisit it. The checkpoint is `robbyant/lingbot-vla-v2-6b`; the CPU acceptance
path truncates the model and never downloads the 28 GB checkpoint.

## Workload envelope

| Knob | Value | Source |
| --- | --- | --- |
| `max_seq_len` | 2048 | official V2 data config |
| `tokenizer_max_length` | 75 | adaptation brief (official YAML stores 72) |
| Cameras | 3 (top, wrist left, wrist right) | official V2 data config |
| Image size | 256 x 256 | official V2 data config |
| Image tokens per camera | 64 | `(256 / 16 / 2)^2` with patch 16 and merge 2 |
| Image tokens per sample | 192 | 3 cameras |
| State tokens on the backbone row | 1 | joint state token |
| Action suffix tokens | 51 | action expert only (`1 + chunk_size`) |
| Registered model key | `lingbot_vla_v2_6b` | registry |

A full sample therefore contributes fewer than 300 backbone tokens. The
2048-token row exists for packing several samples and frames per row, not for
a single long document. Both the 2048-token ceiling and the 75-token text cap
are far below the 8192-token threshold where sequence parallelism starts to
pay for itself.

## Decision

- `get_parallel_plan()` returns `sp_size=1`; the policy dataclass also fixes
  `sp_size=1` for both presets.
- `SEQUENCE_PARALLEL_MIN_TOKENS = 8192` in
  `src/torchturbo/models/lingbot_vla_v2_6b/parallel_plan.py`; a 2048-token row
  is not applicable, a 8192-token row is.
- The official V2 training YAML also sets `ulysses_parallel_size: 1`, so the
  decision matches the reference stack instead of second-guessing it.
- No Ulysses attention interface is registered. `register_sp_attention_interface`
  raises `NotImplementedError` for any `sp_size > 1` instead of silently
  keeping a replicated sequence. The backbone keeps the engine attention
  implementation (eager on CPU, flash attention on GPU).
- The sequence-slicing boundary is still declared at the Qwen3-VL text model
  entry, so an SP implementation has one documented seam; at `sp_size=1` the
  spec is inactive.
- `tools/lingbot_vla_v2_6b/parallel_plan.py --check` prints
  `ulysses_cp=disabled` and fails if a plan enables SP.

## Why SP does not pay at 2048 tokens

1. Activation memory is second to parameter memory. The CPU subset (2 text
   layers, 1 vision block, 2 expert layers) keeps 3.04 GiB of fp32 parameters
   plus 3.04 GiB of gradients against 1.47 GiB of activations. SP does not
   reduce parameters or gradients; FSDP2 handles those.
2. The GPU reference already removes most activation memory. With FSDP2 shard
   degree 16, bf16 and gradient checkpointing, the full 6.21B model keeps
   0.73 GiB of activations per rank. Splitting that across ranks saves little.
3. The collective cost is comparable to the saving. A Ulysses all-to-all moves
   roughly `2 * (sp - 1) / sp * seq * hidden` elements per layer per direction:
   about 5.2M bf16 elements (about 10.5 MB) at `sp=2` for 2048 tokens and
   hidden 2560, while the checkpointing scheme already bounds the stored
   activations.
4. The fusion boundary complicates slicing. Image patches are merged into text
   tokens inside the Qwen3-VL model, so an SP implementation must slice after
   fusion and carry media-aware `cu_seq_lens`. That is extra correctness risk
   for a workload that fits comfortably without it.

## What is reserved for a future long-sequence version

- `FSDPParallelPlan.sp_size` and the engine override path already carry an SP
  size; the default plan pins it to 1.
- `TurboLingbotVLAV2ForConditionalGeneration.get_sequence_parallel_input_slicing_spec`
  marks the text-model entry as the first sliceable boundary, after media
  fusion.
- `register_sp_attention_interface` is the single place that must swap in the
  Ulysses interface once CP is implemented; today it rejects `sp_size > 1`.
- `on_parallelized` keeps EP at 1 and rejects any larger EP, so an SP change
  cannot silently collide with an expert-parallel run.

## Revisit criteria

Enable Ulysses/CP only when at least one of these holds:

- a packed row exceeds 8192 tokens after a tokenizer or data change (for
  example long video history or many camera frames per row);
- per-rank activation memory remains the bottleneck after FSDP2 sharding and
  gradient checkpointing at the target cluster scale;
- the measured all-to-all cost is below the measured memory saving.

The implementation must then: slice after media fusion, handle `cu_seq_lens`
for packed multimodal rows, register the Ulysses interface, re-run the logits
alignment against the reference at `sp_size=1`, and record throughput and
memory numbers before enabling SP by default.

## Verification

- `python tools/lingbot_vla_v2_6b/parallel_plan.py --config hf/lingbot-vla-v2-6b/config.json --seq-len 2048 --layers 2 --world-size 1 --ep 1 --check`
- `python tools/lingbot_vla_v2_6b/estimate_memory.py --config hf/lingbot-vla-v2-6b/config.json --seq-len 2048 --layers 2 --device cpu --budget-gb 16 --check`
- `tests/models/test_lingbot_vla_v2_6b_short_sequence_sp.py` pins this document
  to the code constants and to the model hooks.
