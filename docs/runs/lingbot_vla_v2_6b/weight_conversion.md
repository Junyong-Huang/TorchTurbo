# LingBot-VLA-V2 6B weight conversion and EP mapping

Task: `lingbot_vla_v2_6b-t5` (T5). This document records the HF checkpoint
<-> TorchTurbo engine mapping, the three kinds of sharding that meet in this
model, and the EP=1 contract the CPU acceptance path verifies.

Pinned sources:

| Source | Revision |
| --- | --- |
| `robbyant/lingbot-vla-v2-6b` | `11c703bf6a5c1f45b3b69168482da11fdbba53d7` |
| `Robbyant/lingbot-vla-v2` | `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` |
| `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |

The 25.5 GB checkpoint is never downloaded for L0-L2. The tests and tools use
the recorded safetensors key/shape summary and a random tiny checkpoint with
the same module tree.

## 1. Checkpoint sharding

The public checkpoint stores 1708 fp32 tensors in six safetensors shards. The
`model.safetensors.index.json` `weight_map` is the authoritative
`{tensor: shard}` table. The conversion tool reads a single
`model.safetensors` or every shard named by the index, and writes a
single-file checkpoint plus a compatible index for its outputs.

This file-level sharding is independent of training-time sharding: a tensor
can live in one shard and still be split across ranks by FSDP2 or EP.

## 2. Key mapping

The adapter preserves the checkpoint module tree, so nearly every key keeps
its name. The map in
`src/torchturbo/models/lingbot_vla_v2_6b/weight_map.py` classifies every tensor
so an unexpected key fails loudly instead of being copied silently.

| Section | Prefix | Rule | Notes |
| --- | --- | --- | --- |
| Backbone text | `model.qwenvl_with_expert.qwenvl.model.language_model.*` | `backbone` | plain Qwen3-VL keys: layers, norms, tied embedding |
| Vision tower | `model.qwenvl_with_expert.qwenvl.model.visual.*` | `backbone` | 24 blocks, `merger`, 3 `deepstack_merger_list` stacks |
| Action expert | `model.qwenvl_with_expert.qwen_expert.model.*` | `action_expert` | 36 Qwen2 layers, AdaNorm gamma/beta pairs, router, shared expert |
| Fused routed experts | `...qwen_expert.model.layers.N.mlp.experts.*` | `fused_expert` | three 3D tensors per layer |
| Action head | `model.state_proj`, `model.action_in_proj`, `model.action_out_proj`, `model.action_time_mlp_in`, `model.action_time_mlp_out` | `action_head` | flow-matching projections |
| Optional heads | `model.depth_align_head`, `model.*_video_align_head`, `model.*task_proj` | `optional` | dropped when `align_params` is empty |

The fused routed-expert layout matches the checkpoint exactly:

| Key | Shape |
| --- | --- |
| `...layers.N.mlp.gate.weight` | `[32, 768]` |
| `...layers.N.mlp.experts.gate_proj` | `[32, 512, 768]` |
| `...layers.N.mlp.experts.up_proj` | `[32, 512, 768]` |
| `...layers.N.mlp.experts.down_proj` | `[32, 768, 512]` |
| `...layers.N.mlp.shared_expert.{gate,up}.weight` | `[704, 768]` |
| `...layers.N.mlp.shared_expert.down_proj.weight` | `[768, 704]` |
| `...layers.N.mlp.e_score_correction_bias` | `[32]` |

`e_score_correction_bias` is a persistent router buffer, not a learned
parameter. It travels through the same common-key path as the other action
expert tensors.

The flow-matching head keeps the checkpoint projection names and shapes:
`state_proj`/`action_in_proj` `[768, 55]`, `action_out_proj` `[55, 768]`,
`action_time_mlp_in` `[768, 1536]`, `action_time_mlp_out` `[768, 768]`.
`max_action_dim=55` fixes the projection width; `action_dim=8` only slices the
loss, so it never rescales a checkpoint tensor.

### Deleted tensors

The adapter removes both language-model heads (`use_lm_head=false`) and the
action expert's own input embedding. The tied Qwen3-VL input embedding supplies
the logits, so an `lm_head` tensor is classified as optional and dropped
instead of being mapped. The checkpoint's unused distillation heads are in the
same optional class.

## 3. EP=1: routed experts stay whole

The first SFT adaptation runs with `ep_size=1`, also on the GPU reference. At
EP=1:

- each `mlp.experts.{gate_proj,up_proj,down_proj}` remains one tensor with all
  32 experts on dim 0;
- the engine key equals the checkpoint key (no suffix, no reshuffle);
- no expert all-to-all, no expert permutation metadata and no expert
  broadcasting are required;
- the `LingbotTokenMoe` block routes tokens over all 32 experts and resolves
  `fused` to the CPU eager fallback when no CUDA kernel exists.

`LingbotWeightMap.plan()` reports six `fused_expert` tensors for a two-layer
tiny checkpoint, and every one is reproduced byte-exactly by the roundtrip.

## 4. Reserved EP>1 shard mapping

The shard contract is recorded now so a later EP run does not change the
module tree. The expert dimension is dim 0, matching the official training
code's `Shard(0)` placement:

```python
"model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.gate_proj": Shard(0),
"model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.up_proj": Shard(0),
"model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.down_proj": Shard(0),
```

At `ep_size > 1` the map:

1. requires `num_experts % ep_size == 0`;
2. slices dim 0 into `num_experts / ep_size` local experts;
3. emits reserved virtual keys `<fused_key>__ep<rank>` so the engine's
   distributed loader can plan per-rank shards without renaming modules;
4. concatenates all ranks on dim 0 when converting back, and fails if any
   rank's shard is missing or shapes disagree.

EP>1 is **not** an L0-L2 acceptance target. The CPU path only smokes the
reserved mapping with a random tiny checkpoint (`--ep-size 2`), and
`ExpertParallelLayout` still raises for `ep_size > 1` so a real run cannot
silently replicate every expert. The same reservation appears in
`FUSED_EXPERT_EP_PATTERN` in `parallel_plan.py`.

## 5. Relationship to FSDP2 and sequence parallelism

Three different splits meet in this model and must not be conflated:

| Split | What it splits | Status |
| --- | --- | --- |
| Safetensors sharding | checkpoint files | six public shards; the converter reads all of them |
| FSDP2 `shard=16` | parameter rows/columns inside a rank group | GPU reference only; CPU smoke keeps `shard=1` |
| EP | fused expert dim 0 | EP=1 now; virtual-key contract reserved for EP>1 |

FSDP2 sharding applies to the flattened parameter, including a fused expert
tensor, but it does not change the number of experts per rank. EP changes the
expert ownership. A future EP run keeps FSDP2 for the non-expert parameters
and adds the EP split for `mlp.experts.*`; the weight map's virtual keys are
what bridge the two views.

Sequence parallelism is orthogonal and stays off: `max_seq_len=2048` and
`tokenizer_max_length=75` are short-sequence settings, `ulysses_parallel_size`
is 1, and `register_sp_attention_interface` rejects SP>1. No Ulysses/CP
mapping is needed for the weight conversion.

## 6. Conversion usage

Tiny random checkpoint, exact HF -> engine -> HF roundtrip:

```text
$ python tools/lingbot_vla_v2_6b/convert_weights.py \
    --tiny --layers 2 --hidden-size 64 --roundtrip --out /tmp/lingbot_vla_v2_6b_rt
tiny checkpoint: layers=2 hidden_size=64 tensors=103 elements=664503
hf-to-engine: tensors=103 counts={'backbone': 50, 'action_expert': 37, \
  'fused_expert': 6, 'action_head': 10} optional_dropped=0 ep_size=1 ep_rank=0
roundtrip: tensors=103 max_abs_diff=0.0 exact=True
PASS: hf-to-engine mapping covered backbone, action expert, fused experts \
  and action head at EP=1
```

A real checkpoint directory works the same way:

```text
$ python tools/lingbot_vla_v2_6b/convert_weights.py \
    --source /path/to/lingbot-vla-v2-6b --out /tmp/lingbot_engine
$ python tools/lingbot_vla_v2_6b/convert_weights.py \
    --source /tmp/lingbot_engine/engine --direction engine-to-hf \
    --out /tmp/lingbot_hf
```

Outputs are `tiny_hf/`, `engine/`, `roundtrip_hf/` and
`conversion_report.json`. The tool does not download weights; it only reads
paths the caller provides.

## 7. Engine integration status

`LingbotWeightMap` is the source of truth for name classification, fused
expert handling and the EP reservation. The tool and the test suite exercise
it directly. The `get_weight_converter` hook is intentionally left at the
`BaseWeightConverter` default until the 36-layer action-expert stack is
instantiated in the adapter: the engine converter API is driven by the names
of live parameters, and today's module tree contains the backbone, vision
tower and action-head projections only. Wiring a converter for parameters
that do not exist yet would be speculative code.

When the expert stack lands, `get_weight_converter` should return a
`BaseWeightConverter` subclass that:

- uses `classify_key` / `to_hf_name` for the common keys;
- treats `mlp.experts.*` as the fused expert group and uses
  `LingbotWeightMap.split_expert` for EP>1 loads;
- marks `mlp.e_score_correction_bias` as a persistent buffer so the saver
  roundtrips it.

## 8. Verification

```text
$ pytest tests/models/test_lingbot_vla_v2_6b_weights.py -x -q
19 passed
```

Coverage:

- every key in the pinned checkpoint summary classifies into a mapped section;
- a synthetic 36-layer stack classifies 108 fused expert tensors;
- the tiny checkpoint roundtrips exactly at EP=1;
- the reserved EP=2 split/merge roundtrips exactly, rejects indivisible expert
  counts and missing shards;
- optional heads are dropped, unknown keys and non-tensor values fail loudly;
- the CLI roundtrip and `engine-to-hf` direction produce matching files.
