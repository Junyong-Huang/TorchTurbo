# LingBot-VLA-V2 6B token-MoE action expert

Scope: the 36-layer token-MoE action expert of `robbyant/lingbot-vla-v2-6b`
(the Qwen3-VL backbone stays dense). The CPU acceptance path truncates the
expert stack and never downloads the 28 GB checkpoint.

## Official reference

The block is transcribed from the official repository
`https://github.com/Robbyant/lingbot-vla-v2` at commit
`be969b8fd117fb70550c5d4bf4bc328211b5b1b6`:

- `lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py` --
  `Qwen2TokenMoeBlock`, `Qwen2FusedExperts`;
- `lingbotvla/distributed/moe/moe_layer.py` and `moe_utils.py` -- the fused
  group-GEMM dispatch and token permutation;
- `lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py` --
  `_install_moe_blocks`, which replaces `qwen_expert.model.layers[i].mlp` on
  every layer in `token_moe_layers` and hard-codes `norm_topk_prob=True`.

## Module tree and checkpoint names

`LingbotTokenMoe` replaces the action-expert MLP of a MoE layer, so the
checkpoint keys are preserved:

| Key suffix | Shape |
| --- | --- |
| `mlp.gate.weight` | `[32, 768]` |
| `mlp.experts.gate_proj` | `[32, 512, 768]` |
| `mlp.experts.up_proj` | `[32, 512, 768]` |
| `mlp.experts.down_proj` | `[32, 768, 512]` |
| `mlp.shared_expert.gate_proj.weight` | `[704, 768]` |
| `mlp.shared_expert.up_proj.weight` | `[704, 768]` |
| `mlp.shared_expert.down_proj.weight` | `[768, 704]` |
| `mlp.e_score_correction_bias` | `[32]` |

`LingbotVLAV2Model.build_action_expert_mlp(layer_idx)` is the replacement
seam; it returns the block for layers listed in `config.moe_layers`.

## Router

1. Router logits are computed in fp32: `F.linear(x.float(), gate.weight.float())`.
2. `sigmoid` or `softmax` activation; the run config uses `sigmoid`.
3. `e_score_correction_bias` is added for top-k selection only. The run
   config sets `bias_update_speed=0`, so the buffer is not updated here.
4. Top-4 experts per token.
5. Selected weights come from the unbiased scores, are renormalized
   (`norm_topk_prob=True`) and multiplied by `routed_scaling_factor=4.0`.
6. The shared expert (704 wide, no gate for this run config) is added to
   every token.

## Backend policy

- Checkpoint/canonical storage is the fused 3D expert tensor layout.
- The checkpoint config requests `moe_implementation="fused"`.
- `resolve_moe_backend(requested, device)` owns the policy: a fused request on
  CPU falls back to `eager`; a fused request on a CUDA device is kept.
- The eager backend computes the routed experts with the reference grouped
  dispatch (`FusedRoutedExperts.expert_mlp` over selected tokens), which is
  equivalent to the official eager and fused formulations.
- The fused group-GEMM kernel itself is reserved for the GPU L3/L4 path;
  `_fused_expert_forward` raises `NotImplementedError` until that kernel lands
  instead of silently running a fake fused path.
- `ExpertParallelLayout` records EP=1 and reserves `Shard(0)` on
  `experts.gate_proj/up_proj/down_proj`; `shard_experts(ep_size>1, ...)`
  raises `NotImplementedError`.

## Verification

```text
$ pytest tests/models/test_lingbot_vla_v2_6b_moe.py -x -q
27 passed

$ python tools/lingbot_vla_v2_6b/check_moe_routing.py \
    --config hf/lingbot-vla-v2-6b/config.json --layers 2 --device cpu \
    --topk 4 --num-experts 32 --routed-scaling-factor 4.0 --activation sigmoid
device=cpu layers=2 topk=4 num_experts=32 routed_scaling_factor=4.0 ...
  expert_weight_shapes=PASS
  topk_selection=PASS
  routed_scaling=PASS weight_sum=4.000000 expected=4.0
  output_vs_reference=PASS max_abs_diff=3.874e-07 atol=1.0e-05
PASS: token-MoE routing, expert shapes, routed scaling and output match the
reference MoE implementation

$ python tools/lingbot_vla_v2_6b/align_moe_logits.py \
    --config hf/lingbot-vla-v2-6b/config.json --layers 2 --device cpu \
    --atol 2e-3 --seed 0
config=... implementation=fused atol=2.0e-03 seed=0
layer=0 requested=fused active=eager tokens=16 reference_abs_max=7.099979e-01 \
  max_abs_diff=2.757e-07 grouped_abs_diff=0.000e+00 ...
layer=1 requested=fused active=eager tokens=16 reference_abs_max=8.504437e-01 \
  max_abs_diff=3.576e-07 grouped_abs_diff=0.000e+00 ...
PASS: token-MoE logits match the official eager and grouped reference
implementations; CPU resolved the fused request to eager
```

The reference path in `tools/lingbot_vla_v2_6b/_moe_reference.py` is written
from the official code and does not import the TorchTurbo MoE module.

## Test coverage

- checkpoint shapes: every fused tensor key/shape of `layers.0.mlp` matches
  the safetensors summary, and the module parameter count equals the
  checkpoint element count for that layer;
- 36-layer structure: every layer builds at the checkpoint prefix
  `model.qwenvl_with_expert.qwen_expert.model.layers.{i}.mlp`, in order,
  with the same six modules and the correction-bias buffer;
- router: top-4 uniqueness/range, top-k selection on sigmoid and softmax with
  the checkpoint's 32 experts, bias-only selection, `routed_scaling_factor`
  of 4.0 and 1.0, `norm_topk_prob=False` keeps raw scores;
- dispatch: module output/reference alignment, shared expert and optional
  sigmoid gate, deterministic finite forward, backward through both the eager
  and CPU-fallback blocks;
- EP=1 layout and the reserved expert-dimension shard interface.
