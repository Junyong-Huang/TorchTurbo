"""Parallel-policy tests for the LingBot-VLA-V2 6B adapter.

The workload is short-sequence, so the tests pin the two presets the plan
resolves to: a single fp32 CPU process and the 16-way bf16 GPU reference.
They also assert that the fused expert EP split stays reserved while the first
adaptation runs at EP=1.
"""

from __future__ import annotations

import pytest

from torchturbo.engine.utils import match_fqn
from torchturbo.models.lingbot_vla_v2_6b.contract import (
    BACKBONE_TEXT,
    EXPERT,
    VISION_TOWER,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.parallel_plan import (
    CPU_SMOKE_DTYPE,
    DEFAULT_EP_SIZE,
    FUSED_EXPERT_EP_PATTERN,
    GPU_REFERENCE_DTYPE,
    GPU_REFERENCE_FSDP2_SHARD_DEGREE,
    MAX_SEQ_LEN,
    SEQUENCE_PARALLEL_MIN_TOKENS,
    TOKENIZER_MAX_LENGTH,
    build_parallel_policy,
    get_parallel_plan,
    sequence_parallel_is_applicable,
)


def test_cpu_preset_downgrades_the_gpu_reference():
    policy = build_parallel_policy(1)

    assert policy.name == "cpu-smoke"
    assert policy.dtype == CPU_SMOKE_DTYPE
    assert policy.fsdp2_shard_degree == 1
    assert policy.ep_size == DEFAULT_EP_SIZE
    assert policy.sp_size == 1
    assert not policy.activation_checkpointing
    assert not policy.use_compile


def test_gpu_reference_shards_sixteen_ways():
    policy = build_parallel_policy(GPU_REFERENCE_FSDP2_SHARD_DEGREE)

    assert policy.name == "gpu-reference"
    assert policy.dtype == GPU_REFERENCE_DTYPE
    assert policy.fsdp2_shard_degree == GPU_REFERENCE_FSDP2_SHARD_DEGREE
    assert policy.activation_checkpointing
    assert policy.use_compile
    assert policy.sp_size == 1


@pytest.mark.parametrize(
    ("world_size", "expected_shard_degree"),
    [(8, 8), (16, 16), (32, 16)],
)
def test_gpu_shard_degree_is_capped_at_sixteen(world_size, expected_shard_degree):
    policy = build_parallel_policy(world_size)

    assert policy.fsdp2_shard_degree == expected_shard_degree


def test_policy_rejects_an_ep_that_does_not_divide_the_world():
    with pytest.raises(ValueError, match="divisor"):
        build_parallel_policy(8, ep_size=3)
    with pytest.raises(ValueError, match="positive"):
        build_parallel_policy(0)


def test_short_sequence_workload_never_applies_sequence_parallelism():
    assert MAX_SEQ_LEN == 2048
    assert TOKENIZER_MAX_LENGTH < SEQUENCE_PARALLEL_MIN_TOKENS
    assert not sequence_parallel_is_applicable(MAX_SEQ_LEN)
    assert not sequence_parallel_is_applicable(TOKENIZER_MAX_LENGTH)
    assert sequence_parallel_is_applicable(SEQUENCE_PARALLEL_MIN_TOKENS)


def test_plan_rejects_sequence_and_expert_parallelism():
    with pytest.raises(ValueError, match="Ulysses/CP"):
        get_parallel_plan(sp_size=2)
    with pytest.raises(ValueError, match="EP=1"):
        get_parallel_plan(ep_size=2)


def test_model_default_plan_covers_the_checkpoint_module_tree():
    plan = TurboLingbotVLAV2ForConditionalGeneration.get_default_parallel_plan()

    assert plan.sp_size == 1
    assert plan.ep_size == 1

    module_fqns = (
        VISION_TOWER,
        f"{VISION_TOWER}.blocks.0",
        f"{BACKBONE_TEXT}.embed_tokens",
        f"{BACKBONE_TEXT}.layers.0",
        f"{EXPERT}.layers.0",
    )
    for pattern in plan.plan:
        assert any(match_fqn(pattern, fqn) for fqn in module_fqns), pattern

    backbone_pattern = f"{BACKBONE_TEXT}.layers.*"
    expert_pattern = f"{EXPERT}.layers.*"
    assert plan.plan[backbone_pattern].activation_checkpoint
    assert plan.plan[expert_pattern].activation_checkpoint


def test_fused_expert_ep_split_stays_reserved():
    plan = TurboLingbotVLAV2ForConditionalGeneration.get_default_parallel_plan()

    assert FUSED_EXPERT_EP_PATTERN not in plan.plan


def test_on_parallelized_accepts_ep_one_and_rejects_larger_ep():
    model = TurboLingbotVLAV2ForConditionalGeneration.__new__(
        TurboLingbotVLAV2ForConditionalGeneration
    )

    model.on_parallelized({"ep": {"ep_size": 1}})
    with pytest.raises(NotImplementedError, match="EP=1"):
        model.on_parallelized({"ep": {"ep_size": 2}})
