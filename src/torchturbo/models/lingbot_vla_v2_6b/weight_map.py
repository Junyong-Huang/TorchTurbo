"""Hugging Face <-> TorchTurbo weight mapping for LingBot-VLA-V2 6B.

The checkpoint module tree and the adapter module tree are the same, so a
mapped key usually keeps its name. The map still has to classify every key:

* the Qwen3-VL backbone and vision tower use their upstream Qwen3-VL names;
* the 36-layer action expert stores the 32 routed experts as fused 3D tensors
  (``mlp.experts.gate_proj``/``up_proj``/``down_proj``), not as per-expert
  ``mlp.experts.<i>.<proj>.weight`` tensors;
* the flow-matching action head keeps its checkpoint projection names
  (``model.state_proj``, ``model.action_*``);
* the optional distillation heads are not built by the first SFT version.

Only EP=1 is materialized today. The map reserves the virtual
``<fused_expert_key>__ep<rank>`` naming for a future EP>1 run: the expert
dimension (dim 0) is the shard dimension, and the rank suffix lets the engine
plan per-rank shards without changing the module tree. At EP=1 every fused
expert tensor stays in one piece.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch

BACKBONE_PREFIX = "model.qwenvl_with_expert.qwenvl"
BACKBONE_MODEL_PREFIX = f"{BACKBONE_PREFIX}.model"
ACTION_EXPERT_MODEL_PREFIX = "model.qwenvl_with_expert.qwen_expert.model"

# Direct children of the checkpoint root. Their parameters are ``weight`` and
# ``bias`` for the flow-matching head projections.
ACTION_HEAD_PREFIXES = (
    "model.state_proj",
    "model.action_in_proj",
    "model.action_out_proj",
    "model.action_time_mlp_in",
    "model.action_time_mlp_out",
)

# Auxiliary heads built only when ``model.align_params`` is non-empty (the
# real-robot checkpoint has them). The first SFT version keeps that list empty,
# so the engine has no module for these tensors. ``lm_head`` is also absent
# from the adapter: both language-model heads are deleted and the tied input
# embedding supplies the logits.
OPTIONAL_PREFIXES = (
    "model.depth_align_head",
    "model.future_depth_align_head",
    "model.current_video_align_head",
    "model.future_video_align_head",
    "model.current_shared_task_proj",
    "model.future_shared_task_proj",
    "model.qwenvl_with_expert.qwenvl.lm_head",
    "model.qwenvl_with_expert.qwen_expert.lm_head",
    "lm_head",
)

FUSED_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_SHARD_DIM = 0
EP_SUFFIX = "__ep"

RULE_BACKBONE = "backbone"
RULE_ACTION_EXPERT = "action_expert"
RULE_FUSED_EXPERT = "fused_expert"
RULE_ACTION_HEAD = "action_head"
RULE_OPTIONAL = "optional"
RULE_NAMES = (
    RULE_BACKBONE,
    RULE_ACTION_EXPERT,
    RULE_FUSED_EXPERT,
    RULE_ACTION_HEAD,
    RULE_OPTIONAL,
)


class WeightMapError(ValueError):
    """Base error for a checkpoint or engine tensor the map cannot convert."""


class UnknownWeightKeyError(WeightMapError):
    """Raised when a key does not belong to any mapped checkpoint section."""


class ExpertShardError(WeightMapError):
    """Raised when a fused expert tensor cannot follow the EP layout."""


def _matches_prefix(key: str, prefixes: Iterable[str]) -> bool:
    """Return whether ``key`` is one of ``prefixes`` or lives below one."""
    return any(key == prefix or key.startswith(f"{prefix}.") for prefix in prefixes)


def _is_fused_expert_key(key: str) -> bool:
    """Return whether ``key`` is a fused routed-expert projection tensor."""
    if not key.startswith(f"{ACTION_EXPERT_MODEL_PREFIX}."):
        return False
    if ".mlp.experts." not in key:
        return False
    return any(
        key.endswith(f".mlp.experts.{projection}")
        for projection in FUSED_EXPERT_PROJECTIONS
    )


def classify_key(key: str) -> str:
    """Classify a checkpoint key into one mapping rule.

    Args:
        key: Tensor name from an HF checkpoint or the engine state dict.

    Returns:
        One of :data:`RULE_NAMES`.

    Raises:
        UnknownWeightKeyError: If the key belongs to no mapped section. The
            converter fails loudly instead of copying a tensor it does not
            understand.
    """
    if not isinstance(key, str) or not key:
        raise UnknownWeightKeyError(f"weight key must be a non-empty string, got {key!r}")

    if _matches_prefix(key, OPTIONAL_PREFIXES):
        return RULE_OPTIONAL

    if key.startswith(f"{ACTION_EXPERT_MODEL_PREFIX}."):
        if ".mlp.experts." in key:
            if _is_fused_expert_key(key):
                return RULE_FUSED_EXPERT
            raise UnknownWeightKeyError(
                f"unsupported action-expert expert tensor {key!r}; expected one "
                f"of the fused projections {FUSED_EXPERT_PROJECTIONS}"
            )
        return RULE_ACTION_EXPERT

    if key.startswith(f"{BACKBONE_MODEL_PREFIX}."):
        return RULE_BACKBONE

    if _matches_prefix(key, ACTION_HEAD_PREFIXES):
        return RULE_ACTION_HEAD

    raise UnknownWeightKeyError(f"unmapped LingBot-VLA-V2 weight key {key!r}")


def split_virtual_expert_key(key: str) -> tuple[str, int] | None:
    """Split ``<fused_key>__ep<N>`` into the logical key and rank.

    Args:
        key: Engine key that may carry the reserved EP suffix.

    Returns:
        ``(logical_key, rank)`` for a virtual key, otherwise ``None``.
    """
    logical_key, separator, rank_text = key.rpartition(EP_SUFFIX)
    if not separator or not logical_key or not rank_text.isdigit():
        return None
    return logical_key, int(rank_text)


@dataclass(frozen=True)
class WeightMapPlan:
    """Summary of a conversion plan.

    Attributes:
        ep_size: Expert-parallel world size used by the map.
        ep_rank: Expert-parallel rank used by the map.
        counts: Tensor count per mapping rule.
        optional_keys: Keys dropped because the engine has no module for them.
        total_numel: Element count of the converted tensors.
    """

    ep_size: int
    ep_rank: int
    counts: Mapping[str, int]
    optional_keys: tuple[str, ...]
    total_numel: int

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "ep_size": self.ep_size,
            "ep_rank": self.ep_rank,
            "counts": {rule: self.counts.get(rule, 0) for rule in RULE_NAMES},
            "optional_keys": list(self.optional_keys),
            "total_numel": self.total_numel,
        }


@dataclass(frozen=True)
class RoundtripResult:
    """Result of an HF -> engine -> HF roundtrip.

    Attributes:
        tensor_count: Number of tensors compared.
        max_abs_diff: Largest absolute difference, ``0.0`` when exact.
        exact: Whether every tensor kept its dtype, shape and values.
        dropped_optional: Optional checkpoint keys not present after the
            roundtrip because the engine has no module for them.
        ep_size: Expert-parallel world size used by the roundtrip.
    """

    tensor_count: int
    max_abs_diff: float
    exact: bool
    dropped_optional: tuple[str, ...]
    ep_size: int

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "tensor_count": self.tensor_count,
            "max_abs_diff": self.max_abs_diff,
            "exact": self.exact,
            "dropped_optional": list(self.dropped_optional),
            "ep_size": self.ep_size,
        }


class LingbotWeightMap:
    """Route LingBot-VLA-V2 tensors between checkpoint and engine names.

    Args:
        ep_size: Expert-parallel world size. Only ``1`` is materialized by the
            adapter; larger values exercise the reserved shard mapping.
        ep_rank: Expert-parallel rank in ``[0, ep_size)``.

    Raises:
        ValueError: If the EP layout is invalid.
    """

    def __init__(self, ep_size: int = 1, ep_rank: int = 0) -> None:
        if ep_size < 1:
            raise ValueError(f"ep_size must be positive, got {ep_size}")
        if not 0 <= ep_rank < ep_size:
            raise ValueError(
                f"ep_rank must be in [0, {ep_size}), got {ep_rank}"
            )
        self.ep_size = ep_size
        self.ep_rank = ep_rank

    def classify(self, key: str) -> str:
        """Return the mapping rule for ``key``."""
        return classify_key(key)

    def plan(self, keys: Iterable[str]) -> WeightMapPlan:
        """Build a plan from key names alone.

        Args:
            keys: Checkpoint or engine key names.

        Returns:
            The plan without tensor element counts.

        Raises:
            UnknownWeightKeyError: If a key is unmapped.
        """
        counts: Counter[str] = Counter()
        optional_keys: list[str] = []
        for key in keys:
            rule = classify_key(key)
            counts[rule] += 1
            if rule == RULE_OPTIONAL:
                optional_keys.append(key)
        return WeightMapPlan(
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            counts=dict(counts),
            optional_keys=tuple(sorted(optional_keys)),
            total_numel=0,
        )

    def split_expert(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        """Slice a fused expert tensor for this EP rank.

        Args:
            key: Logical fused expert key.
            tensor: Fused tensor whose dim 0 is the expert dimension.

        Returns:
            The local shard, cloned so the caller owns it.

        Raises:
            ExpertShardError: If the tensor has no expert dimension or the
                expert count is not divisible by ``ep_size``.
        """
        if tensor.ndim < 1:
            raise ExpertShardError(
                f"fused expert {key!r} must have an expert dimension, got "
                f"shape {tuple(tensor.shape)}"
            )
        num_experts = tensor.shape[EXPERT_SHARD_DIM]
        if num_experts % self.ep_size != 0:
            raise ExpertShardError(
                f"fused expert {key!r} has {num_experts} experts, which is not "
                f"divisible by ep_size={self.ep_size}"
            )
        local_experts = num_experts // self.ep_size
        start = self.ep_rank * local_experts
        return tensor.narrow(EXPERT_SHARD_DIM, start, local_experts).clone()

    def hf_to_engine(
        self, state_dict: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], WeightMapPlan]:
        """Convert a checkpoint state dict to engine names.

        Args:
            state_dict: HF checkpoint tensors.

        Returns:
            The engine state dict and its conversion plan.

        Raises:
            WeightMapError: If a value is not a tensor or a key is unmapped.
            ExpertShardError: If EP>1 cannot split a fused expert tensor.
        """
        engine_state: dict[str, torch.Tensor] = {}
        counts: Counter[str] = Counter()
        optional_keys: list[str] = []
        total_numel = 0

        for key, tensor in state_dict.items():
            if not isinstance(tensor, torch.Tensor):
                raise WeightMapError(
                    f"checkpoint value for {key!r} must be a tensor, got "
                    f"{type(tensor).__name__}"
                )
            rule = classify_key(key)
            counts[rule] += 1
            total_numel += tensor.numel()

            if rule == RULE_OPTIONAL:
                optional_keys.append(key)
                continue

            if rule == RULE_FUSED_EXPERT and self.ep_size > 1:
                shard = self.split_expert(key, tensor)
                engine_state[f"{key}{EP_SUFFIX}{self.ep_rank}"] = shard
            else:
                engine_state[key] = tensor

        plan = WeightMapPlan(
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            counts=dict(counts),
            optional_keys=tuple(sorted(optional_keys)),
            total_numel=total_numel,
        )
        return engine_state, plan

    def engine_to_hf(
        self, state_dict: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], WeightMapPlan]:
        """Convert an engine state dict back to checkpoint names.

        At EP>1 the input must contain every ``<fused_key>__ep<rank>`` shard:
        the map concatenates the ranks on the expert dimension so the result is
        a complete checkpoint tensor.

        Args:
            state_dict: Engine tensors, with per-rank virtual keys at EP>1.

        Returns:
            The HF state dict and its conversion plan.

        Raises:
            WeightMapError: If a value is not a tensor, a key is unmapped, or
                an optional key appears on the engine side.
            ExpertShardError: If EP>1 shards are missing or malformed.
        """
        hf_state: dict[str, torch.Tensor] = {}
        counts: Counter[str] = Counter()
        total_numel = 0
        expert_shards: dict[str, dict[int, torch.Tensor]] = {}

        for key, tensor in state_dict.items():
            if not isinstance(tensor, torch.Tensor):
                raise WeightMapError(
                    f"engine value for {key!r} must be a tensor, got "
                    f"{type(tensor).__name__}"
                )
            virtual = split_virtual_expert_key(key)
            if virtual is not None:
                logical_key, rank = virtual
                if self.ep_size == 1:
                    raise ExpertShardError(
                        f"virtual expert key {key!r} is only valid for EP>1"
                    )
                if classify_key(logical_key) != RULE_FUSED_EXPERT:
                    raise ExpertShardError(
                        f"virtual key {key!r} does not name a fused expert tensor"
                    )
                if not 0 <= rank < self.ep_size:
                    raise ExpertShardError(
                        f"virtual key {key!r} rank {rank} is outside "
                        f"ep_size={self.ep_size}"
                    )
                expert_shards.setdefault(logical_key, {})[rank] = tensor
                continue

            rule = classify_key(key)
            if rule == RULE_OPTIONAL:
                raise WeightMapError(
                    f"optional checkpoint key {key!r} must not appear in an "
                    "engine state dict"
                )
            if rule == RULE_FUSED_EXPERT and self.ep_size > 1:
                raise ExpertShardError(
                    f"fused expert {key!r} needs all {self.ep_size} shards at "
                    "EP>1; pass the virtual <key>__ep<rank> tensors"
                )
            counts[rule] += 1
            total_numel += tensor.numel()
            hf_state[key] = tensor

        for logical_key in sorted(expert_shards):
            shards = expert_shards[logical_key]
            missing = sorted(set(range(self.ep_size)) - set(shards))
            if missing:
                raise ExpertShardError(
                    f"fused expert {logical_key!r} is missing shards for ranks "
                    f"{missing}"
                )
            ordered = [shards[rank] for rank in range(self.ep_size)]
            first_shape = tuple(ordered[0].shape)
            for rank, shard in enumerate(ordered):
                if tuple(shard.shape) != first_shape:
                    raise ExpertShardError(
                        f"fused expert {logical_key!r} shard {rank} has shape "
                        f"{tuple(shard.shape)}, expected {first_shape}"
                    )
            merged = torch.cat(ordered, dim=EXPERT_SHARD_DIM)
            counts[RULE_FUSED_EXPERT] += 1
            total_numel += merged.numel()
            hf_state[logical_key] = merged

        plan = WeightMapPlan(
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            counts=dict(counts),
            optional_keys=(),
            total_numel=total_numel,
        )
        return hf_state, plan


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    """Return the largest absolute difference between two tensors."""
    if tuple(left.shape) != tuple(right.shape) or left.dtype != right.dtype:
        return float("inf")
    if left.numel() == 0:
        return 0.0
    return float((left.float() - right.float()).abs().max().item())


def build_engine_state_dict(
    hf_state_dict: Mapping[str, torch.Tensor], ep_size: int = 1
) -> dict[str, torch.Tensor]:
    """Map an HF state dict to the engine layout for every EP rank.

    Args:
        hf_state_dict: Checkpoint tensors.
        ep_size: Expert-parallel world size.

    Returns:
        Engine tensors. Non-expert tensors are replicated, so the rank-0 copy
        is kept after verifying the other ranks agree. Fused experts are stored
        under the reserved ``<key>__ep<rank>`` names.

    Raises:
        WeightMapError: If a replicated tensor differs between ranks or a
            shard key is produced twice.
    """
    engine_state: dict[str, torch.Tensor] = {}
    for ep_rank in range(ep_size):
        mapper = LingbotWeightMap(ep_size=ep_size, ep_rank=ep_rank)
        rank_state, _ = mapper.hf_to_engine(hf_state_dict)
        for key, tensor in rank_state.items():
            is_shard = split_virtual_expert_key(key) is not None
            if is_shard:
                if key in engine_state:
                    raise WeightMapError(f"duplicate EP shard {key!r}")
                engine_state[key] = tensor
            elif ep_rank == 0:
                engine_state[key] = tensor
            elif not torch.equal(engine_state[key], tensor):
                # Non-expert tensors are replicated on every rank; a mismatch
                # means the per-rank inputs disagree.
                raise WeightMapError(
                    f"replicated engine key {key!r} differs between ranks"
                )
    return engine_state


def compare_hf_state_dict(
    expected: Mapping[str, torch.Tensor],
    restored: Mapping[str, torch.Tensor],
    ep_size: int = 1,
) -> RoundtripResult:
    """Compare a restored checkpoint with the source tensors.

    Args:
        expected: Source checkpoint tensors.
        restored: Tensors produced by engine -> HF conversion.
        ep_size: Expert-parallel world size used by the roundtrip.

    Returns:
        The comparison result. Optional source keys are reported as dropped
        instead of compared.

    Raises:
        WeightMapError: If the restored key set differs from the mapped source
            key set.
    """
    source = {
        key: tensor
        for key, tensor in expected.items()
        if classify_key(key) != RULE_OPTIONAL
    }
    dropped_optional = tuple(
        sorted(
            key for key in expected if classify_key(key) == RULE_OPTIONAL
        )
    )

    missing = sorted(set(source) - set(restored))
    unexpected = sorted(set(restored) - set(source))
    if missing or unexpected:
        raise WeightMapError(
            "roundtrip key mismatch: "
            f"missing={missing[:3]} unexpected={unexpected[:3]}"
        )

    max_diff = 0.0
    exact = True
    for key, tensor in source.items():
        diff = _max_abs_diff(restored[key], tensor)
        max_diff = max(max_diff, diff)
        if not torch.equal(restored[key], tensor):
            exact = False

    return RoundtripResult(
        tensor_count=len(source),
        max_abs_diff=max_diff,
        exact=exact,
        dropped_optional=dropped_optional,
        ep_size=ep_size,
    )


def roundtrip_hf_state_dict(
    hf_state_dict: Mapping[str, torch.Tensor], ep_size: int = 1
) -> RoundtripResult:
    """Convert HF -> engine -> HF and compare the result with the input.

    At EP>1 every rank is mapped independently and the resulting engine state
    dicts are merged, so the roundtrip covers expert sharding as well as the
    plain EP=1 path.

    Args:
        hf_state_dict: Checkpoint tensors.
        ep_size: Expert-parallel world size.

    Returns:
        The comparison result.

    Raises:
        WeightMapError: If the restored key set differs from the input.
    """
    engine_state = build_engine_state_dict(hf_state_dict, ep_size=ep_size)
    restored, _ = LingbotWeightMap(ep_size=ep_size).engine_to_hf(engine_state)
    return compare_hf_state_dict(hf_state_dict, restored, ep_size=ep_size)


__all__ = [
    "ACTION_EXPERT_MODEL_PREFIX",
    "ACTION_HEAD_PREFIXES",
    "BACKBONE_MODEL_PREFIX",
    "BACKBONE_PREFIX",
    "EP_SUFFIX",
    "EXPERT_SHARD_DIM",
    "ExpertShardError",
    "FUSED_EXPERT_PROJECTIONS",
    "LingbotWeightMap",
    "OPTIONAL_PREFIXES",
    "RULE_ACTION_EXPERT",
    "RULE_ACTION_HEAD",
    "RULE_BACKBONE",
    "RULE_FUSED_EXPERT",
    "RULE_NAMES",
    "RULE_OPTIONAL",
    "RoundtripResult",
    "UnknownWeightKeyError",
    "WeightMapError",
    "WeightMapPlan",
    "build_engine_state_dict",
    "classify_key",
    "compare_hf_state_dict",
    "roundtrip_hf_state_dict",
    "split_virtual_expert_key",
]
