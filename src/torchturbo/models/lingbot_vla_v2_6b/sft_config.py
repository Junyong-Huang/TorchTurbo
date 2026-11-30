"""CPU smoke configuration for LingBot-VLA-V2 6B SFT.

The smoke YAML derives a tiny VLA config from the checkpoint ``config.json``
plus ``backbone_config.json``, truncates the text stack and the vision tower,
and pins the CPU training policy (fp32, eager attention, eager token-MoE, no
compile, single process). Keeping the loader next to the model makes the
profile testable without importing the training entry point.

Only the smoke path lives here. The L3/L4 GPU profile (FSDP2 shard=16, bf16,
muon, compile) is a separate task and must not be expressed through this
config.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .configuration_lingbot_vla_v2_6b import (
    LingbotVLAV2Config,
    load_vla_config,
)

_CONFIG_DTYPE_NAMES = {"fp32": "float32", "bf16": "bfloat16"}
_ALLOWED_TOKEN_IDS = {
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
}


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return value


def _as_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    return float(value)


def _as_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean, got {value!r}")
    return value


def _as_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _check_keys(
    mapping: Mapping[str, Any], allowed: set[str], section: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{section} has unknown keys: {unknown}")


def _section(
    payload: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"config section {key!r} must be a mapping")
    return value


@dataclass(frozen=True)
class SFTModelConfig:
    """Backbone truncation, VLA widths and smoke special-token ids."""

    config_path: str
    num_layers: int
    num_vision_layers: int
    dtype: str
    attn_implementation: str
    moe_implementation: str
    expert_hidden_size: int
    chunk_size: int
    max_state_dim: int
    max_action_dim: int
    action_dim: int
    token_ids: dict[str, int]
    text_overrides: dict[str, Any]
    vision_overrides: dict[str, Any]


@dataclass(frozen=True)
class SFTDataConfig:
    """Synthetic smoke samples shaped like the VLA SFT contract."""

    source: str
    num_samples: int
    image_size: int
    camera: str
    state_dim: int
    action_dim: int
    chunk_size: int


@dataclass(frozen=True)
class SFTOptimizerConfig:
    """Optimizer construction parameters for the smoke step loop."""

    name: str
    betas: tuple[float, float]
    eps: float


@dataclass(frozen=True)
class SFTTrainingConfig:
    """Device policy, step budget and loss weights."""

    device: str
    dtype: str
    batch_size: int
    max_steps: int
    learning_rate: float
    weight_decay: float
    seed: int
    compile: bool
    gradient_checkpointing: bool
    optimizer: SFTOptimizerConfig
    language_loss_weight: float
    action_loss_weight: float
    ep_size: int
    sp_size: int
    dp_size: int


@dataclass(frozen=True)
class LingbotVLAV2SFTConfig:
    """Loaded smoke profile."""

    model: SFTModelConfig
    data: SFTDataConfig
    training: SFTTrainingConfig

    def validate(self) -> None:
        """Validate the CPU smoke policy and the shared VLA widths.

        Raises:
            ValueError: If a width, weight, optimizer or device policy is
                inconsistent with the CPU smoke contract.
        """
        model = self.model
        data = self.data
        training = self.training

        if model.num_layers < 1:
            raise ValueError("model.num_layers must be positive")
        if model.num_vision_layers < 1:
            raise ValueError("model.num_vision_layers must be positive")
        if model.dtype not in _CONFIG_DTYPE_NAMES:
            raise ValueError(
                f"model.dtype must be one of {sorted(_CONFIG_DTYPE_NAMES)}, "
                f"got {model.dtype!r}"
            )
        if training.dtype != model.dtype:
            raise ValueError(
                "training.dtype and model.dtype must match, got "
                f"{training.dtype!r} and {model.dtype!r}"
            )
        if not 1 <= data.state_dim <= model.max_state_dim:
            raise ValueError(
                f"data.state_dim must be in [1, {model.max_state_dim}], got "
                f"{data.state_dim}"
            )
        if data.action_dim != model.action_dim:
            raise ValueError(
                "data.action_dim and model.action_dim must match, got "
                f"{data.action_dim} and {model.action_dim}"
            )
        if data.chunk_size != model.chunk_size:
            raise ValueError(
                "data.chunk_size and model.chunk_size must match, got "
                f"{data.chunk_size} and {model.chunk_size}"
            )
        if data.num_samples < 1:
            raise ValueError("data.num_samples must be positive")

        if training.batch_size < 1:
            raise ValueError("training.batch_size must be positive")
        if training.max_steps < 1:
            raise ValueError("training.max_steps must be positive")
        if training.learning_rate <= 0:
            raise ValueError("training.learning_rate must be positive")
        if training.language_loss_weight < 0:
            raise ValueError("language_loss_weight must be non-negative")
        if training.action_loss_weight < 0:
            raise ValueError("action_loss_weight must be non-negative")
        if (
            training.language_loss_weight == 0
            and training.action_loss_weight == 0
        ):
            raise ValueError("at least one loss weight must be positive")
        if min(training.ep_size, training.sp_size, training.dp_size) < 1:
            raise ValueError("ep_size, sp_size and dp_size must be positive")

        if training.device.startswith("cpu"):
            if training.dtype != "fp32":
                raise ValueError(
                    "the CPU smoke path requires fp32, got "
                    f"{training.dtype!r}"
                )
            if training.compile:
                raise ValueError("the CPU smoke path requires compile=false")
            if training.gradient_checkpointing:
                raise ValueError(
                    "the CPU smoke path requires gradient_checkpointing=false"
                )
            if training.ep_size != 1 or training.sp_size != 1:
                raise ValueError(
                    "the CPU smoke path is single-process: ep_size and "
                    "sp_size must be 1"
                )
            if model.attn_implementation != "eager":
                raise ValueError(
                    "the CPU smoke path requires eager attention, got "
                    f"{model.attn_implementation!r}"
                )
            if model.moe_implementation != "eager":
                raise ValueError(
                    "the CPU smoke path requires the eager token-MoE "
                    f"fallback, got {model.moe_implementation!r}"
                )

        if training.optimizer.name != "adamw":
            raise ValueError(
                "the smoke profile constructs AdamW, got "
                f"{training.optimizer.name!r}"
            )
        if len(training.optimizer.betas) != 2 or not all(
            0.0 < beta < 1.0 for beta in training.optimizer.betas
        ):
            raise ValueError(
                "optimizer.betas must hold two values in (0, 1)"
            )
        if training.optimizer.eps <= 0:
            raise ValueError("optimizer.eps must be positive")

    def build_model_config(self, root: str | Path) -> LingbotVLAV2Config:
        """Build the truncated VLA config rooted at the repository.

        Args:
            root: Repository root that resolves ``model.config_path``.

        Returns:
            The VLA config with the smoke overrides applied.

        Raises:
            FileNotFoundError: If the checkpoint config is missing.
            ValueError: If an override key is unknown or the built config does
                not match the requested truncation and special tokens.
        """
        config_file = Path(root) / self.model.config_path
        if not config_file.is_file():
            raise FileNotFoundError(
                f"checkpoint config not found: {config_file}; the smoke "
                "profile only needs config.json and backbone_config.json"
            )
        config = load_vla_config(
            config_file,
            num_layers=self.model.num_layers,
            num_vision_layers=self.model.num_vision_layers,
            dtype=_CONFIG_DTYPE_NAMES[self.model.dtype],
            attn_implementation=self.model.attn_implementation,
        )
        config_dict = config.to_dict()
        self._apply_overrides(
            config_dict["text_config"],
            self.model.text_overrides,
            "model.text_overrides",
        )
        self._apply_overrides(
            config_dict["vision_config"],
            self.model.vision_overrides,
            "model.vision_overrides",
        )
        config_dict["dtype"] = _CONFIG_DTYPE_NAMES[self.model.dtype]
        config_dict["expert_hidden_size"] = self.model.expert_hidden_size
        config_dict["chunk_size"] = self.model.chunk_size
        config_dict["max_state_dim"] = self.model.max_state_dim
        config_dict["max_action_dim"] = self.model.max_action_dim
        config_dict["action_dim"] = self.model.action_dim
        config_dict["moe_implementation"] = self.model.moe_implementation
        config_dict.update(self.model.token_ids)

        built = LingbotVLAV2Config.from_dict(config_dict)
        built._attn_implementation = self.model.attn_implementation
        built.text_config._attn_implementation = self.model.attn_implementation
        built.vision_config._attn_implementation = (
            self.model.attn_implementation
        )
        if built.text_config.num_hidden_layers != self.model.num_layers:
            raise ValueError(
                "built text stack has "
                f"{built.text_config.num_hidden_layers} layers, expected "
                f"{self.model.num_layers}"
            )
        if built.vision_config.depth != self.model.num_vision_layers:
            raise ValueError(
                "built vision tower has "
                f"{built.vision_config.depth} layers, expected "
                f"{self.model.num_vision_layers}"
            )
        if max(self.model.token_ids.values()) >= built.text_config.vocab_size:
            raise ValueError(
                "model.token_ids must fit inside the reduced vocabulary "
                f"{built.text_config.vocab_size}"
            )
        return built

    @staticmethod
    def _apply_overrides(
        target: dict[str, Any],
        overrides: Mapping[str, Any],
        section: str,
    ) -> None:
        unknown = sorted(set(overrides) - set(target))
        if unknown:
            raise ValueError(f"{section} has unknown keys: {unknown}")
        target.update(overrides)


def load_sft_config(path: str | Path) -> LingbotVLAV2SFTConfig:
    """Load and validate a smoke YAML profile.

    Args:
        path: Path to the SFT smoke profile.

    Returns:
        The validated profile.

    Raises:
        ValueError: If a section, key or value violates the smoke contract.
    """
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("the SFT config must be a mapping")
    _check_keys(payload, {"model", "data", "training"}, "config")

    model_payload = _section(payload, "model")
    _check_keys(
        model_payload,
        {
            "config_path",
            "num_layers",
            "num_vision_layers",
            "dtype",
            "attn_implementation",
            "moe_implementation",
            "expert_hidden_size",
            "chunk_size",
            "max_state_dim",
            "max_action_dim",
            "action_dim",
            "token_ids",
            "text_overrides",
            "vision_overrides",
        },
        "model",
    )
    token_ids_payload = model_payload.get("token_ids")
    if not isinstance(token_ids_payload, Mapping):
        raise ValueError("model.token_ids must be a mapping")
    _check_keys(token_ids_payload, _ALLOWED_TOKEN_IDS, "model.token_ids")
    token_ids = {
        key: _as_int(value, f"model.token_ids.{key}")
        for key, value in token_ids_payload.items()
    }
    text_overrides = model_payload.get("text_overrides")
    vision_overrides = model_payload.get("vision_overrides")
    if not isinstance(text_overrides, Mapping):
        raise ValueError("model.text_overrides must be a mapping")
    if not isinstance(vision_overrides, Mapping):
        raise ValueError("model.vision_overrides must be a mapping")

    model = SFTModelConfig(
        config_path=_as_str(model_payload.get("config_path"), "model.config_path"),
        num_layers=_as_int(model_payload.get("num_layers"), "model.num_layers"),
        num_vision_layers=_as_int(
            model_payload.get("num_vision_layers"), "model.num_vision_layers"
        ),
        dtype=_as_str(model_payload.get("dtype"), "model.dtype"),
        attn_implementation=_as_str(
            model_payload.get("attn_implementation"),
            "model.attn_implementation",
        ),
        moe_implementation=_as_str(
            model_payload.get("moe_implementation"),
            "model.moe_implementation",
        ),
        expert_hidden_size=_as_int(
            model_payload.get("expert_hidden_size"), "model.expert_hidden_size"
        ),
        chunk_size=_as_int(model_payload.get("chunk_size"), "model.chunk_size"),
        max_state_dim=_as_int(
            model_payload.get("max_state_dim"), "model.max_state_dim"
        ),
        max_action_dim=_as_int(
            model_payload.get("max_action_dim"), "model.max_action_dim"
        ),
        action_dim=_as_int(model_payload.get("action_dim"), "model.action_dim"),
        token_ids=token_ids,
        text_overrides=dict(text_overrides),
        vision_overrides=dict(vision_overrides),
    )

    data_payload = _section(payload, "data")
    _check_keys(
        data_payload,
        {
            "source",
            "num_samples",
            "image_size",
            "camera",
            "state_dim",
            "action_dim",
            "chunk_size",
        },
        "data",
    )
    data = SFTDataConfig(
        source=_as_str(data_payload.get("source"), "data.source"),
        num_samples=_as_int(data_payload.get("num_samples"), "data.num_samples"),
        image_size=_as_int(data_payload.get("image_size"), "data.image_size"),
        camera=_as_str(data_payload.get("camera"), "data.camera"),
        state_dim=_as_int(data_payload.get("state_dim"), "data.state_dim"),
        action_dim=_as_int(data_payload.get("action_dim"), "data.action_dim"),
        chunk_size=_as_int(data_payload.get("chunk_size"), "data.chunk_size"),
    )

    training_payload = _section(payload, "training")
    _check_keys(
        training_payload,
        {
            "device",
            "dtype",
            "batch_size",
            "max_steps",
            "learning_rate",
            "weight_decay",
            "seed",
            "compile",
            "gradient_checkpointing",
            "optimizer",
            "loss",
            "parallel",
        },
        "training",
    )
    optimizer_payload = _section(training_payload, "optimizer")
    _check_keys(
        optimizer_payload, {"name", "betas", "eps"}, "training.optimizer"
    )
    betas_payload = optimizer_payload.get("betas")
    if not isinstance(betas_payload, (list, tuple)) or len(betas_payload) != 2:
        raise ValueError("training.optimizer.betas must hold two values")
    optimizer = SFTOptimizerConfig(
        name=_as_str(optimizer_payload.get("name"), "optimizer.name"),
        betas=(
            _as_float(betas_payload[0], "optimizer.betas[0]"),
            _as_float(betas_payload[1], "optimizer.betas[1]"),
        ),
        eps=_as_float(optimizer_payload.get("eps"), "optimizer.eps"),
    )
    loss_payload = _section(training_payload, "loss")
    _check_keys(
        loss_payload,
        {"language_loss_weight", "action_loss_weight"},
        "training.loss",
    )
    parallel_payload = _section(training_payload, "parallel")
    _check_keys(
        parallel_payload, {"ep_size", "sp_size", "dp_size"}, "training.parallel"
    )
    training = SFTTrainingConfig(
        device=_as_str(training_payload.get("device"), "training.device"),
        dtype=_as_str(training_payload.get("dtype"), "training.dtype"),
        batch_size=_as_int(
            training_payload.get("batch_size"), "training.batch_size"
        ),
        max_steps=_as_int(
            training_payload.get("max_steps"), "training.max_steps"
        ),
        learning_rate=_as_float(
            training_payload.get("learning_rate"), "training.learning_rate"
        ),
        weight_decay=_as_float(
            training_payload.get("weight_decay"), "training.weight_decay"
        ),
        seed=_as_int(training_payload.get("seed"), "training.seed"),
        compile=_as_bool(training_payload.get("compile"), "training.compile"),
        gradient_checkpointing=_as_bool(
            training_payload.get("gradient_checkpointing"),
            "training.gradient_checkpointing",
        ),
        optimizer=optimizer,
        language_loss_weight=_as_float(
            loss_payload.get("language_loss_weight"),
            "training.loss.language_loss_weight",
        ),
        action_loss_weight=_as_float(
            loss_payload.get("action_loss_weight"),
            "training.loss.action_loss_weight",
        ),
        ep_size=_as_int(
            parallel_payload.get("ep_size"), "training.parallel.ep_size"
        ),
        sp_size=_as_int(
            parallel_payload.get("sp_size"), "training.parallel.sp_size"
        ),
        dp_size=_as_int(
            parallel_payload.get("dp_size"), "training.parallel.dp_size"
        ),
    )
    profile = LingbotVLAV2SFTConfig(model=model, data=data, training=training)
    profile.validate()
    return profile


__all__ = [
    "LingbotVLAV2SFTConfig",
    "SFTDataConfig",
    "SFTModelConfig",
    "SFTOptimizerConfig",
    "SFTTrainingConfig",
    "load_sft_config",
]
