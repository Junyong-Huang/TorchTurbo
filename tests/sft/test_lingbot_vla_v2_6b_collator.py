"""SFT data-pipeline tests for LingBot-VLA-V2 6B.

The tests use a deterministic character tokenizer and a torch-only image
patchifier, so the 28 GB checkpoint, PIL and the HuggingFace processor are not
needed. They pin the SFT sample contract:

* one ``camera_wrist_right`` image expands to its Qwen3-VL patch grid,
* prompt tokens are masked in ``labels`` and answer tokens are supervised,
* joint state and action chunks are padded to the checkpoint widths,
* the batch carries the exact keys the adapter forwards.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from torchturbo.models.lingbot_vla_v2_6b import lf_template, swift_template
from torchturbo.models.lingbot_vla_v2_6b.action_head import (
    ActionHeadProjections,
    FlowMatchingActionHead,
)
from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (
    LingbotVLAV2Config,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_config import (
    LingbotVLAV2SFTConfig,
    load_sft_config,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_data import (
    IGNORE_INDEX,
    IMAGE_TOKEN,
    SFT_OUTPUT_KEYS,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
    LingbotVLAV2SFTCollator,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_loss import (
    LingbotVLAV2SFTLoss,
    language_cross_entropy,
)

TEXT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "rope_theta": 5000000.0,
    "rope_scaling": {
        "rope_type": "default",
        "mrope_section": [4, 3, 3],
        "mrope_interleaved": True,
    },
    "dtype": "float32",
}
VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "out_hidden_size": 32,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [0],
    "dtype": "float32",
}

_SPECIAL_IDS = {
    VISION_START_TOKEN: 5,
    VISION_END_TOKEN: 6,
    IMAGE_TOKEN: 7,
    "<|im_start|>": 8,
    "<|im_end|>": 9,
}

ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = ROOT / "configs" / "sft" / "lingbot_vla_v2_6b_smoke.yaml"


class FakeTokenizer:
    """Deterministic tokenizer with a Qwen3-VL style media vocabulary."""

    pad_token_id = 0
    eos_token_id = 1

    def convert_tokens_to_ids(self, token: str) -> int:
        return _SPECIAL_IDS[token]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        parts = [
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        ]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> dict[str, list[int]]:
        assert add_special_tokens is False
        specials = sorted(_SPECIAL_IDS.items(), key=lambda item: -len(item[0]))
        input_ids = []
        index = 0
        while index < len(text):
            for token, token_id in specials:
                if text.startswith(token, index):
                    input_ids.append(token_id)
                    index += len(token)
                    break
            else:
                # Regular characters map into the embedding rows above the
                # special ids; the mapping only has to be deterministic.
                input_ids.append(20 + ord(text[index]) % 60)
                index += 1
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


class TorchImageProcessor:
    """Patchify square camera images without PIL or the HF processor."""

    def __init__(self, patch_size: int = 16, temporal_patch_size: int = 2) -> None:
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size

    def __call__(
        self, images: list[torch.Tensor], *, return_tensors: str = "pt"
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        patch_size = self.patch_size
        temporal = self.temporal_patch_size
        patches = []
        grids = []
        for image in images:
            channels, height, width = image.shape
            grid_h = height // patch_size
            grid_w = width // patch_size
            assert grid_h * patch_size == height
            assert grid_w * patch_size == width
            blocks = image.reshape(
                channels, grid_h, patch_size, grid_w, patch_size
            )
            blocks = blocks.permute(1, 3, 0, 2, 4)
            blocks = blocks.unsqueeze(3).expand(
                grid_h, grid_w, channels, temporal, patch_size, patch_size
            )
            patches.append(
                blocks.reshape(
                    grid_h * grid_w,
                    channels * temporal * patch_size * patch_size,
                )
            )
            grids.append([1, grid_h, grid_w])
        return {
            "pixel_values": torch.cat(patches, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


def _vla_config(**overrides) -> LingbotVLAV2Config:
    values = {
        "text_config": dict(TEXT_CONFIG),
        "vision_config": dict(VISION_CONFIG),
        "dtype": "float32",
        "expert_hidden_size": 16,
        "chunk_size": 6,
        "max_state_dim": 55,
        "max_action_dim": 55,
        "action_dim": 8,
    }
    values.update(overrides)
    return LingbotVLAV2Config(**values)


def _sample(
    instruction: str = "pick up the cube",
    answer: str | None = "grasp the red cube",
    *,
    with_image: bool = True,
) -> dict:
    content = f"<image>{instruction}" if with_image else instruction
    messages = [{"role": "user", "content": content}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    sample = {
        "messages": messages,
        "state": torch.arange(51, dtype=torch.float32),
        "actions": torch.randn(6, 8),
    }
    if with_image:
        sample["images"] = [torch.rand(3, 256, 256)]
    return sample


@pytest.fixture(scope="module")
def config() -> LingbotVLAV2Config:
    return _vla_config()


@pytest.fixture(scope="module")
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


@pytest.fixture(scope="module")
def collator(config, tokenizer) -> LingbotVLAV2SFTCollator:
    return LingbotVLAV2SFTCollator(
        config,
        tokenizer,
        image_processor=TorchImageProcessor(),
        max_length=512,
    )


@pytest.fixture(scope="module")
def action_head(config) -> FlowMatchingActionHead:
    torch.manual_seed(0)
    return FlowMatchingActionHead(
        config, ActionHeadProjections.build(config)
    )


def _answer_ids(tokenizer: FakeTokenizer, sample: dict) -> list[int]:
    messages = sample["messages"]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    answer_text = full_text[len(prompt_text) :]
    return tokenizer(answer_text, add_special_tokens=False)["input_ids"]


def test_batch_carries_model_and_loss_keys(collator):
    batch = collator(
        [
            _sample(),
            _sample(instruction="open the drawer", answer="pull the handle"),
        ]
    )

    assert set(SFT_OUTPUT_KEYS) <= set(batch)
    assert set(batch) == set(SFT_OUTPUT_KEYS) | {
        "pixel_values",
        "image_grid_thw",
    }
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["labels"].shape == batch["input_ids"].shape
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long
    assert batch["state"].shape == (2, 55)
    assert batch["actions"].shape == (2, 6, 55)
    assert batch["actions_mask"].shape == (2, 6, 55)
    assert batch["actions_mask"].dtype == torch.bool
    assert batch["pixel_values"].shape == (2 * 256, 3 * 2 * 16 * 16)
    assert batch["image_grid_thw"].tolist() == [[1, 16, 16], [1, 16, 16]]
    assert batch["pixel_values"].dtype == torch.float32


def test_labels_mask_prompt_and_supervise_the_answer(collator, tokenizer):
    sample = _sample()
    batch = collator([sample])
    labels = batch["labels"][0]
    answer_ids = _answer_ids(tokenizer, sample)
    supervised = (labels != IGNORE_INDEX).nonzero().flatten()

    assert supervised.numel() == len(answer_ids)
    assert labels[supervised].tolist() == answer_ids
    first = int(supervised[0])
    assert (labels[:first] == IGNORE_INDEX).all()
    # The supervised suffix is the assistant answer, not padding.
    assert first + len(answer_ids) == labels.numel()


def test_camera_placeholder_expands_to_the_patch_grid(collator):
    batch = collator([_sample()])
    input_ids = batch["input_ids"][0]
    image_token_id = _SPECIAL_IDS[IMAGE_TOKEN]
    grid = batch["image_grid_thw"][0]
    num_image_tokens = math.prod(grid.tolist()) // (2**2)

    assert num_image_tokens == 64
    assert int((input_ids == image_token_id).sum()) == num_image_tokens
    assert int((input_ids == _SPECIAL_IDS[VISION_START_TOKEN]).sum()) == 1
    assert int((input_ids == _SPECIAL_IDS[VISION_END_TOKEN]).sum()) == 1


def test_action_chunk_padding_and_mask(collator):
    full = _sample()
    padded = _sample(instruction="open the drawer", answer="pull the handle")
    padded["actions"] = torch.randn(4, 6)
    padded["action_is_pad"] = torch.tensor([False, False, True, True])
    batch = collator([full, padded])

    state = batch["state"]
    actions = batch["actions"]
    mask = batch["actions_mask"]

    assert torch.equal(state[0, 51:], torch.zeros(4))
    assert torch.equal(actions[0, :, 8:], torch.zeros(6, 47))
    assert mask[0, :, :8].all()
    assert not mask[0, :, 8:].any()

    assert mask[1, :2, :6].all()
    assert not mask[1, 2:4, :6].any()
    assert not mask[1, 4:].any()
    assert torch.equal(actions[1, 4:], torch.zeros(2, 55))


def test_left_padding_keeps_the_token_row_contiguous(
    config, tokenizer, collator
):
    short = _sample(instruction="go", answer="ok")
    long = _sample(instruction="walk to the table and pick the cube")
    left = LingbotVLAV2SFTCollator(
        config,
        tokenizer,
        image_processor=TorchImageProcessor(),
        padding_side="left",
        max_length=512,
    )
    right_batch = collator([short, long])
    left_batch = left([short, long])
    length = left_batch["input_ids"].shape[1]
    short_length = int(right_batch["attention_mask"][0].sum())

    assert left_batch["input_ids"].shape == right_batch["input_ids"].shape
    assert (left_batch["input_ids"][0, : length - short_length] == 0).all()
    assert (left_batch["attention_mask"][0, : length - short_length] == 0).all()
    assert (left_batch["labels"][0, : length - short_length] == IGNORE_INDEX).all()
    assert left_batch["input_ids"][0, length - short_length :].tolist() == (
        right_batch["input_ids"][0, :short_length].tolist()
    )
    assert left_batch["labels"][0, length - short_length :].tolist() == (
        right_batch["labels"][0, :short_length].tolist()
    )


def test_action_only_sample_has_no_language_supervision(collator):
    sample = _sample(answer=None)
    batch = collator([sample])

    assert not (batch["labels"] != IGNORE_INDEX).any()
    assert batch["actions_mask"].any()


def test_raw_images_require_an_image_processor(config, tokenizer):
    collator = LingbotVLAV2SFTCollator(config, tokenizer)
    with pytest.raises(ValueError, match="image_processor"):
        collator([_sample()])


def test_empty_batch_is_rejected(collator):
    with pytest.raises(ValueError, match="at least one sample"):
        collator([])


def test_missing_action_fields_are_rejected(collator):
    sample = _sample()
    del sample["actions"]
    with pytest.raises(ValueError, match="actions"):
        collator([sample])


def test_mixed_media_batch_is_rejected(collator):
    with pytest.raises(ValueError, match="mix"):
        collator([_sample(), _sample(with_image=False)])


def test_token_budget_overflow_is_rejected(config, tokenizer):
    collator = LingbotVLAV2SFTCollator(
        config,
        tokenizer,
        image_processor=TorchImageProcessor(),
        max_length=32,
    )
    with pytest.raises(ValueError, match="max_length"):
        collator([_sample()])


def _install_fake_llamafactory(monkeypatch):
    calls: dict = {}
    templates: dict = {}

    def register_template(**kwargs):
        calls.update(kwargs)
        templates[kwargs["name"]] = kwargs

    def string_formatter(*, slots):
        return {"slots": tuple(slots)}

    def get_mm_plugin(**kwargs):
        return {"plugin": kwargs}

    package = types.ModuleType("llamafactory")
    package.__path__ = []
    data = types.ModuleType("llamafactory.data")
    data.__path__ = []
    template_module = types.ModuleType("llamafactory.data.template")
    template_module.TEMPLATES = templates
    template_module.register_template = register_template
    formatter_module = types.ModuleType("llamafactory.data.formatter")
    formatter_module.StringFormatter = string_formatter
    plugin_module = types.ModuleType("llamafactory.data.mm_plugin")
    plugin_module.get_mm_plugin = get_mm_plugin

    for name, module in {
        "llamafactory": package,
        "llamafactory.data": data,
        "llamafactory.data.template": template_module,
        "llamafactory.data.formatter": formatter_module,
        "llamafactory.data.mm_plugin": plugin_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls, templates


def test_llamafactory_template_registration(monkeypatch):
    calls, templates = _install_fake_llamafactory(monkeypatch)

    lf_template.register()

    assert "lingbot_vla_v2_6b" in templates
    assert calls["name"] == "lingbot_vla_v2_6b"
    assert calls["mm_plugin"]["plugin"]["name"] == "qwen3_vl"
    assert calls["mm_plugin"]["plugin"]["image_token"] == IMAGE_TOKEN
    assert calls["stop_words"] == ["<|im_end|>"]

    # Registration is idempotent: the second call leaves the entry alone.
    before = dict(calls)
    lf_template.register()
    assert calls == before


def _install_fake_swift(monkeypatch, *, with_model: bool = True):
    meta = types.SimpleNamespace(template=None)
    model_mapping = (
        {"turbo_lingbot_vla_v2_6b": meta} if with_model else {}
    )
    template_mapping = {"qwen3_vl": object()}

    swift = types.ModuleType("swift")
    swift.__path__ = []
    model = types.ModuleType("swift.model")
    model.__path__ = []
    model_meta = types.ModuleType("swift.model.model_meta")
    model_meta.MODEL_MAPPING = model_mapping
    template = types.ModuleType("swift.template")
    template.__path__ = []
    template_register = types.ModuleType("swift.template.register")
    template_register.TEMPLATE_MAPPING = template_mapping

    for name, module in {
        "swift": swift,
        "swift.model": model,
        "swift.model.model_meta": model_meta,
        "swift.template": template,
        "swift.template.register": template_register,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return meta


def test_swift_template_wiring(monkeypatch):
    meta = _install_fake_swift(monkeypatch)

    swift_template.register()

    assert meta.template == "qwen3_vl"


def test_swift_template_wiring_is_optional(monkeypatch):
    _install_fake_swift(monkeypatch, with_model=False)

    swift_template.register()


def test_language_cross_entropy_counts_only_supervised_targets():
    logits = torch.randn(2, 6, 32, requires_grad=True)
    labels = torch.full((2, 6), IGNORE_INDEX)
    labels[0, 2:] = torch.tensor([3, 4, 5, 6])
    labels[1, 5] = 7

    loss, count = language_cross_entropy(logits, labels)

    shift_logits = logits[:, :-1].reshape(-1, 32)
    shift_labels = labels[:, 1:].reshape(-1)
    manual = F.cross_entropy(
        shift_logits, shift_labels, ignore_index=IGNORE_INDEX
    )
    assert int(count) == 5
    assert torch.allclose(loss, manual)


def test_language_cross_entropy_all_masked_is_zero_and_differentiable():
    logits = torch.randn(1, 5, 16, requires_grad=True)
    labels = torch.full((1, 5), IGNORE_INDEX)

    loss, count = language_cross_entropy(logits, labels)

    assert int(count) == 0
    assert loss.item() == 0.0
    assert loss.requires_grad


def test_language_cross_entropy_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="logits must be"):
        language_cross_entropy(torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(ValueError, match="labels must be shaped"):
        language_cross_entropy(torch.randn(1, 4, 8), torch.randn(1, 5))


def test_combined_loss_adds_weighted_language_and_action_terms(
    collator, action_head
):
    sample = _sample()
    batch = collator([sample])
    seq_len = batch["input_ids"].shape[1]
    logits = torch.randn(1, seq_len, 128, requires_grad=True)
    noise = torch.randn_like(batch["actions"])
    time = torch.tensor([0.4])

    head_output = action_head(
        batch["state"],
        batch["actions"],
        noise=noise,
        time=time,
        actions_mask=batch["actions_mask"],
    )
    language_loss, language_count = language_cross_entropy(
        logits, batch["labels"]
    )
    combiner = LingbotVLAV2SFTLoss(
        action_head, language_loss_weight=2.0, action_loss_weight=0.5
    )
    output = combiner(
        logits,
        batch["labels"],
        batch["state"],
        batch["actions"],
        batch["actions_mask"],
        noise=noise,
        time=time,
    )

    assert torch.allclose(output["language_loss"], language_loss)
    assert torch.allclose(output["action_loss"], head_output["loss"])
    assert torch.allclose(
        output["loss"], 2.0 * language_loss + 0.5 * head_output["loss"]
    )
    assert int(output["metrics"]["language_token_count"]) == int(
        language_count
    )
    assert int(output["metrics"]["action_element_count"]) == int(
        batch["actions_mask"].sum()
    )
    assert torch.isfinite(output["loss"])


def test_combined_loss_backpropagates_into_both_paths(collator, action_head):
    batch = collator([_sample()])
    seq_len = batch["input_ids"].shape[1]
    logits = torch.randn(1, seq_len, 128, requires_grad=True)
    projection_weights = {
        "state_proj": action_head.projections.state_proj.weight,
        "action_in_proj": action_head.projections.action_in_proj.weight,
        "action_out_proj": action_head.projections.action_out_proj.weight,
    }
    for weight in projection_weights.values():
        weight.grad = None

    combiner = LingbotVLAV2SFTLoss(action_head)
    output = combiner(
        logits,
        batch["labels"],
        batch["state"],
        batch["actions"],
        batch["actions_mask"],
    )
    output["loss"].backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    for name, weight in projection_weights.items():
        assert weight.grad is not None, name
        assert torch.isfinite(weight.grad).all(), name


def test_action_only_batch_total_loss_is_the_action_term(
    collator, action_head
):
    batch = collator([_sample(answer=None)])
    seq_len = batch["input_ids"].shape[1]
    logits = torch.randn(1, seq_len, 128, requires_grad=True)
    noise = torch.randn_like(batch["actions"])
    time = torch.tensor([0.6])
    head_output = action_head(
        batch["state"],
        batch["actions"],
        noise=noise,
        time=time,
        actions_mask=batch["actions_mask"],
    )

    combiner = LingbotVLAV2SFTLoss(
        action_head, language_loss_weight=1.0, action_loss_weight=3.0
    )
    output = combiner(
        logits,
        batch["labels"],
        batch["state"],
        batch["actions"],
        batch["actions_mask"],
        noise=noise,
        time=time,
    )

    assert output["language_loss"].item() == 0.0
    assert int(output["metrics"]["language_token_count"]) == 0
    assert torch.allclose(output["loss"], 3.0 * head_output["loss"])


def test_sft_loss_rejects_invalid_weights(action_head):
    with pytest.raises(ValueError, match="non-negative"):
        LingbotVLAV2SFTLoss(action_head, language_loss_weight=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        LingbotVLAV2SFTLoss(action_head, action_loss_weight=-0.5)
    with pytest.raises(ValueError, match="at least one"):
        LingbotVLAV2SFTLoss(
            action_head, language_loss_weight=0.0, action_loss_weight=0.0
        )


@pytest.fixture(scope="module")
def smoke_config() -> LingbotVLAV2SFTConfig:
    return load_sft_config(SMOKE_CONFIG)


def test_smoke_config_pins_the_cpu_policy(smoke_config):
    model = smoke_config.model
    data = smoke_config.data
    training = smoke_config.training

    assert model.num_layers == 2
    assert model.num_vision_layers == 1
    assert model.dtype == "fp32"
    assert model.attn_implementation == "eager"
    assert model.moe_implementation == "eager"
    assert model.chunk_size == 6
    assert model.max_state_dim == 55
    assert model.max_action_dim == 55
    assert model.action_dim == 8
    assert data.camera == "wrist_right"
    assert data.image_size == 256
    assert data.state_dim == 51
    assert data.chunk_size == model.chunk_size
    assert data.action_dim == model.action_dim
    assert training.device == "cpu"
    assert training.dtype == "fp32"
    assert training.compile is False
    assert training.gradient_checkpointing is False
    assert training.batch_size == 1
    assert training.max_steps == 20
    assert training.ep_size == 1
    assert training.sp_size == 1
    assert training.dp_size == 1
    assert training.optimizer.name == "adamw"
    assert training.language_loss_weight == 1.0
    assert training.action_loss_weight == 1.0


def test_smoke_config_builds_the_truncated_vla_model(smoke_config):
    config = smoke_config.build_model_config(ROOT)

    assert isinstance(config, LingbotVLAV2Config)
    assert config.text_config.num_hidden_layers == 2
    assert config.vision_config.depth == 1
    assert config.text_config.hidden_size == 32
    assert config.text_config.intermediate_size == 64
    assert config.text_config.vocab_size == 128
    assert config.text_config.max_position_embeddings == 512
    assert config.vision_config.hidden_size == 32
    assert config.vision_config.out_hidden_size == 32
    assert config.vision_config.spatial_merge_size == 2
    assert config.expert_hidden_size == 16
    assert config.chunk_size == 6
    assert config.max_state_dim == 55
    assert config.max_action_dim == 55
    assert config.action_dim == 8
    assert config.moe_implementation == "eager"
    assert config.text_config._attn_implementation == "eager"
    assert config.vision_config._attn_implementation == "eager"
    assert config.image_token_id == 7
    assert config.vision_start_token_id == 5
    assert config.vision_end_token_id == 6
    assert config.text_config.eos_token_id == 1
    assert "wrist_right" in config.cameras


def _replace_profile(smoke_config, *, model=None, data=None, training=None):
    return LingbotVLAV2SFTConfig(
        model=model or smoke_config.model,
        data=data or smoke_config.data,
        training=training or smoke_config.training,
    )


def test_cpu_policy_rejects_bf16(smoke_config):
    profile = _replace_profile(
        smoke_config,
        model=replace(smoke_config.model, dtype="bf16"),
        training=replace(smoke_config.training, dtype="bf16"),
    )
    with pytest.raises(ValueError, match="fp32"):
        profile.validate()


def test_cpu_policy_rejects_compile(smoke_config):
    profile = _replace_profile(
        smoke_config,
        training=replace(smoke_config.training, compile=True),
    )
    with pytest.raises(ValueError, match="compile"):
        profile.validate()


def test_cpu_policy_rejects_process_parallelism(smoke_config):
    profile = _replace_profile(
        smoke_config,
        training=replace(smoke_config.training, ep_size=2),
    )
    with pytest.raises(ValueError, match="single-process"):
        profile.validate()


def test_smoke_config_rejects_action_width_mismatch(smoke_config):
    profile = _replace_profile(
        smoke_config,
        data=replace(smoke_config.data, action_dim=7),
    )
    with pytest.raises(ValueError, match="action_dim"):
        profile.validate()


def test_smoke_config_rejects_zero_loss_weights(smoke_config):
    profile = _replace_profile(
        smoke_config,
        training=replace(
            smoke_config.training,
            language_loss_weight=0.0,
            action_loss_weight=0.0,
        ),
    )
    with pytest.raises(ValueError, match="at least one"):
        profile.validate()


def test_smoke_config_rejects_unknown_yaml_keys(tmp_path, smoke_config):
    payload = yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8"))
    payload["training"]["unexpected_option"] = 1
    target = tmp_path / "bad_smoke.yaml"
    target.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown keys"):
        load_sft_config(target)


def test_smoke_config_rejects_unknown_model_overrides(smoke_config):
    profile = _replace_profile(
        smoke_config,
        model=replace(
            smoke_config.model, text_overrides={"not_a_field": 1}
        ),
    )
    with pytest.raises(ValueError, match="text_overrides"):
        profile.build_model_config(ROOT)


def test_smoke_config_requires_the_checkpoint_config(smoke_config, tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint config"):
        smoke_config.build_model_config(tmp_path)
