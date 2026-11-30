"""Deterministic synthetic data for the LingBot-VLA-V2 CPU SFT smoke run.

The smoke profile never downloads the 28 GB checkpoint or its tokenizer. It
uses a character-level tokenizer whose special-token ids match the smoke
config (image 7, vision start 5, vision end 6) and patchifies synthetic camera
images exactly like the Qwen3-VL image processor: patches ordered by
(temporal, grid_h, grid_w) with channels, temporal frames and the 16x16 patch
flattened into the feature width.

The samples follow the same contract as real VLA SFT data: a chat instruction
with one ``<image>`` placeholder, a language answer, joint state, an action
chunk and an optional per-step action padding mask.
"""

from __future__ import annotations

from typing import Any

import torch

from torchturbo.models.lingbot_vla_v2_6b.configuration_lingbot_vla_v2_6b import (
    LingbotVLAV2Config,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_data import (
    IMAGE_TOKEN,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
)

_SPECIAL_IDS = {
    VISION_START_TOKEN: 5,
    VISION_END_TOKEN: 6,
    IMAGE_TOKEN: 7,
    "<|im_start|>": 8,
    "<|im_end|>": 9,
}

_INSTRUCTIONS = (
    "pick up the cube",
    "open the drawer",
    "move the arm to the left",
    "place the block on the tray",
)
_ANSWERS = (
    "grasp the red cube",
    "pull the handle",
    "move left",
    "place the block",
)


class SyntheticVLATokenizer:
    """Character tokenizer with the smoke profile's special-token ids."""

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
        if tokenize:
            raise ValueError("the smoke tokenizer only renders template text")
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
        if add_special_tokens:
            raise ValueError("the smoke tokenizer adds no special tokens")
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
                # Regular characters map above the special ids and inside the
                # reduced smoke vocabulary.
                input_ids.append(20 + ord(text[index]) % 60)
                index += 1
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


def image_to_patches(
    image: torch.Tensor, *, patch_size: int, temporal_patch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Patchify one ``[channels, height, width]`` image for Qwen3-VL.

    Args:
        image: Camera image tensor.
        patch_size: Square patch side.
        temporal_patch_size: Frames folded into one patch.

    Returns:
        ``pixel_values`` shaped ``[num_patches, channels * temporal * p * p]``
        and ``image_grid_thw`` shaped ``[1, 3]``.

    Raises:
        ValueError: If the image is smaller than one patch or not divisible by
            the patch size.
    """
    channels, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"image size {(height, width)} is not divisible by patch size "
            f"{patch_size}"
        )
    grid_h = height // patch_size
    grid_w = width // patch_size
    blocks = image.reshape(
        channels, grid_h, patch_size, grid_w, patch_size
    )
    blocks = blocks.permute(1, 3, 0, 2, 4)
    blocks = blocks.unsqueeze(3).expand(
        grid_h, grid_w, channels, temporal_patch_size, patch_size, patch_size
    )
    pixel_values = blocks.reshape(
        grid_h * grid_w,
        channels * temporal_patch_size * patch_size * patch_size,
    )
    image_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return pixel_values, image_grid_thw


def make_sample(
    config: LingbotVLAV2Config, index: int, *, image_size: int
) -> dict[str, Any]:
    """Build one deterministic VLA SFT sample.

    Args:
        config: Truncated smoke VLA config supplying the action widths and the
            vision patch geometry.
        index: Sample index; seeds the image, state and action tensors.
        image_size: Square camera image side.

    Returns:
        Sample mapping accepted by :class:`LingbotVLAV2SFTCollator`.
    """
    generator = torch.Generator().manual_seed(10_000 + index)
    vision = config.vision_config
    image = torch.rand(
        (vision.in_channels, image_size, image_size), generator=generator
    )
    pixel_values, image_grid_thw = image_to_patches(
        image,
        patch_size=vision.patch_size,
        temporal_patch_size=vision.temporal_patch_size,
    )
    state = torch.rand(config.joint_state_dim, generator=generator)
    actions = torch.randn(
        (config.chunk_size, config.action_dim), generator=generator
    )
    instruction = _INSTRUCTIONS[index % len(_INSTRUCTIONS)]
    answer = _ANSWERS[index % len(_ANSWERS)]
    sample: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": f"<image>{instruction}"},
            {"role": "assistant", "content": answer},
        ],
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "state": state,
        "actions": actions,
    }
    if index % 4 == 3:
        # The last two action steps end the episode and must not be
        # supervised; this exercises the action loss mask in the smoke loop.
        sample["action_is_pad"] = torch.tensor(
            [False] * (config.chunk_size - 2) + [True, True]
        )
    return sample


def build_dataset(
    config: LingbotVLAV2Config, *, num_samples: int, image_size: int
) -> list[dict[str, Any]]:
    """Build the synthetic smoke dataset.

    Args:
        config: Truncated smoke VLA config.
        num_samples: Number of distinct samples.
        image_size: Square camera image side.

    Returns:
        Deterministic samples cycling through the instruction/answer table.
    """
    return [
        make_sample(config, index, image_size=image_size)
        for index in range(num_samples)
    ]


__all__ = [
    "SyntheticVLATokenizer",
    "build_dataset",
    "image_to_patches",
    "make_sample",
]
