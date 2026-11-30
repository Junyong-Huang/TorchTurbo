"""SFT data template and batch collator for LingBot-VLA-V2 6B.

The first SFT version consumes one ``camera_wrist_right`` camera image, the
language instruction and the joint state / action chunk. Samples follow the
LlamaFactory / ms-swift media convention: an instruction conversation under
``messages`` plus an ``images`` list. A sample may also carry the already
preprocessed ``pixel_values`` / ``image_grid_thw`` pair; the CPU smoke path
uses that to skip the PIL-based image processor.

The template renders the conversation with the tokenizer chat template,
expands each camera placeholder to the Qwen3-VL image span and masks the
prompt tokens in ``labels``. The collator pads the text rows and delegates the
action fields to :class:`LingbotVLAV2ActionCollator`, so a batch carries the
keys the adapter declares in ``MULTIMODAL_INPUT_KEYS`` and ``VLA_INPUT_KEYS``.

Loss supervision is split the same way as the VLA policy: ``labels`` masks the
language tokens and ``actions_mask`` masks the flow-matching action elements.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from .action_collator import LingbotVLAV2ActionCollator
from .configuration_lingbot_vla_v2_6b import LingbotVLAV2Config

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"
IMAGE_TOKEN = "<|image_pad|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"

# Keys of one collated SFT batch. Media keys are present only for batches with
# camera images; the action keys are always present.
SFT_OUTPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "labels",
    "state",
    "actions",
    "actions_mask",
)


class LingbotVLAV2SFTTemplate:
    """Encode one VLA instruction sample into model inputs and loss masks.

    Args:
        config: VLA config providing the vision merge geometry and the text
            length limit is not implied; truncation is rejected explicitly.
        tokenizer: Tokenizer with a chat template, EOS and pad tokens. The
            Qwen3-VL tokenizer adds the image span tokens to its vocabulary.
        image_processor: Optional callable turning raw ``images`` into a dict
            with ``pixel_values`` and ``image_grid_thw``. Samples that already
            carry both fields bypass it.
        max_length: Optional hard limit for the encoded token row. Samples
            over the limit raise instead of being silently truncated, because
            truncation would drop supervised tokens.

    Sample contract:

    * ``messages``: non-empty chat messages. When the last message is an
      assistant answer its tokens are supervised; otherwise the sample is
      action-only and every language label is masked.
    * ``images``: one image per ``<image>`` placeholder, already resized to
      ``image_size``. Alternatively ``pixel_values`` ``[num_patches, width]``
      and ``image_grid_thw`` ``[num_images, 3]`` may be supplied directly.
    * ``state`` / ``actions`` / ``action_is_pad``: forwarded to the action
      collator unchanged.
    """

    def __init__(
        self,
        config: LingbotVLAV2Config,
        tokenizer: Any,
        *,
        image_processor: Callable[..., Mapping[str, Tensor]] | None = None,
        max_length: int | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.image_token_id = int(tokenizer.convert_tokens_to_ids(IMAGE_TOKEN))
        self.vision_start_token_id = int(
            tokenizer.convert_tokens_to_ids(VISION_START_TOKEN)
        )
        self.vision_end_token_id = int(
            tokenizer.convert_tokens_to_ids(VISION_END_TOKEN)
        )

    def encode(self, sample: Mapping[str, Any]) -> dict[str, Tensor]:
        """Encode one sample.

        Args:
            sample: Mapping following the sample contract above.

        Returns:
            ``input_ids`` / ``attention_mask`` / ``labels`` as 1-D tensors and
            the optional media tensors.

        Raises:
            ValueError: If messages, media or the token budget is invalid.
        """
        messages = self._messages(sample)
        media = self._media(sample)
        grids = [] if media is None else media["grids"]

        prompt_text, answer_text = self._render(messages)
        prompt_text = self._expand_placeholders(prompt_text, grids)
        prompt_ids = self._encode(prompt_text, role="prompt")
        prompt_ids = self._expand_image_tokens(prompt_ids, grids)
        answer_ids = self._encode(answer_text, role="answer")

        input_ids = prompt_ids + answer_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
        if self.max_length is not None and len(input_ids) > self.max_length:
            raise ValueError(
                f"sample encodes to {len(input_ids)} tokens, over max_length="
                f"{self.max_length}; raise the budget instead of truncating "
                "supervised tokens"
            )

        encoded = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if media is not None:
            encoded["pixel_values"] = media["pixel_values"]
            encoded["image_grid_thw"] = media["image_grid_thw"]
        return encoded

    def _messages(self, sample: Mapping[str, Any]) -> list[dict[str, Any]]:
        messages = sample.get("messages")
        if not isinstance(messages, Sequence) or isinstance(messages, str):
            raise ValueError("sample 'messages' must be a list of chat messages")
        if len(messages) == 0:
            raise ValueError("sample 'messages' must not be empty")
        checked = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise ValueError(f"message {index} must be a mapping")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not role:
                raise ValueError(f"message {index} has no role")
            if not isinstance(content, str):
                raise ValueError(
                    f"message {index} content must be a string; structured "
                    "content is not part of the VLA SFT template"
                )
            checked.append({"role": role, "content": content})
        return checked

    def _media(
        self, sample: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Resolve the camera media to patches and per-image grids."""
        if "pixel_values" in sample:
            pixel_values = sample["pixel_values"]
            grid_thw = sample.get("image_grid_thw")
            if not isinstance(pixel_values, Tensor) or pixel_values.ndim != 2:
                raise ValueError(
                    "sample 'pixel_values' must be a 2-D [num_patches, width] "
                    f"tensor, got {type(pixel_values).__name__}"
                )
            if (
                not isinstance(grid_thw, Tensor)
                or grid_thw.ndim != 2
                or grid_thw.shape[1] != 3
            ):
                raise ValueError(
                    "sample 'image_grid_thw' must be a [num_images, 3] tensor"
                )
        else:
            images = sample.get("images")
            if images is None:
                return None
            if isinstance(images, Tensor):
                images = [images]
            if not isinstance(images, Sequence) or len(images) == 0:
                raise ValueError("sample 'images' must be a non-empty list")
            if self.image_processor is None:
                raise ValueError(
                    "raw 'images' need an image_processor; pass preprocessed "
                    "pixel_values/image_grid_thw for the CPU path"
                )
            processed = self.image_processor(
                images=list(images), return_tensors="pt"
            )
            pixel_values = processed["pixel_values"]
            grid_thw = processed["image_grid_thw"]
            if not isinstance(pixel_values, Tensor) or pixel_values.ndim != 2:
                raise ValueError("image_processor returned invalid pixel_values")
            if (
                not isinstance(grid_thw, Tensor)
                or grid_thw.ndim != 2
                or grid_thw.shape[1] != 3
            ):
                raise ValueError("image_processor returned invalid image_grid_thw")

        grids = [[int(value) for value in row] for row in grid_thw.tolist()]
        if pixel_values.shape[0] != sum(math.prod(grid) for grid in grids):
            raise ValueError(
                "pixel_values has "
                f"{pixel_values.shape[0]} patches but image_grid_thw describes "
                f"{sum(math.prod(grid) for grid in grids)}"
            )
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thw.to(dtype=torch.long),
            "grids": grids,
        }

    def _render(self, messages: list[dict[str, Any]]) -> tuple[str, str]:
        """Render the prompt and the supervised answer suffix."""
        tokenizer = self.tokenizer
        last = messages[-1]
        if last["role"] == "assistant":
            if len(messages) < 2:
                raise ValueError(
                    "an assistant answer needs a preceding user turn"
                )
            prompt_messages = messages[:-1]
            full_text = tokenizer.apply_chat_template(messages, tokenize=False)
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            if not full_text.startswith(prompt_text):
                raise ValueError(
                    "chat template is not prefix-stable; the assistant answer "
                    "cannot be isolated for the loss mask"
                )
            return prompt_text, full_text[len(prompt_text) :]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt_text, ""

    def _expand_placeholders(self, text: str, grids: list[list[int]]) -> str:
        """Replace camera placeholders with the Qwen3-VL image span."""
        num_images = len(grids)
        if text.count(IMAGE_PLACEHOLDER) == num_images:
            span = VISION_START_TOKEN + IMAGE_TOKEN + VISION_END_TOKEN
            parts = text.split(IMAGE_PLACEHOLDER)
            rebuilt = [parts[0]]
            for part in parts[1:]:
                rebuilt.append(span)
                rebuilt.append(part)
            text = "".join(rebuilt)
        elif text.count(IMAGE_TOKEN) != num_images:
            raise ValueError(
                f"sample has {num_images} images but the prompt carries "
                f"{text.count(IMAGE_PLACEHOLDER)} {IMAGE_PLACEHOLDER!r} "
                "placeholders"
            )
        return text

    def _encode(self, text: str, *, role: str) -> list[int]:
        if not text:
            return []
        encoded = self.tokenizer(text, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        if isinstance(input_ids, Tensor):
            input_ids = input_ids.tolist()
        if len(input_ids) == 0:
            return []
        if isinstance(input_ids[0], list):
            raise ValueError(
                f"{role} text encoded to a batch; expected a single sequence"
            )
        return [int(token) for token in input_ids]

    def _expand_image_tokens(
        self, input_ids: list[int], grids: list[list[int]]
    ) -> list[int]:
        """Expand one image token per camera to its patch grid."""
        positions = [
            index
            for index, token in enumerate(input_ids)
            if token == self.image_token_id
        ]
        if len(positions) != len(grids):
            raise ValueError(
                f"prompt carries {len(positions)} image tokens for "
                f"{len(grids)} images"
            )
        num_tokens = [
            math.prod(grid) // (self.spatial_merge_size**2) for grid in grids
        ]
        for grid, count in zip(grids, num_tokens):
            if math.prod(grid) % (self.spatial_merge_size**2):
                raise ValueError(
                    f"image grid {grid} is not divisible by "
                    f"spatial_merge_size={self.spatial_merge_size}"
                )
        expanded = []
        image_index = 0
        for token in input_ids:
            if token != self.image_token_id:
                expanded.append(token)
                continue
            expanded.extend([token] * num_tokens[image_index])
            image_index += 1
        return expanded


class LingbotVLAV2SFTCollator:
    """Collate VLA instruction samples into a training batch.

    Args:
        config: VLA config fixing the action widths and the vision geometry.
        tokenizer: Tokenizer shared with :class:`LingbotVLAV2SFTTemplate`.
        image_processor: Optional raw-image processor; see the template.
        padding_side: ``"right"`` (default) or ``"left"``. Left padding keeps
            the last token at the row end, which generation needs.
        dtype: Floating dtype of ``pixel_values``, ``state`` and ``actions``.
        max_length: Optional token-row limit; over-limit samples raise.

    The returned batch contains ``input_ids``, ``attention_mask``, ``labels``,
    ``pixel_values`` / ``image_grid_thw`` when the samples carry media, and the
    ``state`` / ``actions`` / ``actions_mask`` action fields.
    """

    def __init__(
        self,
        config: LingbotVLAV2Config,
        tokenizer: Any,
        *,
        image_processor: Callable[..., Mapping[str, Tensor]] | None = None,
        padding_side: str = "right",
        dtype: torch.dtype = torch.float32,
        max_length: int | None = None,
    ) -> None:
        if padding_side not in ("right", "left"):
            raise ValueError(
                f"padding_side must be 'right' or 'left', got {padding_side!r}"
            )
        self.config = config
        self.tokenizer = tokenizer
        self.padding_side = padding_side
        self.dtype = dtype
        self.template = LingbotVLAV2SFTTemplate(
            config,
            tokenizer,
            image_processor=image_processor,
            max_length=max_length,
        )
        self.action_collator = LingbotVLAV2ActionCollator(config, dtype=dtype)

    def __call__(
        self, samples: Sequence[Mapping[str, Any]]
    ) -> dict[str, Tensor]:
        """Collate a list of samples.

        Args:
            samples: Per-sample mappings following the template contract.

        Returns:
            The padded training batch.

        Raises:
            ValueError: If the batch is empty, a sample misses an action field
                or media is only present on part of the batch.
        """
        if len(samples) == 0:
            raise ValueError("the SFT collator needs at least one sample")
        for index, sample in enumerate(samples):
            for key in ("state", "actions"):
                if key not in sample:
                    raise ValueError(f"sample {index} is missing {key!r}")

        encoded = [self.template.encode(sample) for sample in samples]
        batch_size = len(encoded)
        max_length = max(int(item["input_ids"].numel()) for item in encoded)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("the tokenizer needs a pad_token_id for SFT")

        input_ids = torch.full(
            (batch_size, max_length), pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros(
            (batch_size, max_length), dtype=torch.long
        )
        labels = torch.full(
            (batch_size, max_length), IGNORE_INDEX, dtype=torch.long
        )
        for index, item in enumerate(encoded):
            length = int(item["input_ids"].numel())
            offset = 0 if self.padding_side == "right" else max_length - length
            stop = offset + length
            input_ids[index, offset:stop] = item["input_ids"]
            attention_mask[index, offset:stop] = item["attention_mask"]
            labels[index, offset:stop] = item["labels"]

        batch: dict[str, Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        with_media = ["pixel_values" in item for item in encoded]
        if any(with_media) and not all(with_media):
            raise ValueError(
                "a VLA SFT batch cannot mix samples with and without media"
            )
        if all(with_media):
            batch["pixel_values"] = torch.cat(
                [item["pixel_values"] for item in encoded], dim=0
            ).to(dtype=self.dtype)
            batch["image_grid_thw"] = torch.cat(
                [item["image_grid_thw"] for item in encoded], dim=0
            )
        batch.update(self.action_collator(samples))
        return batch


__all__ = [
    "IGNORE_INDEX",
    "IMAGE_PLACEHOLDER",
    "IMAGE_TOKEN",
    "SFT_OUTPUT_KEYS",
    "LingbotVLAV2SFTCollator",
    "LingbotVLAV2SFTTemplate",
    "VISION_END_TOKEN",
    "VISION_START_TOKEN",
]
