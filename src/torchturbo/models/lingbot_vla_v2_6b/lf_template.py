"""LlamaFactory template registration for LingBot-VLA-V2 6B.

Called by the LF adapter's ``_register_lf_templates()`` during activation.
The model package must stay importable without LlamaFactory, so every
LlamaFactory import lives inside :func:`register`.

The VLA data pipeline adds ``state`` / ``actions`` / ``action_is_pad`` next to
the media fields; this module only registers the chat and media formatting.
The action fields are collated by
:class:`torchturbo.models.lingbot_vla_v2_6b.sft_data.LingbotVLAV2SFTCollator`.
"""

from __future__ import annotations

from ...logging import get_logger

logger = get_logger(__name__)


def register() -> None:
    """Register the VLA chat template and Qwen3-VL media plugin with LF."""
    from llamafactory.data.formatter import StringFormatter
    from llamafactory.data.mm_plugin import get_mm_plugin
    from llamafactory.data.template import TEMPLATES, register_template

    if "lingbot_vla_v2_6b" in TEMPLATES:
        return

    register_template(
        name="lingbot_vla_v2_6b",
        format_user=StringFormatter(
            slots=[
                "<|im_start|>user\n{{content}}<|im_end|>\n"
                "<|im_start|>assistant\n"
            ]
        ),
        format_assistant=StringFormatter(slots=["{{content}}<|im_end|>\n"]),
        format_system=StringFormatter(
            slots=["<|im_start|>system\n{{content}}<|im_end|>\n"]
        ),
        stop_words=["<|im_end|>"],
        replace_eos=True,
        mm_plugin=get_mm_plugin(
            name="qwen3_vl",
            image_token="<|image_pad|>",
            video_token="<|video_pad|>",
        ),
    )
    logger.debug("Registered LF template 'lingbot_vla_v2_6b'")


__all__ = ["register"]
