"""ms-swift template wiring for LingBot-VLA-V2 6B.

Called by the Swift adapter's ``register_turbo_models_to_swift`` after the
``turbo_lingbot_vla_v2_6b`` model entry exists. The VLA backbone uses the
native Qwen3-VL chat and media template; the VLA-specific action fields are
added by the standalone SFT collator instead of a custom text template.
"""

from __future__ import annotations

from ...logging import get_logger

logger = get_logger(__name__)


def register() -> None:
    """Point the turbo model entry at the native Qwen3-VL template."""
    from swift.model.model_meta import MODEL_MAPPING
    from swift.template.register import TEMPLATE_MAPPING

    meta = MODEL_MAPPING.get("turbo_lingbot_vla_v2_6b")
    if meta is None:
        return
    template = "qwen3_vl"
    if template not in TEMPLATE_MAPPING:
        return
    meta.template = template
    logger.debug("Set Swift template for turbo_lingbot_vla_v2_6b -> %r", template)


__all__ = ["register"]
