"""Short-sequence SP decision tests for the LingBot-VLA-V2 6B adapter.

The adaptation deliberately keeps Ulysses/CP off because the packed row is
2048 tokens. These tests pin the written decision to the code constants, the
parallel plan and the model hooks, so the document cannot drift away from the
implementation.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from torch import nn

from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.parallel_plan import (
    MAX_SEQ_LEN,
    SEQUENCE_PARALLEL_MIN_TOKENS,
    TOKENIZER_MAX_LENGTH,
    build_parallel_policy,
    get_parallel_plan,
    sequence_parallel_is_applicable,
)

ROOT = Path(__file__).resolve().parents[2]
SP_DOC = ROOT / "docs" / "runs" / "lingbot_vla_v2_6b" / "short_sequence_sp.md"

DOC_FACTS = (
    "max_seq_len",
    "2048",
    "tokenizer_max_length",
    "8192",
    "sp_size=1",
    "ulysses_parallel_size: 1",
    "register_sp_attention_interface",
    "media fusion",
    "tools/lingbot_vla_v2_6b/parallel_plan.py --config",
    "tools/lingbot_vla_v2_6b/estimate_memory.py --config",
)


def test_short_sequence_threshold_pins_the_decision():
    assert MAX_SEQ_LEN == 2048
    assert TOKENIZER_MAX_LENGTH == 75
    assert SEQUENCE_PARALLEL_MIN_TOKENS == 8192
    assert not sequence_parallel_is_applicable(MAX_SEQ_LEN)
    assert not sequence_parallel_is_applicable(TOKENIZER_MAX_LENGTH)
    assert sequence_parallel_is_applicable(SEQUENCE_PARALLEL_MIN_TOKENS)


def test_both_presets_keep_sequence_parallelism_off():
    for world_size in (1, 16):
        policy = build_parallel_policy(world_size)
        assert policy.sp_size == 1


def test_plan_refuses_sequence_parallelism():
    plan = get_parallel_plan()
    assert plan.sp_size == 1
    with pytest.raises(ValueError, match="Ulysses/CP"):
        get_parallel_plan(sp_size=2)


def test_sp_attention_interface_stays_unregistered():
    model = TurboLingbotVLAV2ForConditionalGeneration.__new__(
        TurboLingbotVLAV2ForConditionalGeneration
    )

    assert model.register_sp_attention_interface({"sp_size": 1}) is None
    with pytest.raises(NotImplementedError, match="sequence parallelism"):
        model.register_sp_attention_interface({"sp_size": 2})


def test_slicing_boundary_is_the_text_model_entry():
    language_model = nn.Identity()
    model = TurboLingbotVLAV2ForConditionalGeneration.__new__(
        TurboLingbotVLAV2ForConditionalGeneration
    )
    model.model = SimpleNamespace(
        qwenvl_with_expert=SimpleNamespace(
            qwenvl=SimpleNamespace(
                model=SimpleNamespace(language_model=language_model)
            )
        )
    )

    spec = model.get_sequence_parallel_input_slicing_spec()

    # The spec is declared but inactive while sp_size=1; media fusion happens
    # before this boundary.
    assert spec.module is language_model
    assert spec.forward_name == "forward"


def test_sp_document_records_the_decision():
    assert SP_DOC.is_file(), f"missing short-sequence SP document: {SP_DOC}"
    text = SP_DOC.read_text(encoding="utf-8")

    lowered = text.lower()
    for fact in DOC_FACTS:
        assert fact.lower() in lowered, f"document is missing {fact!r}"

    assert "ulysses" in lowered
    assert "context parallelism" in lowered or "context parallel" in lowered
