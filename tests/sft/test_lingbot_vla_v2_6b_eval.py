"""Downstream evaluation tests for LingBot-VLA-V2 6B.

The unit tests pin the transcribed official sampler and metric formulas
against the TorchTurbo action head. The end-to-end tests run the real
convergence tool with ``--eval`` on the truncated CPU profile, so they fail if
the task or held-out evaluation stops agreeing with the official reference
implementation or stops improving the task metrics.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.lingbot_vla_v2_6b.action_head import (
    ActionHeadProjections,
    FlowMatchingActionHead,
    sinusoidal_time_embedding,
)
from torchturbo.models.lingbot_vla_v2_6b.model import (
    TurboLingbotVLAV2ForConditionalGeneration,
)
from torchturbo.models.lingbot_vla_v2_6b.sft_config import load_sft_config
from torchturbo.models.lingbot_vla_v2_6b.sft_data import (
    LingbotVLAV2SFTCollator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL = REPO_ROOT / "tools" / "sft" / "convergence.py"
TOOLS_DIR = REPO_ROOT / "tools" / "sft"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from _official_eval_reference import (  # noqa: E402
    flow_matching_mse,
    language_cross_entropy,
    sample_actions,
    sinusoidal_time_embedding as reference_sinusoidal_time_embedding,
    suffix_velocity,
)
from downstream_eval import (  # noqa: E402
    build_eval_batches,
    evaluate,
)
from smoke_data import SyntheticVLATokenizer  # noqa: E402


@pytest.fixture(scope="module")
def config():
    profile = load_sft_config(
        REPO_ROOT / "configs" / "sft" / "lingbot_vla_v2_6b_smoke.yaml"
    )
    return profile.build_model_config(REPO_ROOT)


@pytest.fixture(scope="module")
def head(config):
    torch.manual_seed(0)
    projections = ActionHeadProjections.build(config)
    return FlowMatchingActionHead(config, projections)


def _state_and_noise(
    head: FlowMatchingActionHead, batch: int = 2, seed: int = 0
):
    generator = torch.Generator().manual_seed(seed)
    state = torch.randn(
        batch, head.max_state_dim, generator=generator
    )
    noise = torch.randn(
        batch, head.chunk_size, head.max_action_dim, generator=generator
    )
    time = torch.rand(batch, generator=generator)
    return state, noise, time


def test_sinusoidal_embedding_matches_the_head(head: FlowMatchingActionHead):
    generator = torch.Generator().manual_seed(3)
    time = torch.rand(4, generator=generator)

    reference = reference_sinusoidal_time_embedding(
        time, head.expert_hidden_size
    )
    turbo = sinusoidal_time_embedding(time, head.expert_hidden_size)

    assert torch.allclose(reference, turbo, atol=1e-6)


def test_suffix_velocity_matches_the_head_projection_path(
    head: FlowMatchingActionHead,
):
    state, noise, time = _state_and_noise(head)
    actions = torch.randn_like(noise)
    noisy_actions = time[:, None, None] * noise + (
        1 - time[:, None, None]
    ) * actions

    reference = suffix_velocity(
        state,
        noisy_actions,
        time,
        head.projections,
        chunk_size=head.chunk_size,
    )
    suffix = head.embed_suffix(state, noisy_actions, time)
    turbo = head.projections.action_out_proj(
        suffix.embs[:, -head.chunk_size :]
    )

    assert torch.allclose(reference, turbo, atol=1e-6)


def test_sampler_runs_the_official_step_count(
    head: FlowMatchingActionHead,
):
    state, noise, _ = _state_and_noise(head)
    for num_steps in (1, 3, 10):
        sampled, steps = sample_actions(
            state,
            noise,
            head.projections,
            num_steps=num_steps,
            chunk_size=head.chunk_size,
        )

        assert steps == num_steps
        assert sampled.shape == noise.shape


def test_sampler_matches_the_head_euler_loop(
    head: FlowMatchingActionHead,
):
    state, noise, _ = _state_and_noise(head)
    num_steps = 10

    reference, reference_steps = sample_actions(
        state,
        noise,
        head.projections,
        num_steps=num_steps,
        chunk_size=head.chunk_size,
    )

    dt = torch.tensor(-1.0 / num_steps, dtype=noise.dtype)
    x_t = noise
    time = torch.tensor(1.0, dtype=noise.dtype)
    steps = 0
    while time >= -dt / 2:
        steps += 1
        suffix = head.embed_suffix(state, x_t, time.expand(noise.shape[0]))
        velocity = head.projections.action_out_proj(
            suffix.embs[:, -head.chunk_size :]
        )
        x_t = x_t + dt * velocity
        time = time + dt

    assert steps == reference_steps == num_steps
    assert torch.allclose(reference, x_t, atol=1e-6)


def test_flow_matching_mse_matches_the_official_masked_reduction(
    head: FlowMatchingActionHead,
):
    state, noise, time = _state_and_noise(head)
    actions = torch.randn_like(noise)
    actions_mask = torch.ones_like(noise, dtype=torch.bool)
    actions_mask[:, :, head.action_dim :] = False
    actions_mask[0, -1, :] = False
    velocity = torch.randn_like(noise)

    expected = ((noise - actions - velocity).square() * actions_mask)
    expected = expected.sum() / actions_mask.sum()
    reference = flow_matching_mse(
        velocity,
        noise,
        actions,
        action_dim=head.action_dim,
        actions_mask=actions_mask,
    )
    unmasked = flow_matching_mse(
        velocity, noise, actions, action_dim=head.action_dim
    )
    expected_unmasked = (
        (noise - actions - velocity).square()[:, :, : head.action_dim].mean()
    )

    assert torch.allclose(reference, expected, atol=1e-6)
    assert torch.allclose(unmasked, expected_unmasked, atol=1e-6)


def test_language_cross_entropy_matches_torch():
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn(2, 6, 11, generator=generator)
    labels = torch.randint(0, 11, (2, 6), generator=generator)
    labels[:, :3] = -100

    reference = language_cross_entropy(logits, labels)
    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 11),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )

    assert torch.allclose(reference, expected, atol=1e-6)


def test_evaluate_agrees_between_the_two_paths(config):
    torch.manual_seed(0)
    model = TurboLingbotVLAV2ForConditionalGeneration(config)
    collator = LingbotVLAV2SFTCollator(
        config,
        SyntheticVLATokenizer(),
        max_length=config.text_config.max_position_embeddings,
    )
    batches = build_eval_batches(
        config, collator, count=2, offset=100, seed=0
    )

    evaluation = evaluate(
        model, batches, num_steps=config.num_steps, dtype=torch.float32
    )

    assert evaluation.num_samples == 2
    assert evaluation.num_steps == config.num_steps
    assert evaluation.euler_steps == config.num_steps
    for name, difference in evaluation.agreement().items():
        assert difference < 1e-6, name
    for metrics in (evaluation.turbo, evaluation.reference):
        for name in (
            "action_mae",
            "action_mse",
            "flow_matching_mse",
            "language_ce",
        ):
            value = getattr(metrics, name)
            assert math.isfinite(value)
            assert value > 0.0


def test_cli_eval_writes_the_comparison_report(tmp_path: Path):
    report = tmp_path / "convergence.md"
    curve_path = tmp_path / "convergence.json"
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--steps",
            "120",
            "--eval",
            "--baseline",
            "official",
            "--report",
            str(report),
            "--json",
            str(curve_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(curve_path.read_text(encoding="utf-8"))
    assert data["verdict"] == "PASS"
    evaluation = data["eval"]
    assert evaluation["baseline"] == "official"
    assert evaluation["task"]["initial"]["num_samples"] == 8
    assert evaluation["held_out"]["initial"]["num_samples"] == 8
    assert evaluation["task"]["initial"]["euler_steps"] == 10
    for check in evaluation["checks"]:
        assert check["passed"], check
    task_flow = evaluation["task"]
    assert (
        task_flow["trained"]["turbo"]["flow_matching_mse"]
        < task_flow["initial"]["reference"]["flow_matching_mse"]
    )
    assert "EVAL PASS" in result.stdout

    markdown = report.read_text(encoding="utf-8")
    assert "## Downstream eval" in markdown
    assert "### Task eval" in markdown
    assert "### Held-out eval" in markdown
    assert "### Reference agreement" in markdown
    assert "PASS: short SFT convergence and downstream eval" in markdown


def test_cli_rejects_overlapping_eval_sets():
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--steps",
            "2",
            "--eval",
            "--held-out-offset",
            "4",
            "--report",
            "",
            "--json",
            "",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert result.returncode == 2
    assert "must not overlap" in result.stdout


def test_cli_rejects_a_baseline_without_eval():
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--steps",
            "2",
            "--baseline",
            "official",
            "--report",
            "",
            "--json",
            "",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert result.returncode == 2
    assert "--baseline requires --eval" in result.stdout
