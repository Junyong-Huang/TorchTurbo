"""GPU performance profile and parallel-degree search space for LingBot-VLA-V2.

The profile records the GPU reference topology from the adaptation brief:
FSDP2 shard degree 16, bf16, activation checkpointing, ``torch.compile`` and a
2048-token workload. It also declares the grid that is searched for a faster
parallel degree. The baseline topology must stay in that grid, so the
checked-in profile cannot drift from the L3 acceptance command.

Sequence parallelism is rejected here for the same reason as in
:mod:`parallel_plan`: 2048 tokens are far below the threshold where Ulysses or
context parallelism pays for its per-layer collective. Expert parallelism
stays at 1 because the fused expert split is reserved for a later adaptation.

Only the topology is resolved here. Building and timing the model is the job
of ``tools/lingbot_vla_v2_6b/bench.py``; this module stays importable on a
laptop without CUDA.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .parallel_plan import DEFAULT_EP_SIZE, MAX_SEQ_LEN

SUPPORTED_DTYPES = ("bfloat16", "float32")
BASELINE_REPORT_PATH = "reports/perf/lingbot_vla_v2_6b.json"
SEARCH_REPORT_DIR = "reports/perf/search"

_MODEL_KEYS = {"key", "config_path", "batch_size", "num_layers", "action_dim"}
_WORKLOAD_KEYS = {
    "seq_len",
    "dtype",
    "activation_checkpointing",
    "use_compile",
}
_TOPOLOGY_KEYS = {"world_size", "fsdp2_shard_degree", "ep_size", "sp_size"}
_SEARCH_KEYS = {
    "world_size",
    "shard_degrees",
    "activation_checkpointing",
    "use_compile",
}


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return value


def _as_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean, got {value!r}")
    return value


def _as_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _section(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"config section {key!r} must be a mapping")
    return value


def _check_keys(
    mapping: Mapping[str, Any], allowed: set[str], section: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"{section} has unknown keys: {unknown}")


def _as_int_list(value: Any, field: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    return tuple(_as_int(item, field) for item in value)


def _as_bool_list(value: Any, field: str) -> tuple[bool, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    return tuple(_as_bool(item, field) for item in value)


@dataclass(frozen=True)
class PerfModelConfig:
    """Model size and batch shape used by the GPU benchmark.

    Attributes:
        key: Registered TorchTurbo model key.
        config_path: Path to the checkpoint config directory, relative to the
            repository root. It holds ``config.json`` and the merged
            ``backbone_config.json``; weights are never loaded.
        batch_size: Samples per step.
        num_layers: Optional backbone text layer override. ``None`` keeps the
            checkpoint depth.
        action_dim: Number of loss-bearing action dimensions.
    """

    key: str
    config_path: str
    batch_size: int
    num_layers: int | None
    action_dim: int


@dataclass(frozen=True)
class PerfWorkloadConfig:
    """Sequence, precision and compile policy of the benchmark.

    Attributes:
        seq_len: Tokens per sample, including media tokens.
        dtype: Activation and parameter dtype; ``bfloat16`` on the GPU path.
        activation_checkpointing: Whether layer activations are recomputed.
        use_compile: Whether the training step is compiled.
    """

    seq_len: int
    dtype: str
    activation_checkpointing: bool
    use_compile: bool


@dataclass(frozen=True)
class PerfTopologyConfig:
    """Resolved parallel topology of one benchmark run.

    Attributes:
        world_size: Number of training processes.
        fsdp2_shard_degree: Parameter shard group size.
        ep_size: Expert-parallel size; fixed at 1 for this adaptation.
        sp_size: Sequence-parallel size; fixed at 1 for this workload.
    """

    world_size: int
    fsdp2_shard_degree: int
    ep_size: int
    sp_size: int


@dataclass(frozen=True)
class PerfSearchConfig:
    """Cartesian grid searched for a faster parallel degree.

    The grid keeps the world size fixed and sweeps the FSDP2 shard degree, so
    every candidate runs on the same number of devices. Shard degrees below
    the world size run hybrid sharded data parallel: the shard group is small
    and the remaining devices replicate the model.

    Attributes:
        world_size: Number of training processes the grid runs on.
        shard_degrees: Candidate FSDP2 shard degrees.
        activation_checkpointing: Candidate activation checkpointing values.
        use_compile: Candidate ``torch.compile`` values.
    """

    world_size: int
    shard_degrees: tuple[int, ...]
    activation_checkpointing: tuple[bool, ...]
    use_compile: tuple[bool, ...]


@dataclass(frozen=True)
class PerfCandidate:
    """One point of the parallel-degree search grid.

    Attributes:
        fsdp2_shard_degree: Parameter shard group size.
        activation_checkpointing: Whether activations are recomputed.
        use_compile: Whether the training step is compiled.
    """

    fsdp2_shard_degree: int
    activation_checkpointing: bool
    use_compile: bool

    @property
    def name(self) -> str:
        """Stable candidate identifier used in report filenames."""
        checkpointing = "ckpt" if self.activation_checkpointing else "nockpt"
        compile_tag = "compile" if self.use_compile else "nocompile"
        return f"fsdp2-shard-{self.fsdp2_shard_degree}-{checkpointing}-{compile_tag}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the candidate."""
        return {"name": self.name, **asdict(self)}


@dataclass(frozen=True)
class PerfPlan:
    """Loaded GPU performance profile.

    Attributes:
        model: Model size and batch shape.
        workload: Sequence, precision and compile policy.
        topology: Baseline parallel topology.
        search: Parallel-degree search grid.
    """

    model: PerfModelConfig
    workload: PerfWorkloadConfig
    topology: PerfTopologyConfig
    search: PerfSearchConfig

    def validate(self) -> None:
        """Validate the profile and require the baseline in the search grid.

        Raises:
            ValueError: If a field is out of range, the topology is not
                supported, the grid is malformed, or the baseline topology is
                not a grid member.
        """
        self.validate_workload_topology()
        if self.topology.world_size != self.search.world_size:
            raise ValueError(
                "search.world_size must match topology.world_size so every "
                "candidate runs on the same device count, got "
                f"{self.search.world_size} and {self.topology.world_size}"
            )
        grid = self.search_candidates()
        if self.baseline_candidate() not in grid:
            raise ValueError(
                "search grid must contain the baseline candidate "
                f"{self.baseline_candidate().to_dict()}; the checked-in "
                "profile and the acceptance command would drift apart"
            )

    def validate_workload_topology(self) -> None:
        """Validate one run without requiring a search-grid relationship.

        The benchmark CLI overrides the shard degree for a single search point,
        which is not itself the baseline, so the grid membership check is
        skipped for those runs.

        Raises:
            ValueError: If the model, workload or topology is unsupported.
        """
        model = self.model
        workload = self.workload
        topology = self.topology
        search = self.search

        if not model.key:
            raise ValueError("model.key must be a non-empty string")
        if not model.config_path:
            raise ValueError("model.config_path must be a non-empty string")
        if model.batch_size < 1:
            raise ValueError(
                f"model.batch_size must be positive, got {model.batch_size}"
            )
        if model.num_layers is not None and model.num_layers < 1:
            raise ValueError(
                f"model.num_layers must be positive, got {model.num_layers}"
            )
        if model.action_dim < 1:
            raise ValueError(
                f"model.action_dim must be positive, got {model.action_dim}"
            )

        if not 1 <= workload.seq_len <= MAX_SEQ_LEN:
            raise ValueError(
                f"workload.seq_len must be in [1, {MAX_SEQ_LEN}], got "
                f"{workload.seq_len}; longer rows need a sequence-parallel "
                "decision"
            )
        if workload.dtype not in SUPPORTED_DTYPES:
            raise ValueError(
                f"workload.dtype must be one of {list(SUPPORTED_DTYPES)}, got "
                f"{workload.dtype!r}"
            )

        if topology.sp_size != 1:
            raise ValueError(
                "LingBot-VLA-V2 keeps SP=1 because the 2048-token workload "
                f"does not pay for Ulysses/CP; got sp_size={topology.sp_size}"
            )
        if topology.ep_size != DEFAULT_EP_SIZE:
            raise ValueError(
                "LingBot-VLA-V2 keeps EP=1 for the first adaptation; the "
                "fused expert split is reserved, got "
                f"ep_size={topology.ep_size}"
            )
        if topology.world_size < 1:
            raise ValueError(
                f"topology.world_size must be positive, got "
                f"{topology.world_size}"
            )
        if not 1 <= topology.fsdp2_shard_degree <= topology.world_size:
            raise ValueError(
                "topology.fsdp2_shard_degree must be in "
                f"[1, {topology.world_size}], got "
                f"{topology.fsdp2_shard_degree}"
            )
        if topology.world_size % topology.fsdp2_shard_degree:
            raise ValueError(
                "topology.fsdp2_shard_degree must divide world_size, got "
                f"{topology.fsdp2_shard_degree} and {topology.world_size}"
            )

        if search.world_size < 1:
            raise ValueError(
                f"search.world_size must be positive, got {search.world_size}"
            )
        if not search.shard_degrees:
            raise ValueError("search.shard_degrees must not be empty")
        if len(set(search.shard_degrees)) != len(search.shard_degrees):
            raise ValueError("search.shard_degrees must not repeat a value")
        for degree in search.shard_degrees:
            if not 1 <= degree <= search.world_size:
                raise ValueError(
                    "search.shard_degrees entries must be in "
                    f"[1, {search.world_size}], got {degree}"
                )
            if search.world_size % degree:
                raise ValueError(
                    "search.shard_degrees entries must divide "
                    f"search.world_size={search.world_size}, got {degree}"
                )
        if len(set(search.activation_checkpointing)) != len(
            search.activation_checkpointing
        ):
            raise ValueError(
                "search.activation_checkpointing must not repeat a value"
            )
        if len(set(search.use_compile)) != len(search.use_compile):
            raise ValueError("search.use_compile must not repeat a value")

    def baseline_candidate(self) -> PerfCandidate:
        """Return the candidate described by the resolved baseline topology."""
        return PerfCandidate(
            fsdp2_shard_degree=self.topology.fsdp2_shard_degree,
            activation_checkpointing=self.workload.activation_checkpointing,
            use_compile=self.workload.use_compile,
        )

    def search_candidates(self) -> tuple[PerfCandidate, ...]:
        """Return the deterministic Cartesian product of the search grid."""
        candidates = [
            PerfCandidate(
                fsdp2_shard_degree=degree,
                activation_checkpointing=checkpointing,
                use_compile=use_compile,
            )
            for degree in self.search.shard_degrees
            for checkpointing in self.search.activation_checkpointing
            for use_compile in self.search.use_compile
        ]
        return tuple(
            sorted(
                candidates,
                key=lambda candidate: (
                    candidate.fsdp2_shard_degree,
                    candidate.activation_checkpointing,
                    candidate.use_compile,
                ),
            )
        )

    def bench_command(
        self, candidate: PerfCandidate, report_path: str
    ) -> str:
        """Render the benchmark command for one candidate.

        Args:
            candidate: Search-grid point to measure.
            report_path: Where the run writes its JSON report.

        Returns:
            A shell command that runs the benchmark with the candidate flags.
        """
        parts = [
            "bash",
            "scripts/bench/lingbot_vla_v2_6b.sh",
            "--fsdp-shard",
            str(candidate.fsdp2_shard_degree),
        ]
        if candidate.fsdp2_shard_degree != self.search.world_size:
            parts.extend(["--world-size", str(self.search.world_size)])
        if self.workload.dtype == "bfloat16":
            parts.append("--bf16")
        if candidate.activation_checkpointing:
            parts.append("--grad-checkpoint")
        if candidate.use_compile:
            parts.append("--use-compile")
        parts.extend(
            [
                "--seq-len",
                str(self.workload.seq_len),
                "--report",
                report_path,
            ]
        )
        return " ".join(parts)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable view of the profile."""
        return {
            "model": asdict(self.model),
            "workload": asdict(self.workload),
            "topology": asdict(self.topology),
            "search": asdict(self.search),
            "baseline": self.baseline_candidate().to_dict(),
            "baseline_report": BASELINE_REPORT_PATH,
        }


def parse_perf_plan(payload: Mapping[str, Any]) -> PerfPlan:
    """Build and validate a profile from a parsed YAML mapping.

    Args:
        payload: The YAML document with ``model``, ``workload``, ``topology``
            and ``search`` sections.

    Returns:
        The validated profile.

    Raises:
        ValueError: If a section, field or value is invalid.
    """
    model_section = _section(payload, "model")
    workload_section = _section(payload, "workload")
    topology_section = _section(payload, "topology")
    search_section = _section(payload, "search")
    _check_keys(model_section, _MODEL_KEYS, "model")
    _check_keys(workload_section, _WORKLOAD_KEYS, "workload")
    _check_keys(topology_section, _TOPOLOGY_KEYS, "topology")
    _check_keys(search_section, _SEARCH_KEYS, "search")

    num_layers = model_section.get("num_layers")
    if num_layers is not None:
        num_layers = _as_int(num_layers, "model.num_layers")

    plan = PerfPlan(
        model=PerfModelConfig(
            key=_as_str(model_section.get("key"), "model.key"),
            config_path=_as_str(
                model_section.get("config_path"), "model.config_path"
            ),
            batch_size=_as_int(
                model_section.get("batch_size"), "model.batch_size"
            ),
            num_layers=num_layers,
            action_dim=_as_int(model_section.get("action_dim"), "model.action_dim"),
        ),
        workload=PerfWorkloadConfig(
            seq_len=_as_int(workload_section.get("seq_len"), "workload.seq_len"),
            dtype=_as_str(workload_section.get("dtype"), "workload.dtype"),
            activation_checkpointing=_as_bool(
                workload_section.get("activation_checkpointing"),
                "workload.activation_checkpointing",
            ),
            use_compile=_as_bool(
                workload_section.get("use_compile"), "workload.use_compile"
            ),
        ),
        topology=PerfTopologyConfig(
            world_size=_as_int(
                topology_section.get("world_size"), "topology.world_size"
            ),
            fsdp2_shard_degree=_as_int(
                topology_section.get("fsdp2_shard_degree"),
                "topology.fsdp2_shard_degree",
            ),
            ep_size=_as_int(topology_section.get("ep_size"), "topology.ep_size"),
            sp_size=_as_int(topology_section.get("sp_size"), "topology.sp_size"),
        ),
        search=PerfSearchConfig(
            world_size=_as_int(
                search_section.get("world_size"), "search.world_size"
            ),
            shard_degrees=_as_int_list(
                search_section.get("shard_degrees"), "search.shard_degrees"
            ),
            activation_checkpointing=_as_bool_list(
                search_section.get("activation_checkpointing"),
                "search.activation_checkpointing",
            ),
            use_compile=_as_bool_list(
                search_section.get("use_compile"), "search.use_compile"
            ),
        ),
    )
    plan.validate()
    return plan


def load_perf_plan(path: str | Path) -> PerfPlan:
    """Load and validate a GPU performance profile from YAML.

    Args:
        path: Path to the profile YAML.

    Returns:
        The validated profile.

    Raises:
        FileNotFoundError: If the profile does not exist.
        ValueError: If the YAML document is malformed or invalid.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"performance profile not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"performance profile must be a mapping, got {type(payload).__name__}"
        )
    return parse_perf_plan(payload)


__all__ = [
    "BASELINE_REPORT_PATH",
    "PerfCandidate",
    "PerfModelConfig",
    "PerfPlan",
    "PerfSearchConfig",
    "PerfTopologyConfig",
    "PerfWorkloadConfig",
    "SEARCH_REPORT_DIR",
    "SUPPORTED_DTYPES",
    "load_perf_plan",
    "parse_perf_plan",
]
