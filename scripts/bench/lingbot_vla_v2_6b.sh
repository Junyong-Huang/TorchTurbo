#!/usr/bin/env bash
# GPU step-time benchmark entry point for LingBot-VLA-V2 6B.
#
# Usage:
#   bash scripts/bench/lingbot_vla_v2_6b.sh \
#       --fsdp-shard 16 --bf16 --grad-checkpoint --use-compile \
#       --seq-len 2048 --report reports/perf/lingbot_vla_v2_6b.json
#
# The script resolves and validates the topology through the Python benchmark
# and launches one torchrun process per rank. A torch.profiler window runs
# after the timed steps; pass --no-profile to skip it. Pass --dry-run to check
# the flags on a CPU-only host without building the model.
#
# Environment:
#   PYTHON              Interpreter to use (default: python).
#   TOPOLOGY_CONFIG     Performance profile YAML.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -z "${PYTHON:-}" ]]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON="python"
    else
        PYTHON="python3"
    fi
fi
TOPOLOGY_CONFIG="${TOPOLOGY_CONFIG:-configs/perf/lingbot_vla_v2_6b_gpu.yaml}"
BENCH_SCRIPT="tools/lingbot_vla_v2_6b/bench.py"

FSDP_SHARD=""
WORLD_SIZE=""
DTYPE=""
GRAD_CHECKPOINT=0
USE_COMPILE=0
SEQ_LEN=""
REPORT="reports/perf/lingbot_vla_v2_6b.json"
WARMUP_STEPS=""
MEASURE_STEPS=""
LAYERS=""
PROFILE=1
PROFILE_STEPS=""
TRACE=""
PEAK_TFLOPS=""
DRY_RUN=0

usage() {
    sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    echo "error: $*" >&2
    exit 2
}

require_value() {
    [[ $# -ge 2 ]] || die "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fsdp-shard)
            require_value "$@"
            FSDP_SHARD="$2"
            shift 2
            ;;
        --world-size)
            require_value "$@"
            WORLD_SIZE="$2"
            shift 2
            ;;
        --bf16)
            DTYPE="bfloat16"
            shift
            ;;
        --fp32)
            DTYPE="float32"
            shift
            ;;
        --grad-checkpoint)
            GRAD_CHECKPOINT=1
            shift
            ;;
        --use-compile)
            USE_COMPILE=1
            shift
            ;;
        --seq-len)
            require_value "$@"
            SEQ_LEN="$2"
            shift 2
            ;;
        --report)
            require_value "$@"
            REPORT="$2"
            shift 2
            ;;
        --warmup-steps)
            require_value "$@"
            WARMUP_STEPS="$2"
            shift 2
            ;;
        --measure-steps)
            require_value "$@"
            MEASURE_STEPS="$2"
            shift 2
            ;;
        --layers)
            require_value "$@"
            LAYERS="$2"
            shift 2
            ;;
        --no-profile)
            PROFILE=0
            shift
            ;;
        --profile-steps)
            require_value "$@"
            PROFILE_STEPS="$2"
            shift 2
            ;;
        --trace)
            require_value "$@"
            TRACE="$2"
            shift 2
            ;;
        --peak-tflops)
            require_value "$@"
            PEAK_TFLOPS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

[[ -n "${FSDP_SHARD}" ]] || die "--fsdp-shard is required"
[[ -n "${SEQ_LEN}" ]] || die "--seq-len is required"
[[ -n "${REPORT}" ]] || die "--report must not be empty"
[[ "${FSDP_SHARD}" =~ ^[1-9][0-9]*$ ]] \
    || die "--fsdp-shard must be a positive integer, got '${FSDP_SHARD}'"
[[ "${SEQ_LEN}" =~ ^[1-9][0-9]*$ ]] \
    || die "--seq-len must be a positive integer, got '${SEQ_LEN}'"

if [[ -z "${WORLD_SIZE}" ]]; then
    WORLD_SIZE="${FSDP_SHARD}"
fi
[[ "${WORLD_SIZE}" =~ ^[1-9][0-9]*$ ]] \
    || die "--world-size must be a positive integer, got '${WORLD_SIZE}'"
if (( WORLD_SIZE % FSDP_SHARD != 0 )); then
    die "--world-size must be a multiple of --fsdp-shard," \
        "got ${WORLD_SIZE} and ${FSDP_SHARD}"
fi

if [[ -z "${DTYPE}" ]]; then
    DTYPE="bfloat16"
fi

if [[ -n "${WARMUP_STEPS}" && ! "${WARMUP_STEPS}" =~ ^[0-9]+$ ]]; then
    die "--warmup-steps must be a non-negative integer, got '${WARMUP_STEPS}'"
fi
if [[ -n "${MEASURE_STEPS}" && ! "${MEASURE_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--measure-steps must be a positive integer, got '${MEASURE_STEPS}'"
fi
if [[ -n "${LAYERS}" && ! "${LAYERS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--layers must be a positive integer, got '${LAYERS}'"
fi
if [[ -n "${PROFILE_STEPS}" && ! "${PROFILE_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--profile-steps must be a positive integer, got '${PROFILE_STEPS}'"
fi
if [[ -n "${PEAK_TFLOPS}" ]] && ! awk -v value="${PEAK_TFLOPS}" \
    'BEGIN { exit !(value ~ /^[0-9]+([.][0-9]+)?$/ && value > 0) }'; then
    die "--peak-tflops must be a positive number, got '${PEAK_TFLOPS}'"
fi

cd "${REPO_ROOT}"

COMMON_ARGS=(
    --topology-config "${TOPOLOGY_CONFIG}"
    --report "${REPORT}"
    --seq-len "${SEQ_LEN}"
    --fsdp-shard "${FSDP_SHARD}"
    --world-size "${WORLD_SIZE}"
    --dtype "${DTYPE}"
)
if [[ "${GRAD_CHECKPOINT}" == "1" ]]; then
    COMMON_ARGS+=(--grad-checkpoint)
fi
if [[ "${USE_COMPILE}" == "1" ]]; then
    COMMON_ARGS+=(--use-compile)
fi
if [[ -n "${WARMUP_STEPS}" ]]; then
    COMMON_ARGS+=(--warmup-steps "${WARMUP_STEPS}")
fi
if [[ -n "${MEASURE_STEPS}" ]]; then
    COMMON_ARGS+=(--measure-steps "${MEASURE_STEPS}")
fi
if [[ -n "${LAYERS}" ]]; then
    COMMON_ARGS+=(--layers "${LAYERS}")
fi
if [[ "${PROFILE}" == "0" ]]; then
    COMMON_ARGS+=(--no-profile)
fi
if [[ -n "${PROFILE_STEPS}" ]]; then
    COMMON_ARGS+=(--profile-steps "${PROFILE_STEPS}")
fi
if [[ -n "${TRACE}" ]]; then
    COMMON_ARGS+=(--trace "${TRACE}")
fi
if [[ -n "${PEAK_TFLOPS}" ]]; then
    COMMON_ARGS+=(--peak-tflops "${PEAK_TFLOPS}")
fi

TORCHRUN_CMD=(
    "${PYTHON}" -m torch.distributed.run
    --nproc_per_node "${WORLD_SIZE}"
    "${BENCH_SCRIPT}"
    "${COMMON_ARGS[@]}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    "${PYTHON}" "${BENCH_SCRIPT}" "${COMMON_ARGS[@]}" --dry-run
    echo "torchrun command: ${TORCHRUN_CMD[*]}"
    exit 0
fi

echo "launching: ${TORCHRUN_CMD[*]}"
exec "${TORCHRUN_CMD[@]}"
