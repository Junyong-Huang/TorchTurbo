#!/usr/bin/env bash
# Short SFT convergence verification entry point for LingBot-VLA-V2 6B.
#
# Usage:
#   bash scripts/verify/lingbot_vla_v2_6b_convergence.sh --short-sft \
#       [--eval --baseline official] \
#       --report reports/convergence/lingbot_vla_v2_6b.md
#
# The verified protocol is the CPU-truncated one: 2 text layers, 1 vision
# layer, fp32, eager attention, eager token-MoE fallback, no compile, single
# process, random initialization (the 28 GB checkpoint is never downloaded).
# The run trains the combined language and flow-matching action loss for a
# short budget, records every step, and fails unless the total, language and
# action losses drop and trend down.
#
# With --eval the run also evaluates the short SFT task samples and unseen
# held-out samples before and after training, using the official Euler
# sampler and the transcribed official reference implementation as the
# baseline. --baseline defaults to official when --eval is set.
#
# The full scale GPU protocol needs the cluster resource approval and the GPU
# SFT profile; it is not part of this CPU verification.
#
# Environment:
#   PYTHON  Interpreter to use (default: python).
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

SHORT_SFT=0
EVAL=0
BASELINE=""
REPORT="reports/convergence/lingbot_vla_v2_6b.md"
JSON=""
STEPS=""
BATCH_SIZE=""
LAYERS=""
WINDOW=""
MIN_RELATIVE_DROP=""
SEED=""
EVAL_SAMPLES=""
EVAL_OFFSET=""
HELD_OUT_SAMPLES=""
HELD_OUT_OFFSET=""
NUM_STEPS=""
ATOL=""

usage() {
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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
        --short-sft)
            SHORT_SFT=1
            shift
            ;;
        --eval)
            EVAL=1
            shift
            ;;
        --baseline)
            require_value "$@"
            BASELINE="$2"
            shift 2
            ;;
        --eval-samples)
            require_value "$@"
            EVAL_SAMPLES="$2"
            shift 2
            ;;
        --eval-offset)
            require_value "$@"
            EVAL_OFFSET="$2"
            shift 2
            ;;
        --held-out-samples)
            require_value "$@"
            HELD_OUT_SAMPLES="$2"
            shift 2
            ;;
        --held-out-offset)
            require_value "$@"
            HELD_OUT_OFFSET="$2"
            shift 2
            ;;
        --num-steps)
            require_value "$@"
            NUM_STEPS="$2"
            shift 2
            ;;
        --atol)
            require_value "$@"
            ATOL="$2"
            shift 2
            ;;
        --report)
            require_value "$@"
            REPORT="$2"
            shift 2
            ;;
        --json)
            require_value "$@"
            JSON="$2"
            shift 2
            ;;
        --steps)
            require_value "$@"
            STEPS="$2"
            shift 2
            ;;
        --batch-size)
            require_value "$@"
            BATCH_SIZE="$2"
            shift 2
            ;;
        --layers)
            require_value "$@"
            LAYERS="$2"
            shift 2
            ;;
        --window)
            require_value "$@"
            WINDOW="$2"
            shift 2
            ;;
        --min-relative-drop)
            require_value "$@"
            MIN_RELATIVE_DROP="$2"
            shift 2
            ;;
        --seed)
            require_value "$@"
            SEED="$2"
            shift 2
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

if [[ "${SHORT_SFT}" == "0" ]]; then
    die "--short-sft is required; this script is the short SFT" \
        "convergence verification, not a serving benchmark"
fi
if [[ "${EVAL}" == "0" && -n "${BASELINE}" ]]; then
    die "--baseline requires --eval"
fi
if [[ "${EVAL}" == "1" && -z "${BASELINE}" ]]; then
    BASELINE="official"
fi
if [[ -n "${BASELINE}" && "${BASELINE}" != "official" ]]; then
    die "unknown baseline '${BASELINE}'; expected 'official'"
fi
if [[ -z "${REPORT}" ]]; then
    die "--report must not be empty"
fi
if [[ -z "${JSON}" ]]; then
    [[ "${REPORT}" == *.md ]] \
        || die "--report must end with .md when --json is omitted"
    JSON="${REPORT%.md}.json"
fi

if [[ -n "${STEPS}" && ! "${STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--steps must be a positive integer, got '${STEPS}'"
fi
if [[ -n "${BATCH_SIZE}" && ! "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    die "--batch-size must be a positive integer, got '${BATCH_SIZE}'"
fi
if [[ -n "${LAYERS}" && ! "${LAYERS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--layers must be a positive integer, got '${LAYERS}'"
fi
if [[ -n "${WINDOW}" && ! "${WINDOW}" =~ ^[1-9][0-9]*$ ]]; then
    die "--window must be a positive integer, got '${WINDOW}'"
fi
if [[ -n "${SEED}" && ! "${SEED}" =~ ^[0-9]+$ ]]; then
    die "--seed must be a non-negative integer, got '${SEED}'"
fi
if [[ -n "${EVAL_SAMPLES}" && ! "${EVAL_SAMPLES}" =~ ^[1-9][0-9]*$ ]]; then
    die "--eval-samples must be a positive integer, got '${EVAL_SAMPLES}'"
fi
if [[ -n "${HELD_OUT_SAMPLES}" ]] \
    && ! "${HELD_OUT_SAMPLES}" =~ ^[1-9][0-9]*$; then
    die "--held-out-samples must be a positive integer, got " \
        "'${HELD_OUT_SAMPLES}'"
fi
if [[ -n "${EVAL_OFFSET}" && ! "${EVAL_OFFSET}" =~ ^[0-9]+$ ]]; then
    die "--eval-offset must be a non-negative integer, got '${EVAL_OFFSET}'"
fi
if [[ -n "${HELD_OUT_OFFSET}" && ! "${HELD_OUT_OFFSET}" =~ ^[0-9]+$ ]]; then
    die "--held-out-offset must be a non-negative integer, got " \
        "'${HELD_OUT_OFFSET}'"
fi
if [[ -n "${NUM_STEPS}" && ! "${NUM_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--num-steps must be a positive integer, got '${NUM_STEPS}'"
fi
if [[ -n "${ATOL}" ]] && ! awk -v value="${ATOL}" \
    'BEGIN { exit !(value ~ /^[0-9]+([.][0-9]+)?$/ && value >= 0) }'; then
    die "--atol must be a non-negative number, got '${ATOL}'"
fi
if [[ -n "${MIN_RELATIVE_DROP}" ]] && ! awk -v value="${MIN_RELATIVE_DROP}" \
    'BEGIN { exit !(value ~ /^[0-9]+([.][0-9]+)?$/ && value <= 1) }'; then
    die "--min-relative-drop must be a number in [0, 1], got " \
        "'${MIN_RELATIVE_DROP}'"
fi

cd "${REPO_ROOT}"

ARGS=(
    --config configs/sft/lingbot_vla_v2_6b_smoke.yaml
    --report "${REPORT}"
    --json "${JSON}"
)
if [[ -n "${STEPS}" ]]; then
    ARGS+=(--steps "${STEPS}")
fi
if [[ -n "${BATCH_SIZE}" ]]; then
    ARGS+=(--batch-size "${BATCH_SIZE}")
fi
if [[ -n "${LAYERS}" ]]; then
    ARGS+=(--layers "${LAYERS}")
fi
if [[ -n "${WINDOW}" ]]; then
    ARGS+=(--window "${WINDOW}")
fi
if [[ -n "${MIN_RELATIVE_DROP}" ]]; then
    ARGS+=(--min-relative-drop "${MIN_RELATIVE_DROP}")
fi
if [[ -n "${SEED}" ]]; then
    ARGS+=(--seed "${SEED}")
fi
if [[ "${EVAL}" == "1" ]]; then
    ARGS+=(--eval --baseline "${BASELINE}")
fi
if [[ -n "${EVAL_SAMPLES}" ]]; then
    ARGS+=(--eval-samples "${EVAL_SAMPLES}")
fi
if [[ -n "${EVAL_OFFSET}" ]]; then
    ARGS+=(--eval-offset "${EVAL_OFFSET}")
fi
if [[ -n "${HELD_OUT_SAMPLES}" ]]; then
    ARGS+=(--held-out-samples "${HELD_OUT_SAMPLES}")
fi
if [[ -n "${HELD_OUT_OFFSET}" ]]; then
    ARGS+=(--held-out-offset "${HELD_OUT_OFFSET}")
fi
if [[ -n "${NUM_STEPS}" ]]; then
    ARGS+=(--num-steps "${NUM_STEPS}")
fi
if [[ -n "${ATOL}" ]]; then
    ARGS+=(--atol "${ATOL}")
fi

echo "running short SFT convergence:" \
    "${PYTHON} tools/sft/convergence.py ${ARGS[*]}"
if ! "${PYTHON}" tools/sft/convergence.py "${ARGS[@]}"; then
    echo "VERIFICATION FAIL: short SFT convergence" >&2
    exit 1
fi

echo "VERIFICATION PASS: short SFT convergence"
echo "report: ${REPORT}"
echo "curve: ${JSON}"
