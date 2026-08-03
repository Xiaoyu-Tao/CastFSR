#!/usr/bin/env bash
set -euo pipefail

_CASTFSR_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_CASTFSR_TMP_ROOT="${TMPDIR:-/tmp}"

export CASTFSR_PROJECT_ROOT="${CASTFSR_PROJECT_ROOT:-${_CASTFSR_SCRIPT_DIR}}"
export CASTFSR_RUNTIME_ROOT="${CASTFSR_RUNTIME_ROOT:-${_CASTFSR_TMP_ROOT}/castfsr-runtime}"
export CASTFSR_CHECKPOINT_ROOT="${CASTFSR_CHECKPOINT_ROOT:-${_CASTFSR_TMP_ROOT}/castfsr-checkpoints}"
export CASTFSR_LOG_ROOT="${CASTFSR_LOG_ROOT:-${_CASTFSR_TMP_ROOT}/castfsr-logs}"
export PROJECT_ROOT="$CASTFSR_PROJECT_ROOT"

if [[ ! -d "$CASTFSR_PROJECT_ROOT" ]]; then
  echo "Missing workspace: $CASTFSR_PROJECT_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi

mkdir -p "$CASTFSR_RUNTIME_ROOT" "$CASTFSR_CHECKPOINT_ROOT" "$CASTFSR_LOG_ROOT"
export PYTHONPATH="$CASTFSR_PROJECT_ROOT/verl:$CASTFSR_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$CASTFSR_PROJECT_ROOT"

echo "CastFSR workspace: $CASTFSR_PROJECT_ROOT"
echo "Runtime root: $CASTFSR_RUNTIME_ROOT"
echo "Checkpoint output root: $CASTFSR_CHECKPOINT_ROOT"
