#!/usr/bin/env bash
set -euo pipefail

# Launch dynamic-engram-engine as a local OpenAI-compatible HTTP API server
# for VS Code extensions (Continue, Cline, Roo Code, etc.).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b}"
EXTRA_ARGS=()

# Auto-tune threads & hot experts on Apple Silicon Macs unless overridden
if [[ "$(uname -s)" == "Darwin" ]]; then
  TOTAL_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  TOTAL_GB="$((TOTAL_BYTES / 1024 / 1024 / 1024))"
  P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  THREADS="${P_CORES}"
  [[ "${THREADS}" -lt 4 ]] && THREADS=4
  [[ "${THREADS}" -gt 8 ]] && THREADS=8
  if [[ "${TOTAL_GB}" -ge 30 ]]; then
    HOT_EXPERTS=256
  else
    HOT_EXPERTS=152
  fi
  EXTRA_ARGS+=(--no-igpu --threads "${THREADS}" --hot-experts "${HOT_EXPERTS}")
fi

exec "${SCRIPT_DIR}/chat_dynamic.sh" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
  --serve \
  --host "${HOST}" \
  --port "${PORT}" \
  --model-name "${MODEL_NAME}" \
  "$@"
