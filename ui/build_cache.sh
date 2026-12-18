#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLI_BIN="${ROOT_DIR}/build/dynamic_engram_cli"

if [[ -z "${MODEL_DIR:-}" && -z "${MODEL_GGUF:-}" ]]; then
  if [[ -f "${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf" ]]; then
    MODEL_DIR="${ROOT_DIR}/models"
    MODEL_GGUF="${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
  elif [[ -f "${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf" ]]; then
    MODEL_DIR="${ROOT_DIR}/models"
    MODEL_GGUF="${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
  elif [[ -f "${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ]]; then
    MODEL_DIR="${ROOT_DIR}/models"
    MODEL_GGUF="${ROOT_DIR}/models/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
  fi
fi
MODEL_DIR="${MODEL_DIR:-${HOME}/modele/Qwen4-35B-A3B}"
if [[ -z "${MODEL_GGUF:-}" ]]; then
  if [[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf" ]]; then
    MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
  elif [[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf" ]]; then
    MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
  elif [[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ]]; then
    MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
  else
    MODEL_GGUF="${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
  fi
fi
if [[ -z "${ENGRAM_FILE:-}" ]]; then
  if [[ -f "${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" ]]; then
    ENGRAM_FILE="${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
  elif [[ -f "${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf" ]]; then
    ENGRAM_FILE="${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf"
  else
    ENGRAM_FILE="${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
  fi
fi
CACHE_FILE="${CACHE_FILE:-${MODEL_GGUF}.tiered_v2.n100cache}"
THREADS="${THREADS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
FORCE=0

for arg in "$@"; do
  case "${arg}" in
    --force) FORCE=1 ;;
    -h|--help)
      echo "Usage: [MODEL_DIR=/path/to/Qwen4-35B-A3B] $0 [--force]"
      echo "Builds the one-time ~10 GB SmoothQuant+FWHT tiered v2 .n100cache file."
      exit 0
      ;;
  esac
done

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "ERROR: ${CLI_BIN} not found. Run ./ui/setup_and_build.sh first." >&2
  exit 1
fi

for req in "${MODEL_GGUF}" "${ENGRAM_FILE}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Missing required file: ${req}" >&2
    echo >&2
    echo "Expected folder layout under MODEL_DIR (${MODEL_DIR}):" >&2
    echo "  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (~23 GB)" >&2
    echo "  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file              (~21 GB)" >&2
    echo >&2
    echo "Override paths with MODEL_DIR, or MODEL_GGUF / ENGRAM_FILE / CACHE_FILE." >&2
    exit 1
  fi
done

if [[ -f "${CACHE_FILE}" && ${FORCE} -eq 0 ]]; then
  echo "[OK] Cache file already exists: ${CACHE_FILE}"
  echo "Pass --force to rebuild it, or start chatting with: ./ui/start_engram_cli.sh"
  exit 0
fi

OUT_DIR="$(dirname "${CACHE_FILE}")"
if [[ "$(uname -s)" == "Darwin" ]]; then
  AVAIL_GB="$(df -g "${OUT_DIR}" | awk 'NR==2 {print $4}')"
else
  AVAIL_GB="$(df -BG --output=avail "${OUT_DIR}" | tail -n1 | tr -dc '0-9')"
fi
if [[ -n "${AVAIL_GB}" && ${AVAIL_GB} -lt 11 ]]; then
  echo "WARNING: Only ${AVAIL_GB} GB free in ${OUT_DIR}. Building the tiered v2 cache needs ~10 GB." >&2
fi

echo "Building tiered v2 cache (one-time, ~10 GB output, this takes a few minutes on N100)..."
echo "  Model : ${MODEL_GGUF}"
echo "  Engram: ${ENGRAM_FILE}"
echo "  Output: ${CACHE_FILE}"
echo

exec "${CLI_BIN}" \
  "${MODEL_GGUF}" \
  --engram "${ENGRAM_FILE}" \
  --cache "${CACHE_FILE}" \
  --build-cache \
  --threads "${THREADS}"
