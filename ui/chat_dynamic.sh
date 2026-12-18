#!/usr/bin/env bash
set -euo pipefail

export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_PLACES="${OMP_PLACES:-cores}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

has_think_opt=0
has_temp=0
has_rp=0
has_pres=0
MODEL_CHOICE_FLAG=""
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      if [[ $# -lt 2 ]]; then
        echo "Error: --model requires a value (uncensored, uncensored-q8, official, or a .gguf path)" >&2
        exit 1
      fi
      MODEL_CHOICE_FLAG="$2"
      shift 2
      ;;
    --think-budget) has_think_opt=1; FORWARD_ARGS+=("$1"); shift ;;
    --temp) has_temp=1; FORWARD_ARGS+=("$1"); shift ;;
    --repeat-penalty) has_rp=1; FORWARD_ARGS+=("$1"); shift ;;
    --presence-penalty) has_pres=1; FORWARD_ARGS+=("$1"); shift ;;
    *) FORWARD_ARGS+=("$1"); shift ;;
  esac
done

SAMPLING_ARGS=()
if [[ ${has_think_opt} -eq 1 ]]; then
  [[ ${has_temp} -eq 0 ]] && SAMPLING_ARGS+=(--temp 0.45)
  [[ ${has_rp} -eq 0 ]]   && SAMPLING_ARGS+=(--repeat-penalty 1.05)
  [[ ${has_pres} -eq 0 ]] && SAMPLING_ARGS+=(--presence-penalty 0.0)
else
  SAMPLING_ARGS+=(--no-think)
  [[ ${has_temp} -eq 0 ]] && SAMPLING_ARGS+=(--temp 0.25)
  [[ ${has_rp} -eq 0 ]]   && SAMPLING_ARGS+=(--repeat-penalty 1.05)
  [[ ${has_pres} -eq 0 ]] && SAMPLING_ARGS+=(--presence-penalty 0.0)
fi

if [[ -z "${MODEL_DIR:-}" ]]; then
  if [[ -d "${ROOT_DIR}/models/gguf" ]] && compgen -G "${ROOT_DIR}/models/gguf/*.gguf" >/dev/null 2>&1; then
    MODEL_DIR="${ROOT_DIR}/models"
  else
    MODEL_DIR="${HOME}/modele/Qwen4-35B-A3B"
  fi
fi

if [[ -n "${MODEL_CHOICE_FLAG}" ]]; then
  case "${MODEL_CHOICE_FLAG}" in
    uncensored)
      MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
      ;;
    uncensored-q8)
      MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
      ;;
    official)
      if [[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ]]; then
        MODEL_GGUF="${MODEL_DIR}/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
      else
        MODEL_GGUF="${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
      fi
      ;;
    *)
      MODEL_GGUF="${MODEL_CHOICE_FLAG}"
      ;;
  esac
fi

if [[ -z "${MODEL_GGUF:-}" ]]; then
  FOUND_MODELS=()
  for dir in "${MODEL_DIR}/gguf" "${MODEL_DIR}/UD-Q4_K_M" "${MODEL_DIR}"; do
    [[ -d "${dir}" ]] || continue
    while IFS= read -r f; do
      [[ -n "${f}" ]] || continue
      # Skip non-first shards (*-00002-of-*.gguf, etc.), mmproj, LoRA, and engram files
      base="$(basename "${f}")"
      [[ "${base}" == *-0000[2-9]-of-*.gguf ]] && continue
      [[ "${base}" == mmproj-* ]] && continue
      [[ "${base}" == *LoRA* ]] && continue
      [[ "${base}" == *engram* ]] && continue
      FOUND_MODELS+=("${f}")
    done < <(find "${dir}" -maxdepth 1 -type f -name '*.gguf' 2>/dev/null | sort)
  done

  if [[ ${#FOUND_MODELS[@]} -gt 1 && -t 0 ]]; then
    echo "Multiple models found in ${MODEL_DIR}:"
    idx=1
    for m in "${FOUND_MODELS[@]}"; do
      tag=""
      [[ -f "${m}.tiered_v2.n100cache" ]] && tag=" [cached]"
      echo "  ${idx}) $(basename "${m}")${tag}"
      idx=$((idx + 1))
    done
    read -r -p "Select model [1-${#FOUND_MODELS[@]}] (default 1): " PICK
    PICK="${PICK:-1}"
    if ! [[ "${PICK}" =~ ^[0-9]+$ ]] || [[ "${PICK}" -lt 1 || "${PICK}" -gt ${#FOUND_MODELS[@]} ]]; then
      echo "Error: invalid selection '${PICK}'." >&2
      exit 1
    fi
    MODEL_GGUF="${FOUND_MODELS[$((PICK - 1))]}"
    echo
  elif [[ ${#FOUND_MODELS[@]} -ge 1 ]]; then
    MODEL_GGUF="${FOUND_MODELS[0]}"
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
CLI_BIN="${ROOT_DIR}/build/dynamic_engram_cli"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Error: ${CLI_BIN} not found. Run ./ui/setup_and_build.sh first." >&2
  exit 1
fi
for req in "${MODEL_GGUF}" "${ENGRAM_FILE}"; do
  if [[ ! -f "${req}" ]]; then
    echo "Error: missing required model file: ${req}" >&2
    echo "Set MODEL_DIR=/path/to/Qwen4-35B-A3B, or override MODEL_GGUF / ENGRAM_FILE / CACHE_FILE." >&2
    exit 1
  fi
done
if [[ ! -f "${CACHE_FILE}" ]]; then
  echo "Error: missing tiered v2 cache file: ${CACHE_FILE}" >&2
  echo "Build it once with: ./ui/build_cache.sh" >&2
  exit 1
fi

exec "${CLI_BIN}" \
  "${MODEL_GGUF}" \
  --engram "${ENGRAM_FILE}" \
  --cache "${CACHE_FILE}" \
  --threads 4 \
  --sam-only \
  --hot-experts 152 \
  --max-seq 16384 \
  --moe-top-p 1.00 \
  --gen 2048 \
  --system "You are a helpful, concise assistant. Reply directly in the same language as the user. Output only the final answer; never write internal reasoning, planning, or meta-commentary." \
  "${SAMPLING_ARGS[@]+"${SAMPLING_ARGS[@]}"}" \
  "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"
