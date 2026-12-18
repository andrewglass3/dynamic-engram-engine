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
for arg in "$@"; do
  case "${arg}" in
    --think-budget) has_think_opt=1 ;;
    --temp) has_temp=1 ;;
    --repeat-penalty) has_rp=1 ;;
    --presence-penalty) has_pres=1 ;;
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

exec "${ROOT_DIR}/build/dynamic_engram_cli" \
  ~/modele/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --engram ~/modele/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --cache ~/modele/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache \
  --threads 4 \
  --sam-only \
  --hot-experts 152 \
  --max-seq 16384 \
  --moe-top-p 1.00 \
  --gen 2048 \
  --system "You are a helpful, concise assistant. Reply directly in the same language as the user. Output only the final answer; never write internal reasoning, planning, or meta-commentary." \
  "${SAMPLING_ARGS[@]}" \
  "$@"
