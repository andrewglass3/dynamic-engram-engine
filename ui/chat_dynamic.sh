#!/usr/bin/env bash
set -euo pipefail

export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

exec "${ROOT_DIR}/build/dynamic_engram_cli" \
  ~/modele/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --engram ~/modele/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --cache ~/modele/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache \
  --threads 3 \
  --max-seq 16384 \
  --moe-top-p 1.00 \
  --temp 0.45 \
  --repeat-penalty 1.05 \
  --presence-penalty 0.0 \
  --gen 2048 \
  --system "You are a helpful, concise assistant. Reply in the same language as the user. For brief or keyword questions, give the direct answer or value first, then ask follow-up questions at the end if needed." \
  "$@"
