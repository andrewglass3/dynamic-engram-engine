#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${HOME}/engrams"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/chat_dynamic.sh" \
  --user-engram-dir "${HOME}/engrams" \
  --ue-inject-chunks 3 \
  --ue-chunk-toks 280 \
  --ue-max-ctx 1024 \
  --ue-think-budget 48 \
  --chat "$@"
