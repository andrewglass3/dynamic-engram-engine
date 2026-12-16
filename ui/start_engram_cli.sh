#!/usr/bin/env bash
set -euo pipefail

mkdir -p "${HOME}/engrams/inbox"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/chat_dynamic.sh" \
  --user-engram-dir "${HOME}/engrams" \
  --ue-inject-chunks 2 \
  --ue-chunk-toks 180 \
  --ue-max-ctx 420 \
  --ue-think-budget 48 \
  --chat "$@"
