#!/usr/bin/env bash
set -euo pipefail
[[ -t 0 ]] && stty sane 2>/dev/null || true

# Unified interactive launcher for dynamic-engram-engine.
# Handles setup, model selection/download, cache build, and lets you choose:
#   1) Terminal chat only
#   2) VS Code OpenAI API server only
#   3) Both (loads the model ONCE in RAM, shared by terminal chat + VS Code)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_VARIANT=""
RUN_MODE=""
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b}"
THREADS_OVERRIDE=""
HOT_EXPERTS_OVERRIDE=""
WITH_PDF=0
REBUILD=0
AUTO_YES=0

usage() {
  cat <<EOF
Usage: $0 [options]

Unified launcher for dynamic-engram-engine:
  - Selects model variant (and handles setup / download / cache build)
  - Lets you choose Terminal chat, VS Code API server, or Both (1 shared model in RAM)

Options:
  --model <variant>     'uncensored' (AD-Q4_K_M), 'uncensored-q8' (Q8_0), or 'official' (UD-Q4_K_M)
  --mode <mode>         'chat' (terminal only), 'vscode' (API server only), or 'both' (shared)
  --host <addr>         API server bind address (default: ${HOST})
  --port <N>            API server port (default: ${PORT})
  --model-name <id>     Model ID advertised to VS Code (default: ${MODEL_NAME})
  --model-dir <path>    Base models directory (default: ${MODEL_DIR})
  --threads <N>         Override CPU thread count
  --hot-experts <N>     Override pinned RAM experts
  --with-pdf            Install poppler + tesseract (macOS) for PDF/OCR ingest
  --rebuild             Force clean CMake rebuild
  -y, --yes             Skip download confirmation prompt
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)        MODEL_VARIANT="$2"; shift 2 ;;
    --mode)         RUN_MODE="$2"; shift 2 ;;
    --host)         HOST="$2"; shift 2 ;;
    --port)         PORT="$2"; shift 2 ;;
    --model-name)   MODEL_NAME="$2"; shift 2 ;;
    --model-dir)    MODEL_DIR="$2"; shift 2 ;;
    --threads)      THREADS_OVERRIDE="$2"; shift 2 ;;
    --hot-experts)  HOT_EXPERTS_OVERRIDE="$2"; shift 2 ;;
    --with-pdf)     WITH_PDF=1; shift ;;
    --rebuild)      REBUILD=1; shift ;;
    -y|--yes)       AUTO_YES=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# ----------------------------------------------------------------------------
# 1. Model selection (highlights already-downloaded models)
# ----------------------------------------------------------------------------
has_uncensored=0
has_uncensored_q8=0
has_official=0
[[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf" ]] && has_uncensored=1
[[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf" ]] && has_uncensored_q8=1
if [[ -f "${MODEL_DIR}/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" || \
      -f "${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ]]; then
  has_official=1
fi

DEFAULT_CHOICE=1
if [[ ${has_uncensored} -eq 1 ]]; then
  DEFAULT_CHOICE=1
elif [[ ${has_official} -eq 1 ]]; then
  DEFAULT_CHOICE=3
elif [[ ${has_uncensored_q8} -eq 1 ]]; then
  DEFAULT_CHOICE=2
fi

if [[ -z "${MODEL_VARIANT}" ]]; then
  if [[ -t 0 ]]; then
    t1=""; [[ ${has_uncensored} -eq 1 ]] && t1=" [installed]"
    t2=""; [[ ${has_uncensored_q8} -eq 1 ]] && t2=" [installed]"
    t3=""; [[ ${has_official} -eq 1 ]] && t3=" [installed]"
    echo "========================================================================"
    echo " dynamic-engram-engine — Start AI"
    echo "========================================================================"
    echo "Select which Qwen4-35B-A3B model to use:"
    echo "  1) Uncensored AD-Q4_K_M  (~38.6 GB — recommended, fast & balanced)${t1}"
    echo "  2) Uncensored Q8_0       (~60.0 GB — highest precision, slower)${t2}"
    echo "  3) Official UD-Q4_K_M    (~33.0 GB — unsloth original)${t3}"
    read -r -p "Choose model [1-3] (default ${DEFAULT_CHOICE}): " MODEL_CHOICE
    case "${MODEL_CHOICE:-${DEFAULT_CHOICE}}" in
      1) MODEL_VARIANT="uncensored" ;;
      2) MODEL_VARIANT="uncensored-q8" ;;
      3) MODEL_VARIANT="official" ;;
      *)
        echo "ERROR: Invalid choice '${MODEL_CHOICE}'." >&2
        exit 1
        ;;
    esac
    echo
  else
    case "${DEFAULT_CHOICE}" in
      1) MODEL_VARIANT="uncensored" ;;
      2) MODEL_VARIANT="uncensored-q8" ;;
      3) MODEL_VARIANT="official" ;;
    esac
  fi
fi

# ----------------------------------------------------------------------------
# 2. Mode decision gate: Terminal only vs VS Code only vs Both (shared RAM)
# ----------------------------------------------------------------------------
if [[ -z "${RUN_MODE}" ]]; then
  if [[ -t 0 ]]; then
    echo "How would you like to run ${MODEL_VARIANT}?"
    echo "  1) Terminal chat only                (full CLI with /ingest, /remember, /engrams) [default]"
    echo "  2) VS Code API server only           (http://${HOST}:${PORT}/v1 for Continue / Cline / Roo Code)"
    echo "  3) Both: Terminal chat + VS Code API (loads model ONCE in RAM, shared by both)"
    read -r -p "Choose mode [1-3] (default 1): " MODE_CHOICE
    case "${MODE_CHOICE:-1}" in
      1) RUN_MODE="chat" ;;
      2) RUN_MODE="vscode" ;;
      3) RUN_MODE="both" ;;
      *)
        echo "ERROR: Invalid mode '${MODE_CHOICE}'." >&2
        exit 1
        ;;
    esac
    echo
  else
    RUN_MODE="chat"
  fi
fi

case "${RUN_MODE}" in
  chat|vscode|both) ;;
  *)
    echo "ERROR: Unknown --mode '${RUN_MODE}'. Expected 'chat', 'vscode', or 'both'." >&2
    exit 1
    ;;
esac

# ----------------------------------------------------------------------------
# 3. Setup, build, download, and cache preparation
# ----------------------------------------------------------------------------
TUNE_ARGS=()
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  QS_ARGS=(--model "${MODEL_VARIANT}" --model-dir "${MODEL_DIR}" --no-chat)
  [[ -n "${THREADS_OVERRIDE}" ]] && QS_ARGS+=(--threads "${THREADS_OVERRIDE}")
  [[ -n "${HOT_EXPERTS_OVERRIDE}" ]] && QS_ARGS+=(--hot-experts "${HOT_EXPERTS_OVERRIDE}")
  [[ ${WITH_PDF} -eq 1 ]] && QS_ARGS+=(--with-pdf)
  [[ ${REBUILD} -eq 1 ]] && QS_ARGS+=(--rebuild)
  [[ ${AUTO_YES} -eq 1 ]] && QS_ARGS+=(-y)

  "${ROOT_DIR}/ui/macos_quickstart.sh" "${QS_ARGS[@]}"

  TOTAL_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  TOTAL_GB="$((TOTAL_BYTES / 1024 / 1024 / 1024))"
  P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  THREADS="${THREADS_OVERRIDE:-${P_CORES}}"
  [[ "${THREADS}" -lt 4 ]] && THREADS=4
  [[ "${THREADS}" -gt 8 ]] && THREADS=8
  if [[ -n "${HOT_EXPERTS_OVERRIDE}" ]]; then
    HOT_EXPERTS="${HOT_EXPERTS_OVERRIDE}"
  elif [[ "${TOTAL_GB}" -ge 30 ]]; then
    HOT_EXPERTS=256
  else
    HOT_EXPERTS=152
  fi
  TUNE_ARGS+=(--no-igpu --threads "${THREADS}" --hot-experts "${HOT_EXPERTS}")
else
  if [[ ${REBUILD} -eq 1 || ! -x "${ROOT_DIR}/build/dynamic_engram_cli" ]]; then
    [[ ${REBUILD} -eq 1 ]] && rm -rf "${ROOT_DIR}/build"
    "${ROOT_DIR}/ui/setup_and_build.sh"
  fi
  export MODEL_DIR
  "${ROOT_DIR}/ui/build_cache.sh"
  [[ -n "${THREADS_OVERRIDE}" ]] && TUNE_ARGS+=(--threads "${THREADS_OVERRIDE}")
  [[ -n "${HOT_EXPERTS_OVERRIDE}" ]] && TUNE_ARGS+=(--hot-experts "${HOT_EXPERTS_OVERRIDE}")
fi

export MODEL_DIR

# ----------------------------------------------------------------------------
# 4. Launch selected mode
# ----------------------------------------------------------------------------
if [[ "${RUN_MODE}" == "chat" ]]; then
  echo "Launching terminal chat (${MODEL_VARIANT})..."
  exec "${ROOT_DIR}/ui/chat_dynamic.sh" \
    --model "${MODEL_VARIANT}" \
    "${TUNE_ARGS[@]+"${TUNE_ARGS[@]}"}" \
    --chat
fi

if [[ "${RUN_MODE}" == "vscode" ]]; then
  echo "Launching VS Code OpenAI API server (${MODEL_VARIANT}) on http://${HOST}:${PORT}/v1..."
  exec "${ROOT_DIR}/ui/serve_openai.sh" \
    --model "${MODEL_VARIANT}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-name "${MODEL_NAME}" \
    "${TUNE_ARGS[@]+"${TUNE_ARGS[@]}"}"
fi

# Mode 3: Both — start OpenAI API server in background (1 model in RAM) + attach terminal chat client
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 is required for shared Terminal + VS Code mode." >&2
  echo "Use --mode vscode or --mode chat instead." >&2
  exit 1
fi

SERVER_LOG="$(mktemp -t dee_openai_server.XXXXXX.log)"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo
    echo "Stopping shared OpenAI API server (PID ${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  rm -f "${SERVER_LOG}"
}
trap cleanup EXIT INT TERM

echo "Starting shared OpenAI API server (${MODEL_VARIANT}) in background..."
echo "  VS Code Base URL : http://${HOST}:${PORT}/v1"
echo "  Model ID         : ${MODEL_NAME}"
echo "  Server log       : ${SERVER_LOG}"
echo

"${ROOT_DIR}/ui/serve_openai.sh" \
  --model "${MODEL_VARIANT}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --model-name "${MODEL_NAME}" \
  "${TUNE_ARGS[@]+"${TUNE_ARGS[@]}"}" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

echo -n "Loading model into RAM"
READY=0
for _ in $(seq 1 300); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo " FAILED!"
    echo "Server exited unexpectedly. Log output:" >&2
    cat "${SERVER_LOG}" >&2
    exit 1
  fi
  if curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  echo -n "."
  sleep 1
done

if [[ ${READY} -ne 1 ]]; then
  echo " TIMEOUT!"
  echo "Server did not become ready within 300s. Log output:" >&2
  cat "${SERVER_LOG}" >&2
  exit 1
fi
echo " ready!"
echo

python3 -c '
import json
import sys
import urllib.error
import urllib.request

try:
    import readline  # noqa: F401
except Exception:
    pass

host, port, model_id = sys.argv[1], sys.argv[2], sys.argv[3]
base_url = f"http://{host}:{port}/v1"
chat_url = f"{base_url}/chat/completions"

print("========================================================================")
print(" Shared Mode Active — Terminal Chat + VS Code API Server (1 model in RAM)")
print("========================================================================")
print(f"  VS Code Base URL : {base_url}")
print(f"  VS Code Model ID : {model_id}")
print("  Commands         : /reset (clear history) | /status | /quit (stops server)")
print("========================================================================\n")

messages = [
    {
        "role": "system",
        "content": "You are a helpful, concise coding and general assistant. Reply directly in the same language as the user.",
    }
]

while True:
    try:
        user_input = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break

    if not user_input:
        continue
    if user_input in ("/quit", "/exit"):
        break
    if user_input == "/reset":
        messages = messages[:1]
        print("[Conversation history cleared]")
        continue
    if user_input == "/status":
        turns = (len(messages) - 1) // 2
        print(f"[Server: {base_url} | Model: {model_id} | Turns: {turns}]")
        continue

    messages.append({"role": "user", "content": user_input})
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "stream": True,
        "temperature": 0.25,
    }).encode("utf-8")

    req = urllib.request.Request(
        chat_url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )

    reply_chunks = []
    print()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                    delta = obj["choices"][0].get("delta", {})
                    piece = delta.get("content", "")
                    if piece:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                        reply_chunks.append(piece)
                except Exception:
                    continue
        print()
        messages.append({"role": "assistant", "content": "".join(reply_chunks)})
    except KeyboardInterrupt:
        print("\n[Generation interrupted]")
        if reply_chunks:
            messages.append({"role": "assistant", "content": "".join(reply_chunks)})
        else:
            messages.pop()
    except urllib.error.URLError as e:
        print(f"\n[Error connecting to server: {e}]")
        messages.pop()
' "${HOST}" "${PORT}" "${MODEL_NAME}"
