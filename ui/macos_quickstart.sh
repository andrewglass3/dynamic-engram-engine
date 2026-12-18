#!/usr/bin/env bash
set -euo pipefail
[[ -t 0 ]] && stty sane 2>/dev/null || true

# One-command macOS (Apple Silicon) setup, download, cache build, and launch script
# for dynamic-engram-engine (Qwen4-35B-A3B Uncensored + 20.5B Engram).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

UNCENSORED_REPO="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
OFFICIAL_REPO="unsloth/Qwen4-35B-A3B-GGUF"

MODEL_VARIANT=""
MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/models}"
AUTO_YES=0
WITH_PDF=0
REBUILD=0
LAUNCH_CHAT=1
THREADS_OVERRIDE=""
HOT_EXPERTS_OVERRIDE=""

usage() {
  cat <<EOF
Usage: $0 [options]

Automates macOS Apple Silicon setup:
  1. Checks Xcode CLT & Homebrew, installs cmake + libomp (and optional poppler/tesseract)
  2. Builds dynamic-engram-engine & runs smoke tests
  3. Downloads Qwen4-35B-A3B Uncensored AD-Q4_K_M + 20.5B Engram (~60 GB) into:
       ${ROOT_DIR}/models/gguf/
       ${ROOT_DIR}/models/engram/
  4. Builds the one-time tiered v2 cache (~10 GB)
  5. Launches interactive chat auto-tuned for your Mac's P-cores & unified memory

Options:
  --model-dir <path>    Base models directory (default: ${MODEL_DIR})
  --model <variant>     Model variant:
                          'uncensored'    (default, AtomicChat AD-Q4_K_M, ~38.6 GB)
                          'uncensored-q8' (AtomicChat Q8_0, ~60 GB)
                          'official'      (unsloth UD-Q4_K_M, ~33 GB)
  --threads <N>         Override thread count (default: auto P-cores, up to 8)
  --hot-experts <N>     Override pinned RAM experts (default: 256 on >=32GB RAM, else 152)
  --with-pdf            Also install poppler + tesseract via Homebrew for PDF/OCR ingest
  --rebuild             Force clean CMake rebuild even if binaries already exist
  --no-chat             Stop after building the cache (do not launch interactive chat)
  -y, --yes             Skip interactive download confirmation prompt
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)    MODEL_DIR="$2"; shift 2 ;;
    --model)        MODEL_VARIANT="$2"; shift 2 ;;
    --threads)      THREADS_OVERRIDE="$2"; shift 2 ;;
    --hot-experts)  HOT_EXPERTS_OVERRIDE="$2"; shift 2 ;;
    --with-pdf)     WITH_PDF=1; shift ;;
    --rebuild)      REBUILD=1; shift ;;
    --no-chat)      LAUNCH_CHAT=0; shift ;;
    -y|--yes)       AUTO_YES=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL_VARIANT}" ]]; then
  if [[ ${AUTO_YES} -eq 0 && -t 0 ]]; then
    echo "Select which Qwen4-35B-A3B model to set up / run:"
    echo "  1) Uncensored AD-Q4_K_M  (~38.6 GB GGUF — recommended, fast & balanced) [default]"
    echo "  2) Uncensored Q8_0       (~60.0 GB GGUF — highest dense-layer precision)"
    echo "  3) Official UD-Q4_K_M    (~33.0 GB GGUF — unsloth original)"
    read -r -p "Choose [1-3] (default 1): " MODEL_CHOICE
    case "${MODEL_CHOICE:-1}" in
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
    MODEL_VARIANT="uncensored"
  fi
fi

case "${MODEL_VARIANT}" in
  uncensored)
    GGUF_HF_REPO="${UNCENSORED_REPO}"
    GGUF_REMOTE_P1="Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
    GGUF_REMOTE_P2="Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf"
    GGUF_LOCAL_P1="Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
    GGUF_LOCAL_P2="Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf"
    DOWNLOAD_GB_EST="~60 GB"
    NEEDED_FREE_GB=72
    ;;
  uncensored-q8)
    GGUF_HF_REPO="${UNCENSORED_REPO}"
    GGUF_REMOTE_P1="Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
    GGUF_REMOTE_P2="Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf"
    GGUF_LOCAL_P1="Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf"
    GGUF_LOCAL_P2="Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf"
    DOWNLOAD_GB_EST="~82 GB"
    NEEDED_FREE_GB=95
    ;;
  official)
    GGUF_HF_REPO="${OFFICIAL_REPO}"
    GGUF_REMOTE_P1="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    GGUF_REMOTE_P2="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    GGUF_LOCAL_P1="Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    GGUF_LOCAL_P2="Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    DOWNLOAD_GB_EST="~53 GB"
    NEEDED_FREE_GB=65
    ;;
  *)
    echo "ERROR: Unknown --model variant '${MODEL_VARIANT}'. Expected 'uncensored', 'uncensored-q8', or 'official'." >&2
    exit 1
    ;;
esac

GGUF_DIR="${MODEL_DIR}/gguf"
ENGRAM_DIR="${MODEL_DIR}/engram"

# ----------------------------------------------------------------------------
# 1. Platform & hardware detection
# ----------------------------------------------------------------------------
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "ERROR: This script is intended for Apple Silicon Macs (macOS arm64)." >&2
  echo "Detected: $(uname -s) $(uname -m)" >&2
  exit 1
fi

TOTAL_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
TOTAL_GB="$((TOTAL_BYTES / 1024 / 1024 / 1024))"
P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"

if [[ -n "${THREADS_OVERRIDE}" ]]; then
  THREADS="${THREADS_OVERRIDE}"
else
  # Use P-cores (clamped to 4..8) for best memory-bandwidth & thermal balance
  THREADS="${P_CORES}"
  [[ "${THREADS}" -lt 4 ]] && THREADS=4
  [[ "${THREADS}" -gt 8 ]] && THREADS=8
fi

if [[ -n "${HOT_EXPERTS_OVERRIDE}" ]]; then
  HOT_EXPERTS="${HOT_EXPERTS_OVERRIDE}"
elif [[ "${TOTAL_GB}" -ge 30 ]]; then
  HOT_EXPERTS=256
else
  HOT_EXPERTS=152
fi

echo "========================================================================"
echo " dynamic-engram-engine — macOS Apple Silicon Quickstart"
echo "========================================================================"
echo "  Chip        : ${CPU_BRAND}"
echo "  Unified RAM : ${TOTAL_GB} GB"
echo "  Model       : ${MODEL_VARIANT} (${GGUF_HF_REPO})"
echo "  Tuning      : --threads ${THREADS} --hot-experts ${HOT_EXPERTS}"
echo "  GGUF Dir    : ${GGUF_DIR}"
echo "  Engram Dir  : ${ENGRAM_DIR}"
echo

# ----------------------------------------------------------------------------
# 2. Prerequisites (Xcode CLT, license, Homebrew, cmake, libomp)
# ----------------------------------------------------------------------------
echo "[1/5] Checking build prerequisites..."
if ! xcode-select -p >/dev/null 2>&1; then
  echo "Xcode Command Line Tools not found. Launching Apple installer..."
  xcode-select --install || true
  echo "Follow the macOS prompt to install Xcode Command Line Tools."
  echo -n "Waiting for installation to complete"
  while ! xcode-select -p >/dev/null 2>&1; do
    sleep 5
    echo -n "."
  done
  echo " done!"
fi

# Accept Xcode license if full Xcode.app is active and license is not yet accepted
if xcodebuild -version >/dev/null 2>&1; then
  if ! xcodebuild -license check >/dev/null 2>&1; then
    echo "Accepting Xcode license (requires sudo password)..."
    sudo xcodebuild -license accept
  fi
fi

# Ensure Homebrew is on PATH if already installed, or install it automatically
if ! command -v brew >/dev/null 2>&1; then
  if [[ -x "/opt/homebrew/bin/brew" ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
  elif [[ -x "/usr/local/bin/brew" ]]; then
    eval "$(/usr/local/bin/brew shellenv)"
  else
    echo "Homebrew not found. Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    if [[ -x "/opt/homebrew/bin/brew" ]]; then
      eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [[ -x "/usr/local/bin/brew" ]]; then
      eval "$(/usr/local/bin/brew shellenv)"
    fi
  fi
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "ERROR: Homebrew installation did not expose 'brew' on PATH. Open a new terminal and re-run." >&2
  exit 1
fi

BREW_PKGS=()
command -v cmake >/dev/null 2>&1 || BREW_PKGS+=(cmake)
if [[ ! -d "/opt/homebrew/opt/libomp" && ! -d "/usr/local/opt/libomp" ]]; then
  BREW_PKGS+=(libomp)
fi
if [[ ${WITH_PDF} -eq 1 ]]; then
  command -v pdftotext >/dev/null 2>&1 || BREW_PKGS+=(poppler)
  command -v tesseract >/dev/null 2>&1 || BREW_PKGS+=(tesseract)
fi

if [[ ${#BREW_PKGS[@]} -gt 0 ]]; then
  echo "Installing Homebrew package(s): ${BREW_PKGS[*]}..."
  brew install "${BREW_PKGS[@]}"
else
  echo "[OK] Xcode CLT, cmake, and libomp are installed."
fi

# Ensure Hugging Face CLI (`hf`) is installed for fast parallel/Xet downloads (fallback: curl)
if ! command -v hf >/dev/null 2>&1 && [[ -x "${HOME}/.local/bin/hf" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi
if ! command -v hf >/dev/null 2>&1; then
  echo "Installing Hugging Face CLI (hf) for faster resumable downloads..."
  if curl -LsSf https://hf.co/cli/install.sh | bash -s; then
    [[ -x "${HOME}/.local/bin/hf" ]] && export PATH="${HOME}/.local/bin:${PATH}"
  else
    echo "WARNING: Failed to install hf CLI; will fall back to curl for downloads." >&2
  fi
fi
if command -v hf >/dev/null 2>&1; then
  echo "[OK] Hugging Face CLI (hf) is available."
fi
echo

# ----------------------------------------------------------------------------
# 3. Build & run smoke tests
# ----------------------------------------------------------------------------
echo "[2/5] Building dynamic-engram-engine..."
if [[ ${REBUILD} -eq 1 || ! -x "${ROOT_DIR}/build/dynamic_engram_cli" ]]; then
  [[ ${REBUILD} -eq 1 ]] && rm -rf "${ROOT_DIR}/build"
  "${ROOT_DIR}/ui/setup_and_build.sh"
else
  echo "[OK] Already built: ${ROOT_DIR}/build/dynamic_engram_cli (pass --rebuild to recompile)."
fi
echo

# ----------------------------------------------------------------------------
# 4. Download model & Engram files if missing
# ----------------------------------------------------------------------------
echo "[3/5] Checking Qwen4-35B-A3B model & Engram files..."
PART1="${GGUF_DIR}/${GGUF_LOCAL_P1}"
PART2="${GGUF_DIR}/${GGUF_LOCAL_P2}"
ENGRAM_GGUF="${ENGRAM_DIR}/Qwen4-35B-A3B-engram-Q8_0.gguf"
ENGRAM_ALT="${ENGRAM_DIR}/Qwen4-35B-A3B-engram-Q8_0.gguf_file"

# Format: "repo|remote_path|local_dest"
DOWNLOAD_ITEMS=()
[[ ! -f "${PART1}" ]] && DOWNLOAD_ITEMS+=("${GGUF_HF_REPO}|${GGUF_REMOTE_P1}|${PART1}")
[[ ! -f "${PART2}" ]] && DOWNLOAD_ITEMS+=("${GGUF_HF_REPO}|${GGUF_REMOTE_P2}|${PART2}")
if [[ ! -f "${ENGRAM_GGUF}" && ! -f "${ENGRAM_ALT}" ]]; then
  DOWNLOAD_ITEMS+=("${OFFICIAL_REPO}|engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file|${ENGRAM_ALT}")
fi

if [[ ${#DOWNLOAD_ITEMS[@]} -gt 0 ]]; then
  mkdir -p "${GGUF_DIR}" "${ENGRAM_DIR}"
  AVAIL_GB="$(df -g "${MODEL_DIR}" | awk 'NR==2 {print $4}')"
  echo "The following file(s) will be downloaded from Hugging Face:"
  for item in "${DOWNLOAD_ITEMS[@]}"; do
    IFS='|' read -r repo rpath ldst <<< "${item}"
    echo "  - ${repo} : ${rpath}"
    echo "      -> ${ldst}"
  done
  echo "Full download is ${DOWNLOAD_GB_EST} (plus ~10 GB for the cache). Free space: ${AVAIL_GB} GB."
  if [[ -n "${AVAIL_GB}" && "${AVAIL_GB}" -lt ${NEEDED_FREE_GB} ]]; then
    echo "WARNING: Less than ${NEEDED_FREE_GB} GB free in ${MODEL_DIR}." >&2
  fi
  if [[ ${AUTO_YES} -eq 0 ]]; then
    read -r -p "Proceed with download? [y/N] " REPLY
    if [[ ! "${REPLY}" =~ ^[Yy]$ ]]; then
      echo "Aborted. Place the files in ${GGUF_DIR} and ${ENGRAM_DIR}, then re-run."
      exit 0
    fi
  fi

  download_item() {
    local repo="$1"
    local rpath="$2"
    local dst="$3"
    local url="https://huggingface.co/${repo}/resolve/main/${rpath}"
    echo
    echo "Downloading ${rpath} from ${repo}..."
    if command -v hf >/dev/null 2>&1; then
      local tmp_dl_dir
      tmp_dl_dir="$(dirname "${dst}")"
      if [[ "${rpath}" == */* ]]; then
        hf download "${repo}" "${rpath}" --local-dir "${MODEL_DIR}"
        if [[ "${MODEL_DIR}/${rpath}" != "${dst}" && -f "${MODEL_DIR}/${rpath}" ]]; then
          mv "${MODEL_DIR}/${rpath}" "${dst}"
        fi
      else
        hf download "${repo}" "${rpath}" --local-dir "${tmp_dl_dir}"
      fi
    else
      curl -fL -C - --progress-bar -o "${dst}" "${url}"
    fi
  }

  for item in "${DOWNLOAD_ITEMS[@]}"; do
    IFS='|' read -r repo rpath ldst <<< "${item}"
    download_item "${repo}" "${rpath}" "${ldst}"
  done
else
  echo "[OK] All required model & Engram files are present."
fi

if [[ -f "${ENGRAM_GGUF}" ]]; then
  ENGRAM_FILE="${ENGRAM_GGUF}"
else
  ENGRAM_FILE="${ENGRAM_ALT}"
fi
echo

# ----------------------------------------------------------------------------
# 5. Build one-time tiered v2 cache
# ----------------------------------------------------------------------------
echo "[4/5] Building tiered v2 cache (skipped if already present)..."
export MODEL_DIR
export MODEL_GGUF="${PART1}"
export ENGRAM_FILE
"${ROOT_DIR}/ui/build_cache.sh"
echo

# ----------------------------------------------------------------------------
# 6. Launch interactive chat
# ----------------------------------------------------------------------------
if [[ ${LAUNCH_CHAT} -eq 0 ]]; then
  echo "[5/5] Setup complete! Launch chat anytime with:"
  echo "  MODEL_GGUF=\"${MODEL_GGUF}\" ENGRAM_FILE=\"${ENGRAM_FILE}\" ./ui/chat_dynamic.sh --no-igpu --threads ${THREADS} --hot-experts ${HOT_EXPERTS} --chat"
  exit 0
fi

echo "[5/5] Launching interactive chat (--threads ${THREADS} --hot-experts ${HOT_EXPERTS})..."
exec "${ROOT_DIR}/ui/chat_dynamic.sh" \
  --no-igpu \
  --threads "${THREADS}" \
  --hot-experts "${HOT_EXPERTS}" \
  --chat
