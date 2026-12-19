# macOS (Apple Silicon) Setup Guide

This guide walks through building and running **dynamic-engram-engine** natively on Apple Silicon Macs (M1 / M2 / M3 / M4), including recommended tuning for **MacBook Pro M1 Max** (32 GB / 64 GB unified memory).

The macOS port uses native **ARM64 NEON** (`vdotq_s32`, `vqtbl1q_u8`, hardware `fp16`), OpenMP (`libomp`), `F_NOCACHE` unbuffered NVMe I/O with a multi-threaded `pread` pool, and macOS Mach memory telemetry.

---

## One-Command Quickstart (Recommended)

After cloning the repo, run:

```bash
./ui/macos_quickstart.sh
```

This single script automatically:
1. Installs **Xcode Command Line Tools** (and accepts the Xcode license if full Xcode is active), installs **Homebrew** if missing, installs `cmake` + `libomp` via Homebrew, and installs the **Hugging Face CLI (`hf`)** for fast parallel/resumable downloads
2. Compiles `dynamic-engram-engine` and runs the smoke test suite
3. Downloads **Qwen4-35B-A3B Uncensored** (`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`, `AD-Q4_K_M`, ~38.6 GB) + the **20.5B Engram** (`unsloth/Qwen4-35B-A3B-GGUF`, `Q8_0`, ~21.8 GB) into this repo's `models/gguf/` and `models/engram/` folders (both gitignored for weights/caches; downloads are resumable)
4. Builds the one-time `~10 GB` tiered v2 cache
5. Launches interactive chat auto-tuned for your Mac (e.g., `--threads 8 --hot-experts 256` on a 32 GB / 64 GB **M1 Max**)

Useful flags:
```bash
# Download & run the higher-precision Q8_0 Uncensored model (~60 GB GGUF)
./ui/macos_quickstart.sh --model uncensored-q8

# Download the official unsloth UD-Q4_K_M model instead of Uncensored
./ui/macos_quickstart.sh --model official

# Store/use models in a different directory
./ui/macos_quickstart.sh --model-dir "/path/to/models"

# Setup + cache build only (don't launch chat yet), including PDF/OCR tools
./ui/macos_quickstart.sh --with-pdf --no-chat
```

If you prefer to run each step manually, follow the step-by-step instructions below.

---

## Requirements

- **Mac:** Apple Silicon (`arm64` — M1/M2/M3/M4 family)
- **RAM:** 16 GB minimum; **32 GB / 64 GB (e.g., M1 Max)** lets you pin all 256/256 experts in RAM for zero cold-NVMe stalls
- **Disk:** ~70 GB free SSD space (~38.6 GB Uncensored AD-Q4_K_M GGUF + ~21.8 GB Engram + ~10 GB one-time tiered v2 cache)
- **Tools:** Xcode Command Line Tools, Homebrew, `cmake`, `libomp`

---

## Step 1: Install Prerequisites

Install Xcode Command Line Tools (if not already installed):
```bash
xcode-select --install
```

Install `cmake` and `libomp` (OpenMP runtime for Apple Clang) via Homebrew:
```bash
brew install cmake libomp
```

*(Optional, only needed if you want to ingest `.pdf` documents or scanned PDFs into Dynamic User-Engrams):*
```bash
brew install poppler tesseract
```

---

## Step 2: Clone, Build & Run Smoke Tests

```bash
git clone <your-repo-url>
cd dynamic-engram-engine
git checkout port-to-mac-os-27   # skip if already on main
./ui/setup_and_build.sh
```

You should see:
- `[OK] Detected macOS (arm64).`
- `Found OpenMP: TRUE`
- All 4 targets compile with 0 errors/warnings
- `100% tests passed out of 1` (`dynamic_engram_smoke`)

---

## Step 3: Download the Qwen4-35B-A3B Model & Engram Files

Model weights are not committed to the repository (empty `models/gguf/` and `models/engram/` placeholder folders are included, and `.gguf` / `.n100cache` files are gitignored). Download:

1. **Base model (split 2-part Q4_K_M GGUF)** from `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (or `unsloth/Qwen4-35B-A3B-GGUF`):
   - `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf` (~24.5 GB)
   - `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf` (~14.1 GB)
2. **Static 20.5B Engram table** from `unsloth/Qwen4-35B-A3B-GGUF`:
   - `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` (~21.8 GB)

Place them in the repo's `models/` directory:
```text
dynamic-engram-engine/
└── models/
    ├── gguf/
    │   ├── Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf
    │   └── Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf
    └── engram/
        └── Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

> **Note on other Qwen4-35B-A3B GGUFs:** Supported quantizations are `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_1`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`. Avoid `IQ1_*`, `IQ2_*`, `IQ3_*`, `Q2_K`, and `Q3_K` (unsupported by the built-in dequantizer). You can override individual paths with `MODEL_GGUF` and `ENGRAM_FILE`.

---

## Step 4: Build the One-Time Tiered v2 Cache (~10 GB)

Point `MODEL_DIR` at your model folder and run `./ui/build_cache.sh`:

```bash
export MODEL_DIR="/path/to/Qwen4-35B-A3B-GGUF"
./ui/build_cache.sh
```

This runs 64-token SmoothQuant calibration and packs the `~10 GB` `.tiered_v2.n100cache` file next to the GGUF. On Apple Silicon this takes roughly **~1 minute**.

---

## Step 5: Run & Benchmark

### Quick single-prompt sanity test
```bash
./ui/chat_dynamic.sh --no-igpu --prompt "What is the capital of France? Answer in one sentence." --gen 48
```

### Interactive chat (without a document library)
```bash
./ui/chat_dynamic.sh --no-igpu --chat
```

### Interactive chat with a local User-Engram library (`~/engrams`)
```bash
./ui/start_engram_cli.sh --no-igpu
```

---

## Tuning Tips for MacBook Pro M1 Max (32 GB / 64 GB)

`ui/chat_dynamic.sh` defaults to `--threads 4` and `--hot-experts 152` (tuned for a 4-core / 16 GB Intel N100). On an **M1 Max** (8 performance cores + 400 GB/s unified memory bandwidth):

- **Use 8 performance threads:** `--threads 8`
- **Pin all 256/256 experts in RAM (32 GB+ Macs):** `--hot-experts 256` (~9.4 GiB total expert RAM → 100% hot-hit rate, 0 ms cold NVMe I/O!)

Example command for M1 Max:
```bash
export MODEL_DIR="/path/to/Qwen4-35B-A3B-GGUF"
./ui/chat_dynamic.sh --no-igpu --threads 8 --hot-experts 256 --chat
```

*(On 16 GB / 24 GB Macs, leave `--hot-experts 152` — the built-in `[MEM-GUARD]` automatically caps pinned experts based on macOS available memory to prevent swap.)*

---

## Troubleshooting

- **`Could NOT find OpenMP_CXX`:** Make sure Homebrew `libomp` is installed (`brew install libomp`) and re-run `rm -rf build && ./ui/setup_and_build.sh`.
- **`Missing required file` in `build_cache.sh`:** Verify both `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` exist under `MODEL_DIR`, or set `MODEL_GGUF` and `ENGRAM_FILE` directly.
- **`--no-igpu` flag:** The Vulkan DP4A prefill backend is specific to Intel UHD Xe-LP on Linux. On macOS it is automatically disabled and falls back to CPU; passing `--no-igpu` simply avoids the startup probe message.
