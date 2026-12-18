# macOS (Apple Silicon) Setup Guide

This guide walks through building and running **dynamic-engram-engine** natively on Apple Silicon Macs (M1 / M2 / M3 / M4), including recommended tuning for **MacBook Pro M1 Max** (32 GB / 64 GB unified memory).

The macOS port uses native **ARM64 NEON** (`vdotq_s32`, `vqtbl1q_u8`, hardware `fp16`), OpenMP (`libomp`), `F_NOCACHE` unbuffered NVMe I/O with a multi-threaded `pread` pool, and macOS Mach memory telemetry.

---

## One-Command Quickstart (Recommended)

After cloning the repo, run the unified launcher:

```bash
./start_ai.sh
```

This single interactive launcher:
1. Lets you pick your model variant (highlighting any already installed), and automatically runs [macos_quickstart.sh](ui/macos_quickstart.sh) to install prerequisites (`Xcode CLT`, `Homebrew`, `cmake`, `libomp`, `hf`), compile, download weights, and build the one-time `~10 GB` tiered v2 cache
2. Asks how you want to run the model:
   - **1) Terminal chat only** — full interactive CLI (`/ingest`, `/remember`, `/engrams`, `/save-state`)
   - **2) VS Code API server only** — starts `http://127.0.0.1:8080/v1` for Continue / Cline / Roo Code
   - **3) Both (Terminal chat + VS Code)** — loads the model **once** in RAM as the local API server and attaches a streaming terminal chat client to it (shutting the server down cleanly when you quit)

Useful flags (or run `./ui/macos_quickstart.sh` directly):
```bash
# Jump straight into Uncensored Q4 shared by both Terminal chat & VS Code
./start_ai.sh --model uncensored --mode both

# Start VS Code API server only on a custom port
./start_ai.sh --model uncensored --mode vscode --port 8080

# Download & run the higher-precision Q8_0 Uncensored model (~60 GB GGUF)
./start_ai.sh --model uncensored-q8

# Download the official unsloth UD-Q4_K_M model instead of Uncensored
./start_ai.sh --model official

# Store/use models in a different directory
./start_ai.sh --model-dir "/path/to/models"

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

### Use inside VS Code (Built-in OpenAI-Compatible API Server)

Run `./start_ai.sh` and choose mode **2** (VS Code only) or **3** (Shared Terminal chat + VS Code, 1 model in RAM), or start the server directly:

```bash
./ui/serve_openai.sh --model uncensored
```

It listens on `http://127.0.0.1:8080/v1` (override with `PORT=<N>` or `--port <N>`). No real API key or cloud account is required — the local server ignores authentication headers (use `local` as a placeholder key).

- **Continue (`Continue.continue`)** — recommended extension for **chat, inline code edits (`Cmd+I`), and optional tab autocomplete**. Put this in `~/.continue/config.yaml` (no Continue sign-in required):
  ```yaml
  name: Main Config
  version: 1.0.0
  schema: v1
  models:
    - name: Qwen4-35B-A3B (Local Engram)
      provider: openai
      model: qwen4-35b-a3b
      apiBase: http://127.0.0.1:8080/v1
      apiKey: local
      defaultCompletionOptions:
        contextLength: 16384
        maxTokens: 1024
      requestOptions:
        timeout: 300000
      roles:
        - chat
        - edit
        - apply
        # Uncomment below to enable tab autocomplete (note: background
        # autocomplete requests queue on the single-stream server and can
        # briefly delay chat replies while typing):
        # - autocomplete
  ```
  > **Important for Continue:** Switch Continue's dropdown from **Agent** mode to **Chat** mode (or use inline **Edit** `Cmd+I`). Agent mode requires OpenAI `tool_calls` JSON responses, which this lightweight server does not emit yet.

- **Cline (`saoudrizwan.claude-dev`) / Roo Code (`RooVeterinaryInc.roo-cline`):** Set **API Provider** = `OpenAI Compatible`, **Base URL** = `http://127.0.0.1:8080/v1`, **API Key** = `local`, and **Model ID** = `qwen4-35b-a3b`.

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
