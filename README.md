<p align="center">
  <img src="assets/banner.png" alt="dynamic-engram-engine — Offline C++20 MoE + Engram Engine for Intel N100" width="100%" />
</p>

# dynamic-engram-engine

Offline, zero-dependency C++20 MoE + Engram inference engine and local knowledge base for low-TDP edge CPUs — developed and benchmarked on a **GMKtec NucBox G3** (**Intel N100**, 4 Gracemont cores, 1× DDR4-3200 16 GB RAM, Intel UHD Xe-LP iGPU, NVMe, **0 MiB process swap**).

It executes **Qwen4-35B-A3B (57B total with 20.5B static Engram)** entirely offline using exact `K=8` MoE routing, custom AVX2/AVX-VNNI/F16C kernels, and a persistent NVMe-backed memory layer without external ML frameworks or separate embedding models.

## Key Features

- **100% offline & zero external dependencies:** Pure C++20 with OpenMP, pthreads, and optional Vulkan iGPU prefill (`dlopen`).
- **Hybrid 57B MoE + Engram runtime:** 30-layer Gated DeltaNet (`FP16` state), 10-layer QSA (`INT8` KV cache), 256 routed experts (`K=8` exact, `144–152/256` pinned in RAM, cold experts streamed via `io_uring` / `pread` + `O_DIRECT`), and 20.5B static Engram table.
- **Dynamic User-Engram (`.engram_delta`):** `O(1)` RAM streaming document ingest (`.txt`, `.md`, `.pdf`, `.docx`, `.odt`, `.epub`, `.csv`) with L2-normalized Layer-1 PLE blending (`gate <= 0.30`).
- **QSA KV Splicing (`.qsa_kv`):** Precompiled 10-layer QSA INT8 KV blocks with RoPE-rebased multi-chunk stitching (`[#2][#1][Q]` ordering).
- **160-byte MoE Router Fingerprints (`.moe_fp`):** Zero-model semantic & cross-lingual fallback routing built from `L12..L31` Top-8 router histograms with optional mean-centering (`bg_mean`).
- **SAM-First Speculation (`--sam-only`):** Cross-session and document-seeded suffix automaton verification (`B=3..6`), skipping the ~528 MiB MTP `blk.40` drafter when desired.
- **Surprise Gate:** Passive auto-learning of high-NLL declarative facts with imperative-task and secret/PII prefiltering.

## Architecture Overview

```mermaid
flowchart LR
    U["User Prompt / CLI"] --> SG["Surprise Gate\n(prefilter + NLL)"]
    U --> RT["MoE Router\n(exact K=8)"]
    U --> UE["User-Engram Router\n(IDF + 160 B .moe_fp fallback)"]

    UE -->|"0-prefill splice\n[#2][#1][Q]"| QSA["10L QSA\n(INT8 KV cache)"]
    UE -->|"L1 PLE blend\n(gate <= 0.30)"| EN["Static 20.5B Engram\n+ .engram_delta (NVMe)"]

    RT -->|"hot (152/256)"| RAM["Pinned Hot Experts\n(RAM, 0 MiB swap)"]
    RT -->|"cold"| NVME["Cold Experts\n(NVMe io_uring / pread)"]

    EN --> DN["30L Gated DeltaNet\n(FP16 state)"]
    DN --> QSA
    RAM --> QSA
    NVME --> QSA

    QSA --> LM["1-bit FWHT lm_head Sieve\n(Top-1024 exact Q8_0)"]
    LM --> SAM["SAM-First Speculation\n(--sam-only, B=3..6)"]
    SAM --> OUT["Streaming Output"]
```

## Key Measured Results (Intel N100)

| Metric / Optimization | Measured Result | Notes |
|---|---|---|
| DDR4-3200 read ceiling (`STREAM` AVX2, `512 MiB × 6`) | **21.67 GB/s** | `2T`: 21.51 GB/s, `3T`: 21.65 GB/s, `4T`: 20.92 GB/s |
| `lm_head` 1-bit sieve (`sieve_k_cand`: `4096 → 1024`) | **-19.7% ms/t** (`4.962 → 3.986 ms/t`) | `160/160` (**100.0%**) Top-1 agreement, `19.97/20` Top-20 overlap |
| `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`) | **-10.00 MiB RAM**, **~-40.3% ms/t** | `21.25 → 11.25 MiB`; `2.621 → 1.564 ms/t` at matched clock (`rp=1.00`), 0 loops (`256 tok`), `3/3` factual recall |
| Process swap (`152/256` hot experts, `16K` ctx) | **0 MiB `VmSwap`** | `~6.96–6.98 GiB VmRSS` in `PURE_AR` (`--no-mtp --no-suffix`) |
| Best sustained thermal profile (`PURE_AR`, ~3 min) | **`4T_PASSIVE`** (`7.28 tok/s` mean, `7.70` steady) | `--threads 4`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_PROC_BIND=false` |

> **Thermal note:** Under continuous 3-minute decode load on this N100 mini-PC, all tested OpenMP profiles exceed `72°C` and trigger EC/DPTF clock cycling. Note that thermal/sustained numbers are indicative only — an external 5 V fan on top of the open case (lid removed) was used during parts of testing (see [BENCHMARK.md](BENCHMARK.md)). `4T_PASSIVE` avoids the barrier spin-wait convoy seen with `GOMP_SPINCOUNT=10000` / `300000` and is the default in `ui/chat_dynamic.sh`.

Full tables, methodology, and honest caveats are documented in [BENCHMARK.md](BENCHMARK.md).

## Interactive CLI

<p align="center">
  <img src="assets/cli-demo.png" alt="Qwen4-57B interactive CLI running on Intel N100 in SAM-Only mode with io_uring O_DIRECT" width="680" />
</p>

## Requirements

- **OS:** Linux (`x86_64`)
- **CPU:** `AVX2`, `FMA3`, `AVX-VNNI`, `F16C` (`CMakeLists.txt` compiles with `-march=gracemont`)
- **RAM:** 16 GB recommended (~6.5–7.5 GiB `VmRSS` depending on `--hot-experts` and MTP/SAM mode)
- **Toolchain:** C++20 compiler (GCC 12+ or Clang 16+), CMake 3.20+, OpenMP, pthreads
- **Optional:** Intel Vulkan driver (for iGPU DP4A prefill; disable with `--no-igpu`), `pdftotext` / `tesseract` (for PDF ingest)

## Build & Test

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Usage

Model weights (`.gguf`), the static Engram table, and the tiered v2 `.n100cache` file are **not** included in this repository. Point `ui/chat_dynamic.sh` at your local files using `MODEL_DIR` or explicit overrides (`MODEL_GGUF`, `ENGRAM_FILE`, `CACHE_FILE`):

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
```

`ui/chat_dynamic.sh` defaults to `4T_PASSIVE`, `--sam-only`, `--hot-experts 152`, `--moe-top-p 1.00` (exact `K=8`), `--no-think`, and `--repeat-penalty 1.05`.

### Interactive chat
```bash
./ui/chat_dynamic.sh --chat
```

### Interactive chat with a user engram library (`~/engrams`)
```bash
./ui/start_engram_cli.sh
```

### Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta`
```bash
./ui/chat_dynamic.sh \
  --ingest /path/to/manual.pdf \
  --save-engram ~/engrams/manual.engram_delta \
  --ingest-overlap 48
```

### Pure autoregressive baseline (`PURE_AR`)
```bash
./ui/chat_dynamic.sh --no-mtp --no-suffix --chat
```

### Direct CLI options
```bash
./build/dynamic_engram_cli --help
```

## Repository Layout

- `src/` — Header-only C++20 runtime, SIMD/VNNI kernels, Vulkan DP4A prefill runner, GGUF tokenizer, and Dynamic User-Engram / QSA / SAM / MoE-FP modules.
- `tools/` — `dynamic_engram_cli.cpp` interactive/batch CLI and standalone validation tools.
- `tests/` — `dynamic_engram_smoke.test.cpp` unit & regression suite (`ctest`).
- `ui/` — Launch scripts (`chat_dynamic.sh`, `start_engram_cli.sh`) and icon.
- `assets/` — Repository hero banner (`banner.png`, `1280×640`, also sized for GitHub Social Preview) and live CLI screenshot (`cli-demo.png`).
- `BENCHMARK.md` — Measured hardware numbers, caveats, and experiment summaries.

## Known Limitations

- **Single-stream edge focus:** Designed for single-user interactive inference on constrained RAM, not multi-tenant serving or continuous batching.
- **Architecture target:** Compiled with `-march=gracemont` (Intel N100 / Alder Lake-N); older CPUs without AVX-VNNI are not supported.
- **Sustained thermals:** Continuous multi-minute decode exceeds `72°C` on compact N100 cooling and induces EC/DPTF frequency cycling.
- **No bundled weights:** You must supply your own Qwen4-35B-A3B GGUF, static Engram file, and tiered v2 cache (generated via `--build-cache`).

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
