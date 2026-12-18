# dynamic-engram-engine

Offline, zero-dependency C++20 MoE + Engram inference engine and local knowledge base for low-TDP edge CPUs (developed and benchmarked on a **GMKtec NucBox G3** with **Intel N100**, 4 Gracemont cores, 1× DDR4-3200 16 GB RAM, Intel UHD Xe-LP iGPU, NVMe, **0 MiB process swap**).

It runs **Qwen4-35B-A3B (57B total with 20.5B Engram)** entirely offline using exact `K=8` MoE routing, a **writable NVMe Dynamic User-Engram layer (`.engram_delta`)**, precompiled **10L QSA INT8 KV** splices (`.qsa_kv`), **160-byte MoE router fingerprints** (`.moe_fp`), and **SAM-First** speculative suffix verification (`--sam-only`, skipping the ~528 MiB MTP `blk.40` drafter when desired).

## Key Measured Results (Intel N100)

| Metric / Optimization | Measured Result | Notes |
|---|---|---|
| DDR4-3200 read ceiling (`STREAM` AVX2, `512 MiB × 6`) | **21.67 GB/s** | `2T`: 21.51 GB/s, `3T`: 21.65 GB/s, `4T`: 20.92 GB/s |
| `lm_head` 1-bit sieve (`sieve_k_cand`: `4096 → 1024`) | **-19.7% ms/t** (`4.962 → 3.986 ms/t`) | `160/160` (**100.0%**) Top-1 agreement, `19.97/20` Top-20 overlap |
| `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`) | **-10.00 MiB RAM**, **~-40.3% ms/t** | `21.25 → 11.25 MiB`; `2.621 → 1.564 ms/t` at matched clock (`rp=1.00`), 0 loops (`256 tok`), `3/3` factual recall |
| Process swap (`152/256` hot experts, `16K` ctx) | **0 MiB `VmSwap`** | `~6.96–6.98 GiB VmRSS` in `PURE_AR` (`--no-mtp --no-suffix`) |
| Best sustained thermal profile (`PURE_AR`, ~3 min) | **`4T_PASSIVE`** (`7.28 tok/s` mean, `7.70` steady) | `--threads 4`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_PROC_BIND=false` |

> **Thermal note:** Under continuous 3-minute decode load on this N100 mini-PC, all tested OpenMP profiles exceed `72°C` and trigger EC/DPTF clock cycling. `4T_PASSIVE` avoids the barrier spin-wait convoy seen with `GOMP_SPINCOUNT=10000` / `300000` and is the default in `ui/chat_dynamic.sh`.

Full tables, methodology, and honest caveats are documented in [BENCHMARK.md](BENCHMARK.md).

## Build & Test

Requires a C++20 compiler with `-march=gracemont` (GCC 12+ / Clang 16+), CMake 3.20+, OpenMP, and pthreads.

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Usage

`ui/chat_dynamic.sh` defaults to `4T_PASSIVE`, `--sam-only`, `--hot-experts 152`, `--moe-top-p 1.00` (exact `K=8`), `--no-think`, and `--repeat-penalty 1.05`. Model weights (`.gguf`), the static Engram table, and the tiered v2 `.n100cache` file are not included in this repository.

### Interactive chat
```bash
./ui/chat_dynamic.sh --chat
```

### Interactive chat with a user engram directory
```bash
./ui/start_engram_cli.sh
```

### Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta`
```bash
./ui/chat_dynamic.sh --ingest /path/to/manual.pdf --save-engram ~/engrams/manual.engram_delta --ingest-overlap 48
```

### Chat with a single `.engram_delta`
```bash
./ui/chat_dynamic.sh --user-engram ~/engrams/manual.engram_delta --chat
```

### Pure autoregressive baseline (`PURE_AR`)
```bash
./ui/chat_dynamic.sh --no-mtp --no-suffix --chat
```

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
