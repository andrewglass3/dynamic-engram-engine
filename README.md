# Dynamic User-Engram Engine (`dynamic-engram-engine`)

Independent research fork of `n100-llm-kernels` adding a **writable NVMe Dynamic User-Engram layer (`.engram_delta`)** alongside Qwen4-35B-A3B's static `20.5B` Engram table — zero changes to base GGUF weights, `O(1)` RAM streaming ingest (`< 7.5 GiB` on 16 GB Intel N100), parallel `io_uring + O_DIRECT` lookup, L2-normalized Layer 1 PLE blending (`gate <= 0.30`), and automatic SAM suffix seeding.

## Build & Smoke Test

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Usage

### 1. Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta` (`O(1)` RAM, `B=256` with `overlap=48`)
```bash
./ui/chat_dynamic.sh --ingest /path/to/manual.pdf --save-engram ~/manual.engram_delta --ingest-overlap 48
```

### 2. Chat with parallel 2-layer `io_uring` Engram (20.5B static + `.engram_delta` user memory + SAM boost)
```bash
./ui/chat_dynamic.sh --user-engram ~/manual.engram_delta --chat
```
