# `mimo-pro-metal` — Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA Engine for MiMo-V2.6-Pro-MOPD

A custom **C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** distributed inference engine and OpenAI/Anthropic HTTP/SSE server for **[`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)** across **dual 512 GB Apple M5 Ultra Mac Studios**.

Features a **2-Bank Split-Queue Metal 4.1 TP=2** engine (`libmimo_pro_metal.dylib`), **Zero-RDMA Rank-0 Q8_0 5-layer DFlash speculative decoding** with a calibrated **Bayes-Martingale `c1`/`c4` pruner**, **exact dual-Mac prefix caching** (10 full-attention + 60 sliding-window + 5 DFlash layers), continuous `c1..c4` batching, and native **OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`** endpoints.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Benchmark | Control 0 (`mlx-vlm 0.8.0` TP=2) | **`mimo-pro-metal` (Winner)** | Speedup / Notes |
|---|---:|---:|---|
| **`c1` Decode Median (`T=0.0`, 6-prompt)** | 21.16 tok/s | **33.14 tok/s** *(peak **48.43**, thinking **50.12**)* | **1.57×** med / **2.28×** peak |
| **`c1` Decode Median (`T=0.6` / `T=1.0`)** | 20.84 tok/s | **32.74 / 36.08 tok/s** *(peak **40.03**)* | **1.57× – 1.73×** |
| **`c1` Short-Prompt Median TTFT** | 760.4 ms | **203.6 ms** | **3.73×** faster |
| **`c4` Concurrent Aggregate (`T=0.0`)** | 57.13 e2e / 67.87 sum | **65.18 e2e / 78.74 sum tok/s** | **1.14× – 1.16×** (`T=0.6`: 61.98 / 78.03) |
| **Cold 4K Prefill** | 868.5 tok/s | **1,256.0 tok/s** | **1.45×** faster |
| **Warm 4K Prefix TTFT (`3,716/3,717` cached)** | 3,313.7 ms *(no cache)* | **76.4 ms** | **43.4×** faster |
| **Cold 16K Prefill** | 985.2 tok/s | **1,210–1,225 tok/s** | **1.24×** faster |
| **Warm 16K Prefix TTFT (`15,344/15,345` cached)** | ~11,864 ms | **100.8 ms** | **117×** faster |
| **16K Needle Retrieval (`10% / 50% / 90%`)** | PASS | **3/3 PASS** (`AMBER`, `QUARTZ`, `ONYX`) | Exact verbatim recall |
| **DFlash Speculative Stats (Full Qual)** | Off | **5.12 tok/step** (`61.7%` accept) | Rank-0 Q8_0 5L DFlash, lossless verify |
| **Cold Startup Time** | 114.56 s | **37.29 s** | **3.07×** faster |
| **Memory Footprint (Rank 0 / Rank 1)** | 271.0 / 271.0 GiB | **268.8 / 264.4 GiB** | **0.00 MB** swap on Rank 0, **0** IOGPU errors |
| **API & Capabilities** | OpenAI only | **OpenAI + Anthropic `/v1/messages` + Tools + Thinking** | All PASS (SSE & non-streaming) |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`libibverbs`, `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`), with 1-ahead GPU-side `MTLSharedEvent` pre-submission pipelining.
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Xcode Command Line Tools (`xcrun metal -std=metal4.1`, `clang++ -std=c++20`), `uv` (Python 3.11+ FastAPI/uvicorn frontend).

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target + Embedded DFlash Weights** | [`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD) | ~268 GiB/Mac (TP=2 + Rank-0 Q8_0 DFlash) |

Download the checkpoint onto **both** Mac Studios (or download on Node 0 and copy at 9+ GB/s over TB5 RDMA with `tbcp`):

```bash
hf download XiaomiMiMo/MiMo-V2.6-Pro-MOPD --local-dir "$HOME/models/MiMo-V2.6-Pro-MOPD"
```

---

## What Changes Were Made & Metrics Optimized

11 disciplined hill-climbing experiments over the Control 0 `mlx-vlm` baseline drove every component right up to the **990.7 GB/s** M5 Ultra memory-bandwidth ceiling:

1. **2-Bank Split-Queue Metal 4.1 Residency + 4-Rail TB5 RDMA (`native/metal_bridge.mm`, `native/rdma_transport.c`):**
   - Splits the 70-layer model cleanly across 2 Metal 4.1 residency banks (< 140 GiB/bank, 0 `IOGPU` errors), cutting cold load from `114.6 s → 37.3 s` (**3.07×**).
   - Raising `DUAL_RAIL_THRESHOLD` (`32 KiB → 256 KiB`) + 1-ahead GPU-side `MTLSharedEvent` pre-submission pipeline slashed `B=8` RDMA latency from `22.66 ms → 6.58 ms` (**3.44×** faster RDMA!).
2. **Zero-Spill FP32-Exact Metal 4.1 Kernels & L0-LUT FP8 Unpack (`metal/kernels_mimo.metal`, `metal/kernels_prefill.metal`):**
   - `ALL70_o` hit **974 GB/s** (**98.3%** of M5 Ultra theoretical ceiling), `M=24` MoE verification hit **99.9%** of the `990.7 GB/s` roof, and L0-LUT FP8 unpack lifted `ALL70_qkv` from `751 → 815 GB/s`.
   - CPU-fused NEON `rdma_allreduce_add_rmsnorm_bf16` eliminated **145 GPU barriers/step** (`B<=24`), and fused 1-TG `router_topk_and_buckets` eliminated another **69 barriers/step**.
3. **Zero-RDMA Rank-0 Q8_0 5-Layer DFlash + Calibrated Bayes-Martingale `c1`/`c4` Pruner:**
   - Runs the 5-layer DFlash speculative drafter entirely on Rank 0 in exact FP32-dot Q8_0 (eliminating FP16 overflow NaNs on Layer-69 outliers, which jumped `code_fib` decode `+73.8%` from `25.0 → 43.5 tok/s` and `c4` `+67.2%` from `38.1 → 63.7 tok/s`).
   - Smooth `B=4..24` `c4` Bayes pruner curve + dropping finished streams lifted continuous-batch `c4` decode to **78.74 sum tok/s** (**65.18 agg e2e**), with **5.12 tokens/step** mean emit.
4. **Exact Dual-Mac Prefix Cache (10 Full + 60 SWA + 5 DFlash Layers):**
   - Slashes warm 4K TTFT from `3,313.7 ms → 76.4 ms` (**43.4×**) and warm 16K TTFT to `100.8 ms` (**117×**).

---

## How We Did It & Skills Used

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Hardware roofline modeling, serialized Control 0 vs candidate A/B experiments (`Exp 0–11`), FP32 outlier root-cause diagnosis, and full live HTTP + 16K needle + Anthropic/OpenAI API qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): Unlocked **CPU-fused NEON AllReduce+RMSNorm** (eliminating 145 GPU barriers/step), **Zero-RDMA Rank-0 Q8_0 DFlash**, and the **Bayes-Martingale `c1`/`c4` pruner**.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and link diagnostics (`tbcp doctor` / `tbcp bench`) for moving 500+ GB checkpoints at 9+ GB/s.

---

## Self-Contained Recreation Prompt

Want to recreate `mimo-pro-metal` from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a bare-metal C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail macOS Thunderbolt 5 RDMA (`libibverbs`)
distributed inference engine and FastAPI HTTP/SSE server for `XiaomiMiMo/MiMo-V2.6-Pro-MOPD`
across two 512 GB Apple M5 Ultra Mac Studios.

Requirements:
1. Implement TP=2 inference over 4-rail TB5 RDMA with 2-Bank Split-Queue Metal 4.1 residency (< 140 GiB/bank,
   0 IOGPU errors, < 40 s cold load), 256 KiB dual-rail threshold, and 1-ahead GPU-side MTLSharedEvent pipelining.
2. Implement zero-spill FP32-exact Metal 4.1 GEMV/MoE/prefill kernels (>= 97% of 990.7 GB/s DRAM bandwidth),
   CPU-fused NEON `rdma_allreduce_add_rmsnorm_bf16` (B <= 24), and fused 1-TG `router_topk_and_buckets`.
3. Implement Zero-RDMA Rank-0 Q8_0 5-layer DFlash speculative decoding (FP32-exact dots to avoid Layer-69
   FP16 outlier overflow) with a calibrated Bayes-Martingale c1/c4 pruner (`batch_max_m = 24`) and continuous c1..c4 batching.
4. Implement an exact dual-Mac prefix cache spanning all 10 full-attention, 60 SWA, and 5 DFlash KV layers.
5. Expose OpenAI `/v1/chat/completions` (SSE, reasoning, `<tool_call>` parsing), Anthropic `/v1/messages` (SSE & non-streaming),
   `/v1/models`, and `/health`.
6. Qualify until c1 T=0 median >= 33 tok/s (peak >= 48 tok/s), c4 sum >= 78 tok/s, 4K/16K cold prefill >= 1,200 tok/s,
   warm 4K TTFT < 80 ms, 3/3 16K needles PASS, and 0 MB Rank-0 swap.
```

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build, Setup Python Env & Sync

```bash
# Compile Metal 4.1 metallib, libmimo_pro_metal.dylib, and mimo-pro-test worker
./start.sh build

# Create isolated Python venv on Rank 0
uv sync

# Sync compiled artifacts to Rank 1 Mac Studio
PEER_HOST=mac-rank1 ./start.sh sync
```

### 2. Start the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD" \
./start.sh start
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `MIMO_PRO_REMOTE` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `MIMO_PRO_REMOTE_DIR` | `$HOME/mimo-pro-metal` | Remote directory on Rank 1 |
| `MODEL_DIR` / `MIMO_PRO_MODEL_DIR` | `$HOME/models/MiMo-V2.6-Pro-MOPD` | Model directory on Rank 0 |
| `PEER_MODEL_DIR` / `MIMO_PRO_REMOTE_MODEL_DIR` | *(same as `MODEL_DIR`)* | Model directory on Rank 1 |
| `HOST` / `PORT` / `MAX_CTX` | `0.0.0.0` / `8124` / `32768` | HTTP host, port, and KV context length |
| `RANK0_IP` / `RDMA_PORT` | `192.168.0.1` / `52564` | Rank 0 TB5 Bridge IPv4 & RDMA handshake port |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `MIMO_DFLASH_QUANT` | `q8` | Rank-0 DFlash quantization (`q8` or `q4`) |
| `MIMO_DFLASH_PRUNER` / `MIMO_DFLASH_TAU` | `bayes` / `0.65` | Speculative pruner mode & threshold |
| `MIMO_BATCH_MAX_M` / `MIMO_CPU_NORM` | `24` / `1` | Max verify batch size & CPU-fused AllReduce+RMSNorm |

### 3. API Usage Examples

**OpenAI `/v1/chat/completions` (streaming):**
```bash
curl -sN http://127.0.0.1:8124/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-pro",
    "messages": [{"role": "user", "content": "Write fast doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**Anthropic `/v1/messages`:**
```bash
curl -s http://127.0.0.1:8124/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "mimo-v2.6-pro",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "What is 6 * 7? Answer with just the number."}]
  }' | jq .
```

**Stop cleanly:**
```bash
PEER_HOST=mac-rank1 ./start.sh stop
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
