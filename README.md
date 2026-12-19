# `mimo-pro-metal` — Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA Engine for MiMo-V2.6-Pro-MOPD

A custom **C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** distributed inference engine and native C++20 OpenAI/Anthropic HTTP/SSE server (`build/mimo-pro-http`) for **[`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)** across **dual 512 GB Apple M5 Ultra Mac Studios**.

Features a **2-Bank Split-Queue Metal 4.1 TP=2** engine, **Zero-Barrier Ping-Pong 4-Rail TB5 RDMA** (`12 MiB` slots, 140 layers -> 1 initial barrier), **Move 37 Rank-1 Zero-Gap GPU Keepalive & Layer-0 SLC Pre-Warm** (eliminating macOS SSH `Background`-session AGX GPU DVFS collapse), **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG MXFP4 MoE** + **8-SG `BM=128` FP8** + **N-Outer `64×128` BF16 NAX** prefill super-kernels, **Zero-RDMA Rank-0 Q4_0/Q8_0 5-layer DFlash** with **2-Branch Speculative Tree (`BR=2`)** + calibrated **Bayes-Martingale `c1..c8` pruner**, **Distributed TP=2 GPU Batched `T>0` Candidate Extraction** (`150×` less RDMA), **exact dual-Mac prefix caching** (10 full-attention + 60 sliding-window + 5 DFlash layers), continuous **`c1..c8` batching**, and native **OpenAI (`/v1/chat/completions`, `/v1/completions`) + Anthropic (`/v1/messages`)** endpoints (plus `MIMO_PRO_USE_PYTHON_SERVER=1` FastAPI fallback).

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios, Round 2)

| Benchmark | Control 0 (`mlx-vlm 0.8.0` TP=2) | `mimo-pro-metal` R1 | **`mimo-pro-metal` R2 (Move 37 Winner)** | Gain vs R1 / Control 0 |
|---|---:|---:|---:|---|
| **`c1` Decode Median (`T=0.0`, 6-prompt)** | 21.16 tok/s | 33.14 tok/s | **43.77 tok/s** *(peak **60.13**, thinking **60.46**)* | **+32.1%** vs R1 (**2.07×** med / **2.84×** peak vs C0) |
| **`c1` Decode Median (`T=0.6`, lossless)** | 20.84 tok/s | 32.74 tok/s | **36.34 tok/s** *(peak **53.29**)* | **+11.0%** med / **+33.1%** peak vs R1 |
| **`c1` Short-Prompt Median TTFT** | 760.4 ms | 203.6 ms | **198.3 ms** | **3.83×** faster vs C0 |
| **`c4` Concurrent Aggregate (`T=0.0`)** | 57.13 e2e / 67.87 sum | 65.18 e2e / 78.74 sum | **73.90 e2e / 90.46 sum tok/s** | **+13.4% / +14.9%** vs R1 (**1.29× / 1.33×** vs C0) |
| **`c4` Concurrent Aggregate (`T=0.6`)** | — | 61.98 e2e / 78.03 sum | **71.28 e2e / 90.27 sum tok/s** | **+15.0% / +15.7%** vs R1 |
| **`c8` Concurrent Aggregate (`T=0.0`, 8 slots)** | N/A | N/A *(4 slots)* | **105.53 e2e / 128.95 sum tok/s** | **New `c8` >105 tok/s agg!** |
| **Cold 4K Prefill (`3,717` tok)** | 868.5 tok/s | 1,256.0 tok/s | **1,732.4 tok/s** *(raw `B=4096`: **1,927 tok/s**)* | **+37.9%** vs R1 (**2.00×** vs C0) |
| **Warm 4K Prefix TTFT (`3,716/3,717` cached)** | 3,313.7 ms *(no cache)* | 76.4 ms | **71.3 ms** | **-5.1 ms** vs R1 (**46.5×** vs C0) |
| **Cold 16K Prefill (`15,344` tok)** | 985.2 tok/s | 1,224.5 tok/s | **1,604.8 tok/s** | **+31.1%** vs R1 (**1.63×** vs C0) |
| **Warm 16K Prefix TTFT (`15,344/15,345` cached)** | ~11,864 ms | 100.8 ms | **89.0 ms** | **-11.8 ms** vs R1 (**133×** vs C0) |
| **16K Needle Retrieval (`10% / 50% / 90%`)** | PASS | 3/3 PASS | **3/3 PASS** (`AMBER-1942`, `QUARTZ-4827`, `ONYX-9164`) | Exact verbatim recall |
| **Exact Greedy Parity (`AR == DFlash`)** | Baseline | Exact | **52/52 exact tokens (100% lossless)** | Native MXFP4+FP8 + BF16 KV preserved |
| **Cold Startup Time** | 114.56 s | 37.29 s | **36.23 s** *(parallel weights + tokenizer)* | **3.16×** faster vs C0 |
| **Memory Footprint (Rank 0 / Rank 1)** | 271.0 / 271.0 GiB | 268.8 / 264.4 GiB | **268.44 / 265.90 GiB** *(8 slots!)* | **0.00 MB** swap growth on both Macs, **0** IOGPU errors |
| **API & Capabilities** | OpenAI only | Chat + Anthropic | **OpenAI Chat + Completions + Tools + Thinking + Anthropic NS/SSE** | All PASS + Zero-Xcode runtime Metal 4.1 on Rank 1 |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth & **120.8 TFLOPS** NAX each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`libibverbs`, `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`), with 1-ahead GPU-side `MTLSharedEvent` pre-submission pipelining and Zero-Barrier Ping-Pong RDMA.
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, `clang++ -std=c++20`, `uv` (Python 3.11+ for prompt-only tokenizer helper or optional FastAPI fallback). Rank 1 requires **CommandLineTools only** (no Xcode needed — `native/metal_bridge.mm` compiles all Metal 4.1 `.metal` sources at runtime if no `.metallib` is present).

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target + Embedded DFlash Weights** | [`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD) | ~268 GiB Rank 0 / ~266 GiB Rank 1 (TP=2 + Rank-0 Q4_0 DFlash + 8 slots) |

Download the checkpoint onto **both** Mac Studios (or download on Node 0 and copy at 9+ GB/s over TB5 RDMA with `tbcp`):

```bash
hf download XiaomiMiMo/MiMo-V2.6-Pro-MOPD --local-dir "$HOME/models/MiMo-V2.6-Pro-MOPD"
```

---

## What Changed in Round 2 (Standard + Move 37 Breakthroughs)

1. **Move 37 Breakthrough — Rank-1 Zero-Gap GPU Keepalive & Layer-0 SLC Pre-Warm (`MIMO_R1_KEEPALIVE=24`, `RPC_WARM_GPU`, `Q4_0` DFlash, `NSActivityLatencyCritical`):**
   - Per-cycle dual-rank tracing revealed that while Rank 0 (`Aqua` session) ran `B=8` verify in a steady `~80 ms`, Rank 1 launched over SSH (`Background` launchd session) experienced **macOS AGX GPU DVFS downclocking (~30–40%) after `~0.7 s`** during `c1` decode due to the idle gap while Rank 0 ran 5L DFlash (`+25 to +50 ms` wasted per cycle!).
   - Firing a non-blocking `RPC_WARM_GPU` right before Rank 0's `Q4_0` DFlash draft (sweeping `24` lightweight `qkv_proj` passes down to Layer 0 on Rank 1's FIFO Bank-0 queue in ~2.8 ms while DFlash runs for ~4.4 ms) holds Rank 1's GPU at 100% peak P-state AND lands Layer 0 weights hot in M5 Ultra's SLC — jumping live HTTP `c1` median **`+32.1%` (`33.14 → 43.77 tok/s`, peak `60.13`, thinking `60.46`)** with **zero added critical-path latency** and **`-1.72 GiB` Rank-0 RSS**!
2. **Prefill & Verify Super-Kernels (`metal/kernels_r4.metal`, Pool A Aliasing, `PREFILL_CHUNK=4096`):**
   - Direct-Gather `BM=128 BN=64(32G+32U) BK=128` Padded `Ws[64×136]` 8-SG MXFP4 MoE (eliminating `silu_pair_bf16` and shared-memory bank conflicts), 8-SG `BM=128` L0-LUT FP8 NAX, N-Outer Swizzled `64×128` BF16 NAX (`o_proj`), `BQ=64 BK=64` 8-SG Full FlashPrefill, and `456 MiB` Pool A zero-RSS aliasing jumped **4K prefill `+37.9%` (`1,256 → 1,732 tok/s`)** and **16K prefill `+31.1%` (`1,225 → 1,605 tok/s`)**!
   - 8 KB Narrow `BN=32` `Split-K=4` FP8/BF16 verify (`B=9..32`), hoisted-LUT `moe_mxfp4_verify_*_r4` (`tile_m=32`), and raising CPU-fused NEON `rdma_allreduce_add_rmsnorm_bf16` to `B <= 32` propelled **`c4` to `73.90 agg / 90.46 sum tok/s`** and **`c8` to `105.53 agg / 128.95 sum tok/s`**!
3. **Zero-Barrier Ping-Pong 4-Rail TB5 RDMA (`native/rdma_transport.c`) & Distributed TP=2 GPU Batched `T>0`:**
   - Replaced 140 per-layer RDMA barriers with 1 initial barrier hidden behind Layer 0 GPU compute (`rdma_stream_begin` + out-of-order `wr_id` slot tags + `rdma_stream_repost_recv` behind step `s+1`), dropping pure 140-layer RDMA+NEON overhead to **`1.7 ms` (`B=1`) / `4.4 ms` (`B=8`)**, and bumped `RDMA_SLOT_BYTES` to `12 MiB` (`-33%` prefill chunk barriers).
   - Distributed TP=2 GPU Batched Candidate Extraction filters each rank's `76,288`-token shard on GPU using exact global `row_max`, cutting `T>0` logit RDMA traffic by **`150×`** (`~2 KB/row` vs `305 KB/row`), boosting `c4 T=0.6` by **`+15.0%` (`61.98 → 71.28 agg tok/s`)** with exact Leviathan-Chen lossless sampling!
4. **Native C++20 `mimo-pro-http` Server (`src/http_server.cpp`, `src/bpe_detok.hpp`, `tokenizer_helper.py`):**
   - Eliminates Python GIL & ctypes on the decode/SSE hot path, boots `BpeDetokenizer` + `tokenizer_helper.py` (with 256-entry Turn-Boundary LRU cache) in parallel with weight loading (`36.23 s` ready), doubles concurrency to **`SLOTS=8`**, and supports OpenAI `/v1/chat/completions` (reasoning + `<tool_call>`), `/v1/completions`, and Anthropic `/v1/messages` (NS+SSE).
5. **2-Branch Speculative Tree (`BR=2`, `MIMO_DFLASH_TREE=2`) + Short-Context-Guarded Pruner + Opt-In 6-Gram Prompt-Lookup (`MIMO_PLD=1`):**
   - Exact softmax top-2 draft extraction (`argmax_top2_r4`), tree-aware QKV/SDPA kernels, and dual-rank `RPC_FIXUP_TREE` branch-hit KV fixup raise speculative acceptance inside the `tot_B <= 8` budget, while guarding EMA updates to `pos < 2048` prevents 16K prompts from distorting short-context pruner curves.

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build, Setup Python Env & Sync

```bash
# Compile Metal 4.1 metallib, mimo-pro-http, libmimo_pro_metal.dylib, and mimo-pro-test worker
./start.sh build

# Create isolated Python venv on Rank 0 (used by prompt-only tokenizer_helper.py or optional FastAPI fallback)
uv sync

# Sync compiled artifacts & sources to Rank 1 Mac Studio (Zero-Xcode runtime Metal 4.1 supported)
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
| `HOST` / `PORT` / `MAX_CTX` / `SLOTS` | `0.0.0.0` / `8124` / `32768` / `8` | HTTP bind host, port, KV context, concurrent slots (`1..8`) |
| `RANK0_IP` / `RDMA_PORT` | `192.168.0.1` / `52564` | Rank 0 TB5 Bridge IPv4 & RDMA handshake port |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `MIMO_DFLASH_QUANT` | `q4` | Rank-0 DFlash quantization (`q4` default or `q8`) |
| `MIMO_DFLASH_PRUNER` / `MIMO_DFLASH_TAU` | `bayes` / `0.65` | Speculative pruner mode (`bayes` or `tau`) & threshold |
| `MIMO_DFLASH_TREE` | `2` | Speculative tree branching (`2` = in-budget `BR=2` tree, `1` = linear chain) |
| `MIMO_R1_KEEPALIVE` | `24` | Rank-1 non-blocking Layer-N..0 SLC pre-warm / AGX P-state keepalive depth (`0..32`) |
| `MIMO_RDMA_STREAM` / `MIMO_CPU_NORM` | `1` / `1` | Zero-barrier ping-pong RDMA (`1`) & CPU-fused AllReduce+RMSNorm (`B <= 32`) |
| `MIMO_BATCH_MAX_M` / `MIMO_SPIN_WAIT_MS` | `32` / `5` | Max verify batch size (`4..32`) & Metal event spin-wait budget (ms) |
| `MIMO_PLD` | `0` | Opt-in lossless 6-gram Prompt-Lookup Hybrid (`1` to enable) |
| `MIMO_PRO_USE_PYTHON_SERVER` | `0` | Set `1` to fall back to `server.py` (FastAPI/uvicorn) instead of `build/mimo-pro-http` |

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

**OpenAI `/v1/completions`:**
```bash
curl -s http://127.0.0.1:8124/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mimo-v2.6-pro",
    "prompt": "The capital city of France is",
    "max_tokens": 16,
    "temperature": 0.0
  }' | jq .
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

## Acknowledgements & Credits

This project builds on breakthroughs and open-source engineering from the Apple Silicon LLM inference and research community:

- **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG Metal 4.1 NAX MoE & Dense Super-Kernels:** Adapted from **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra)** (`opt-v8b`), building on Metal 4.1 NAX cooperative-tensor insights from **[@u1tra_instinct](https://github.com/u1tra_instinct)** (`drowzeys`) and **[@ashxhart](https://github.com/ashxhart)** (`TensorFold`).
- **GPU Batched Top-K / Candidate Filtering for `T > 0` Speculative Sampling:** Inspired by **[oMLX PR #6203](https://github.com/jundot/omlx/pull/6203)** (batched GPU candidate extraction adapted here into a distributed TP=2 shard filter reducing logit RDMA traffic by `150×`).
- **Lossless Speculative Decoding & Tree Verification:** [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192) and [Chen et al. (2023)](https://arxiv.org/abs/2302.01318) for exact stochastic rejection sampling; [SpecInfer (Miao et al., 2024)](https://arxiv.org/abs/2305.09781) for speculative tree verification; [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) for tiled online-softmax attention.
- **Model & Drafter Weights:** **[Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)** for releasing `MiMo-V2.6-Pro-MOPD` with native MXFP4/FP8 weights and the bundled 5-layer DFlash parallel drafter.
- **Optimization Methodology & Agent Skills:** **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
