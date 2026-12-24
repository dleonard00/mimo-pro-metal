# mimo-pro-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20, Objective-C++, and Apple Metal 4.1 distributed inference engine and native HTTP server for **[`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)**—a large Mixture-of-Experts model using native 4-bit micro-scaled (`MXFP4`) and 8-bit (`FP8`) weights with a bundled 5-layer `DFlash` parallel speculative drafter. It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![MiMo-V2.6-Pro-MOPD Performance Comparison](docs/performance.svg)

| Metric | Stock `mlx-vlm 0.8.0` | `mimo-pro-metal` | Improvement |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 21.16 tokens/s | **35.0 median / 59.0 peak** (thinking: **61.9**) | **+65% median / 2.8x peak** |
| **Single-User Generation (Sampling, T=0.6)** | 20.84 tokens/s | **33.8 median / 59.2 peak tokens/s** | **+62% median / 2.8x peak** |
| **Code & File Editing (Verbatim Lookup)** | ~21 tokens/s | **143.6 tokens/s** (639 tokens, 100% exact) | **6.8x faster** |
| **Multi-User (4 / 8 / 16 Simultaneous Users)** | 57.1 aggregate (4 users only) | **67.6** (4 users) / **102.0** (8 users) / **144.0 aggregate** (**170.9** combined decode, 16 users) | **2.5x higher peak** (16 users, 472 ms first token) |
| **4K Cold Prompt Reading (4.0K tokens)** | 868.5 tokens/s | **1,949.2 tokens/s** (raw engine: **2,250.9**) | **2.2x faster** |
| **16K Cold Prompt Reading (16.9K tokens)** | 985.2 tokens/s | **1,906.3 tokens/s** (3/3 needles PASS) | **1.9x faster** |
| **4K / 16K Repeat Prompt Latency** | 3,314 ms / 11,864 ms | **106.7 ms** (4K) / **143.1 ms** (16K) | **31x / 83x faster** |
| **Cold Start Time** | 114.56 s | **37.08 s** (16 lazy slots, parallel boot) | **3.1x faster startup** |
| **Peak Memory & Accuracy** | 271.0 / 271.0 GiB | **269.4 / 266.8 GiB**, **52/52** exact spec, 0 MB swap | 100% lossless native weights |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **61.1%** raw overall | **62.4%** nuanced adjusted (+1.2)
- **Standout Suites:** `seal_tools` **91.4%**, `gsm8k` **90.0%**, `mmlu_redux` **80.0%** (`multilingual_mmlu` 70.0%, `amc_aime` 60.0%)
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Nearly 2,000 tokens/s prompt reading and 144 tokens/s across 16 users:** Doubles long-prompt reading speed over stock `mlx-vlm`, delivers **143.6 tokens/s** on verbatim code edits, and scales cleanly to 16 simultaneous users with sub-second response times.
- **Zero-Python hot path with full API compatibility:** Runs a native C++20 HTTP server supporting streaming and non-streaming OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) endpoints—including reasoning traces and tool calls—with an optional Python FastAPI fallback.
- **100% lossless quality in less memory than stock:** Keeps native `MXFP4`/`FP8` weights and 16-bit conversation memory intact (52/52 exact greedy verification and 3/3 16K needle retrieval) while using less RAM per Mac Studio than the 4-user stock server.
- **Zero-Xcode secondary Mac support:** Automatically compiles all 5 Metal 4.1 shader libraries in parallel at runtime when only macOS Command Line Tools are installed.

## How We Achieved These Improvements

- **Cross-Layer Double-Buffered Prompt Reading:** Profiling long prompts showed 14.6% of total time wasted waiting on inter-Mac Thunderbolt transfers while both 80-core GPUs sat idle. Splitting each prompt chunk into two halves overlaps **99.65%** of Thunderbolt synchronization behind active GPU computation across all 140 attention and expert steps—pushing raw 4K prompt reading to **2,250.9 tokens/s** and live HTTP 16K reading to **1,906.3 tokens/s**.
- **Custom Metal 4.1 Matrix, Sliding-Window & Count-Split Expert Kernels:** Uses Apple's `Metal 4.1` GPU compute framework with head-major sliding-window attention (eliminating redundant shared-memory copies) and a count-split router that routes single-token experts through lightweight vector math while batching multi-token experts onto matrix acceleration hardware—cutting expert GPU time by up to **40%** at medium batch sizes.
- **Secondary Mac GPU Keepalive & Zero-Barrier Thunderbolt Transfers:** When launched over SSH, macOS can silently downclock the second Mac Studio's GPU by 30–40% during brief pauses while the first Mac runs the `DFlash` drafter. A lightweight non-blocking pre-warm pulse keeps the second GPU at peak clock speed and warms Layer 0 in cache, while ping-pong direct memory buffers collapse 140 per-layer synchronization barriers into one—plus distributed GPU top-candidate filtering shrinks sampling network traffic by **150x**.
- **Speculative Decoding (`DFlash` Tree + Escalating Prompt Lookup):** Runs the bundled 5-layer `DFlash` parallel drafter locally in compact 4-bit weights (zero network overhead) with a 2-branch speculative tree and exact lossless rejection sampling, paired with a collision-free escalating prompt-lookup matcher for **143.6 tokens/s** verbatim code edits.
- **16-Slot Lazy Conversation Cache & Batched Multi-User Prefill:** Allocates memory for 16 concurrent user slots lazily (-10.7 GiB cold memory footprint), packs concurrent incoming prompts into a single batched pass, and emits the first token before updating the draft cache—bringing 16K repeat prompt latency down to **143.1 ms**.

## Development Methodology

This engine was built and optimized using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a rigorous engineering process:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Provides roofline performance modeling, controlled A/B benchmarking, strict memory budgeting, and live end-to-end accuracy checks.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges conventional assumptions once incremental tuning plateaus—sparking breakthroughs like cross-layer double-buffered prompt reading, secondary-Mac GPU clock keepalive, and count-split expert scheduling.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** A native macOS utility for transferring large model checkpoints directly between two Macs over Thunderbolt at 9+ GB/s.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with 990.7 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS direct memory-to-memory transfers (RDMA) enabled, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.
- **OS & Tools:** macOS 26.2+ (or macOS 27+), Command Line Tools (`clang++ -std=c++20`), and `uv` (Python 3.11+ for the lightweight prompt tokenizer helper on the primary Mac).

### Download Model Weights

Download the official checkpoint with bundled `DFlash` weights ([`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)) onto both Mac Studios (or download once and copy over Thunderbolt with [`tbcp`](https://github.com/dleonard00/tbcp)):

```bash
hf download XiaomiMiMo/MiMo-V2.6-Pro-MOPD --local-dir "$HOME/models/MiMo-V2.6-Pro-MOPD"
```

### Build & Run

```bash
# Build native server, Metal 4.1 shaders, and worker library
./start.sh build

# Create isolated Python environment for the prompt tokenizer helper
uv sync

# Sync compiled artifacts and shader sources to the second Mac Studio
PEER_HOST=mac-rank1 ./start.sh sync

# Start the dual-Mac server
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD" \
./start.sh start

# Stop cleanly
PEER_HOST=mac-rank1 ./start.sh stop
```

Key environment variables include `PORT` (default `8124`), `MAX_CTX` (default `32768`), `SLOTS` (default `16`), `PEER_HOST` (default `mac-rank1`), `MODEL_DIR`, `MIMO_DFLASH_QUANT` (`q4` default or `q8`), `MIMO_RUNTIME_METAL=1` (force runtime shader compilation without Xcode), and `MIMO_PRO_USE_PYTHON_SERVER=1` (optional FastAPI fallback).

### Quick API Test

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8124/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mimo-v2.6-pro","messages":[{"role":"user","content":"Write fast doubling Fibonacci in Python."}],"max_tokens":256,"temperature":0.0,"stream":true}'

# OpenAI Legacy Completions
curl -s http://127.0.0.1:8124/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mimo-v2.6-pro","prompt":"The capital city of France is","max_tokens":16,"temperature":0.0}' | jq .

# Anthropic Messages API
curl -s http://127.0.0.1:8124/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"mimo-v2.6-pro","max_tokens":128,"messages":[{"role":"user","content":"What is 6 * 7? Answer with just the number."}]}' | jq .
```

## Credits & Acknowledgements

- **[@LazyLocalLLM](https://github.com/LazyLocalLLM/glm53-m5-ultra):** Direct-gather Metal 4.1 Mixture-of-Experts and dense prompt-reading kernel architecture.
- **[@u1tra_instinct](https://github.com/u1tra_instinct) (`drowzeys`) & [@ashxhart](https://github.com/ashxhart) (`TensorFold`):** Apple Silicon Metal 4.1 matrix kernel and cooperative-tensor insights.
- **[oMLX PR #6203](https://github.com/jundot/omlx/pull/6203):** GPU batched candidate filtering design adapted for distributed dual-Mac sampling (150x less network traffic).
- **Speculative Decoding, Prompt Lookup, Batching & Attention Research:** [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192), [Chen et al. (2023)](https://arxiv.org/abs/2302.01318), [SpecInfer (Miao et al., 2024)](https://arxiv.org/abs/2305.09781), Apoorv Saxena ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)), Orca ([Yu et al., OSDI '22](https://www.usenix.org/conference/osdi22/presentation/yu)), and [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691).
- **[Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD):** Open weights for `MiMo-V2.6-Pro-MOPD` and its bundled 5-layer `DFlash` drafter.
- **Optimization Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`DannyMac180/skills/move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
