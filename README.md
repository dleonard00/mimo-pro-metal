# mimo-pro-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20, Objective-C++, and Apple Metal 4.1 distributed inference engine and native HTTP server for **[`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)**—a large Mixture-of-Experts model using native 4-bit micro-scaled (`MXFP4`) and 8-bit (`FP8`) weights with a bundled 5-layer `DFlash` parallel speculative drafter, **full native `1,048,576` (1M) context**, and **full omni multimodal input (images, 10+ multi-image batches, audio, and video)**. It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![MiMo-V2.6-Pro-MOPD Performance Comparison](docs/performance.svg)

| Metric | Stock `mlx-vlm 0.8.0` | `mimo-pro-metal` | Improvement |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 21.16 tokens/s | **35.0 median / 59.0 peak** (thinking: **61.9**) | **+65% median / 2.8x peak** |
| **Single-User Generation (Sampling, T=0.6)** | 20.84 tokens/s | **33.8 median / 59.2 peak tokens/s** | **+62% median / 2.8x peak** |
| **Code & File Editing (Verbatim Lookup)** | ~21 tokens/s | **143.6 tokens/s** (639 tokens, 100% exact) | **6.8x faster** |
| **Multi-User (4 / 8 / 16 Simultaneous Users)** | 57.1 aggregate (4 users only) | **67.6** (4 users) / **102.0** (8 users) / **144.0 aggregate** (**170.9** combined decode, 16 users) | **2.5x higher peak** (16 users, 472 ms first token) |
| **4K / 16K Cold Prompt Reading** | 868.5 / 985.2 tokens/s | **1,949.2** (4K, raw **2,250.9**) / **1,906.3 tokens/s** (16K) | **2.2x / 1.9x faster** |
| **4K / 16K Repeat Prompt Latency** | 3,314 ms / 11,864 ms | **106.7 ms** (4K) / **143.1 ms** (16K) | **31x / 83x faster** |
| **Native Context Window (Verified)** | 32K–1M (slow prefill) | **1,048,576 (1M)** — **4/4 needle PASS** up to **1,046,447 tokens** (**301 tokens/s**) | Full 1M native window, **0.00 MB swap** |
| **Omni Multimodal Input** | Vision + Audio + Video | **Image (1 & 10-image) + Audio + Video (`video_url` & `frames`)** via lazy Rank-0 sidecar | **+0 ms** boot / **+0 GiB** text-only RSS |
| **Cold Start & Memory per Mac** | 114.56 s, 271.0 GiB | **37.1–38.7 s**, **265.0 / 262.7 GiB** cold RSS (**327.2 / 322.2 GiB** peak @ 1M + sidecar) | **3.0x faster startup**, 0.00 MB swap |

## 1M Native Context & Omni Multimodal Verification

- **Full 1,048,576-Token Needle-in-a-Haystack (4/4 PASS):** Verified live across both Mac Studios at **75,744** (`1,387 tok/s`), **311,884** (`635 tok/s`), **623,876** (`427 tok/s`), and **1,046,447 tokens (99.8% of 1M, `301 tok/s` prefill, 347 SSE keepalives)** with an active multimodal sidecar—staying flat at **265.0 / 262.7 GiB** cold RSS (`+0.00 GiB` vs 32K), **327.2 / 322.2 GiB** peak physical footprint across all tests, and **0.00 MB swap** on both Macs. Includes strict HTTP `400` overflow protection and `max_tokens` clamping.
- **Zero Short-Context Regression (Back-to-Back A/B, 1M vs 32K):** **+31.4%** c1 greedy (`27.6 tok/s`), **102.5%** c1 T=0.6 (`23.0 tok/s`), **100.9–109.0%** concurrent c4–c16 (`165.1 tok/s` c16), **99.7–100.1%** 4K/16K cold prefill, and **105.5%** post-sidecar text-only decode.
- **Full Omni Multimodal & API Parity:** Verified single-image, **10-image** multi-image batches, audio (`input_audio` WAV/M4A/MP3), and video (`video_url` raw MP4 & frame lists) over OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` (both with and without `thinking`), plus **4/4** streaming & non-streaming OpenAI/Anthropic XML tool calling, reasoning toggle (`chat_template_kwargs.enable_thinking = false`), and `/v1/completions`.

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite:

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **61.1%** raw overall | **62.4%** nuanced adjusted (+1.2)
- **Standout Suites:** `seal_tools` **91.4%**, `gsm8k` **90.0%**, `mmlu_redux` **80.0%** (`multilingual_mmlu` 70.0%, `amc_aime` 60.0%)

## How We Achieved These Improvements

- **Elastic Paged-1024 Full KV & Pure 64-Bit Integer 1M RoPE:** MiMo-V2.6-Pro pairs 60 sliding-window (`SWA-128`) layers with 10 global attention layers (`25 KiB/token/Mac`). Pooling global KV into lazy 1,024-token pages (`25 GiB` virtual for 1M tokens) fits cleanly inside Metal 4 residency budgets with `+0.00 GiB` cold RSS, while replacing floating-point RoPE phase math with exact 64-bit integer modular phase wraps (`pos * K64` mod $2^{64}$, immune to `-ffast-math`) holds cos/sin error below `2.7e-7` past 10M tokens.
- **Lazy Rank-0 Omni Multimodal Sidecar + Sparse TB5 RDMA Broadcast:** Pure-text requests bypass the vendored MLX encoder (`mm_sidecar/`) completely (`+0 ms` boot, `+0 GiB` RSS, untouched decode loop). On the first image, audio, or video request, Rank 0 lazily encodes media embeddings and broadcasts only the sparse BF16 soft tokens per prefill chunk to Rank 1 over 4-rail Thunderbolt 5 RDMA (`<= 3 MiB/rail`), keeping the secondary Mac free of Python/MLX overhead.
- **Cross-Layer Double-Buffered Prompt Reading:** Splitting each prompt chunk into two halves overlaps **99.65%** of inter-Mac Thunderbolt synchronization behind active GPU computation across all 140 attention and expert steps—pushing raw 4K prompt reading to **2,250.9 tokens/s** and live HTTP 16K reading to **1,906.3 tokens/s**.
- **Custom Metal 4.1 Matrix, Sliding-Window & Count-Split Expert Kernels:** Combines head-major sliding-window attention with a count-split router that routes single-token experts through lightweight vector math while batching multi-token experts onto matrix acceleration hardware—cutting expert GPU time by up to **40%** at medium batch sizes.
- **Speculative Decoding (`DFlash` Tree + Escalating Prompt Lookup) & Secondary GPU Keepalive:** Runs the bundled 5-layer `DFlash` parallel drafter locally in 4-bit weights with exact lossless rejection sampling and escalating prompt lookup (**143.6 tokens/s** verbatim edits), paired with non-blocking Rank-1 clock keepalives, ping-pong zero-barrier RDMA buffers, and 150x smaller distributed top-candidate sampling.

## Development Methodology

This engine was built and optimized using reusable AI coding-agent playbooks:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Roofline performance modeling, controlled A/B benchmarking, strict memory budgeting, and live accuracy verification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Architectural breakthroughs including cross-layer double-buffered prefill, elastic paged-1024 1M KV, integer modular RoPE, and count-split expert scheduling.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** Native macOS utility for transferring large model checkpoints directly between two Macs over Thunderbolt at 9+ GB/s.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with 990.7 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS RDMA enabled, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.
- **OS & Tools:** macOS 26.2+ (or macOS 27+), Command Line Tools (`clang++ -std=c++20`), `ffmpeg` (for audio/video decoding), and `uv` (Python 3.11+ on the primary Mac).

### Download Model Weights

Download [`XiaomiMiMo/MiMo-V2.6-Pro-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD) onto both Mac Studios (or download once and copy over Thunderbolt with [`tbcp`](https://github.com/dleonard00/tbcp)):

```bash
hf download XiaomiMiMo/MiMo-V2.6-Pro-MOPD --local-dir "$HOME/models/MiMo-V2.6-Pro-MOPD"
```

### Build & Run

```bash
# Build native server, Metal 4.1 shaders, and worker library
./start.sh build

# Create isolated Python environment for the prompt tokenizer helper (Rank 0)
uv sync

# (Optional) Install the vendored omni multimodal sidecar for image/audio/video input (Rank 0 only)
(cd mm_sidecar && uv sync)

# Sync compiled artifacts and shader sources to the second Mac Studio
PEER_HOST=mac-rank1 ./start.sh sync

# Start the dual-Mac server (defaults to full 1,048,576 context + lazy multimodal)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/MiMo-V2.6-Pro-MOPD" \
./start.sh start

# Stop cleanly
PEER_HOST=mac-rank1 ./start.sh stop
```

Key environment variables: `PORT` (default `8124`), `MAX_CTX` (default `1048576`), `MIMO_KV_POOL_TOKENS` (default `1048576`), `SLOTS` (default `16`), `PEER_HOST` (default `mac-rank1`), `MODEL_DIR`, `MM_SIDECAR_DIR` (auto-discovers `./mm_sidecar`), `MIMO_DFLASH_QUANT` (`q4` default or `q8`), `MIMO_RUNTIME_METAL=1` (zero-Xcode runtime shader compilation), and `MIMO_PRO_USE_PYTHON_SERVER=1` (optional FastAPI fallback).

### Quick API Test

```bash
# OpenAI Chat Completions (streaming text)
curl -sN http://127.0.0.1:8124/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mimo-v2.6-pro","messages":[{"role":"user","content":"Write fast doubling Fibonacci in Python."}],"max_tokens":256,"temperature":0.0,"stream":true}'

# OpenAI Legacy Completions
curl -s http://127.0.0.1:8124/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mimo-v2.6-pro","prompt":"Tokyo is the capital city of","max_tokens":16,"temperature":0.0}' | jq .

# Anthropic Messages API (also supports base64 image blocks & tool_use)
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
