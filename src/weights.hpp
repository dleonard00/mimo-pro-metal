#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include "arena.hpp"
#include "safetensors.hpp"

namespace mimo {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

struct MimoConfig {
    static constexpr int VOCAB_SIZE = 152576;
    static constexpr int VOCAB_LOCAL = 76288; // exact VOCAB_SIZE / 2 (TP=2)
    static constexpr int H = 6144;
    static constexpr int DENSE_I_TOTAL = 16384;
    static constexpr int DENSE_I = 8192;      // local per Mac (TP=2)
    static constexpr int NUM_LAYERS = 70;
    static constexpr int SPLIT_LAYER = 35;    // Bank 0: L0..34 (~130 GiB), Bank 1: L35..69+LMH+DF (~135 GiB)
    static constexpr int NUM_FULL_LAYERS = 10;
    static constexpr int NUM_SWA_LAYERS = 60;
    static constexpr float RMS_EPS = 1e-5f;

    // Attention (uniform across all 70 layers! TP=2: 128->64 Q heads, 8->4 KV heads)
    static constexpr int Q_HEADS_TOTAL = 128;
    static constexpr int KV_HEADS_TOTAL = 8;
    static constexpr int Q_HEADS = 64;        // local per Mac (TP=2)
    static constexpr int KV_HEADS = 4;        // local per Mac (TP=2)
    static constexpr int HEAD_DIM = 192;
    static constexpr int V_HEAD_DIM = 128;
    static constexpr int ROPE_DIM = 64;       // int(192 * 0.334)
    static constexpr int SWA_WINDOW = 128;
    static constexpr float FULL_ROPE_THETA = 10000000.0f;
    static constexpr float SWA_ROPE_THETA = 10000.0f;
    static constexpr float V_SCALE = 0.612f;

    static constexpr int Q_DIM = Q_HEADS * HEAD_DIM;            // 12288
    static constexpr int K_DIM = KV_HEADS * HEAD_DIM;           // 768
    static constexpr int V_DIM = KV_HEADS * V_HEAD_DIM;         // 512
    static constexpr int QKV_DIM = Q_DIM + K_DIM + V_DIM;       // 13568 (exact for ALL 70L!)
    static constexpr int O_IN_DIM = Q_HEADS * V_HEAD_DIM;       // 8192

    // MoE (layers 1..69, TP=2 splits MOE_INTER 2048 -> 1024/Mac for 0% load imbalance!)
    static constexpr int NUM_EXPERTS = 384;
    static constexpr int TOP_K = 8;
    static constexpr int MOE_INTER_TOTAL = 2048;
    static constexpr int MOE_INTER = 1024;    // local per Mac (TP=2)

    // DFlash (5 layers, block_size=8, replicated on Rank 0 for 0-RDMA 1-CB drafting!)
    static constexpr int DFLASH_LAYERS = 5;
    static constexpr int DFLASH_BLOCK = 8;
    static constexpr int DFLASH_Q_HEADS = 128;
    static constexpr int DFLASH_KV_HEADS = 8;
    static constexpr int DFLASH_HEAD_DIM = 128;
    static constexpr int DFLASH_Q_DIM = DFLASH_Q_HEADS * DFLASH_HEAD_DIM;   // 16384
    static constexpr int DFLASH_KV_DIM = DFLASH_KV_HEADS * DFLASH_HEAD_DIM; // 1024
    static constexpr int DFLASH_INTER = 16384;
    static constexpr int DFLASH_ROPE_DIM = 64;
    static constexpr int DFLASH_WINDOW = 1024;
    static constexpr float DFLASH_ROPE_THETA = 10000.0f;
    static constexpr float DFLASH_V_SCALE = 0.612f;
    static constexpr int DFLASH_TARGET_IDS[5] = {0, 15, 31, 47, 69};

    static constexpr bool is_swa_layer(int l) {
        // Full attention layers (10): 0, 7, 15, 23, 31, 39, 47, 55, 62, 69
        return !(l == 0 || l == 7 || l == 15 || l == 23 || l == 31 ||
                 l == 39 || l == 47 || l == 55 || l == 62 || l == 69);
    }
    static constexpr bool is_moe_layer(int l) {
        return l >= 1;
    }
    static constexpr int layer_bank(int l) {
        return (l < SPLIT_LAYER) ? 0 : 1;
    }
};

struct Fp8Linear {
    Slice w; // [N, K] uint8 E4M3FN
    Slice s; // [N >> scale_shift, K >> 7] F32
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t scale_shift = 7; // 7 = 128-row blocks, 6 = 64-row blocks (exact for TP=8->TP=2 QKV!)
    uint32_t n_kb() const { return (K + 127u) >> 7; }
};

struct DenseMlpWeights {
    Fp8Linear gate; // [8192, 6144]
    Fp8Linear up;   // [8192, 6144]
    Fp8Linear down; // [6144, 8192]
};

struct MoeWeights {
    Slice gate_w;    // [384, 6144] BF16 (replicated)
    Slice corr_bias; // [384] F32 (replicated)
    // 384 routed MXFP4 experts, TP=2 split MOE_INTER=1024/Mac:
    // gate/up: [384, 1024, 3072] U8 weights, [384, 1024, 192] U8 scales
    // down:    [384, 6144, 512]  U8 weights, [384, 6144, 32]  U8 scales
    Slice exp_w1_w, exp_w1_s;
    Slice exp_w3_w, exp_w3_s;
    Slice exp_w2_w, exp_w2_s;
};

struct LayerWeights {
    bool is_swa = false;
    bool is_moe = false;
    Slice attn_norm;    // [6144] BF16
    Slice ffn_norm;     // [6144] BF16
    Fp8Linear qkv_proj; // [13568, 6144] FP8 (scale_shift=6)
    Slice o_proj;       // [6144, 8192] BF16 (col-sharded TP=2)
    Slice attn_sink;    // [64] F32 (valid iff is_swa)
    DenseMlpWeights dense_mlp;
    MoeWeights moe;
};

struct Q8Linear {
    Slice w; // Q8_0: [N, K] int8_t; Q4_0: [N, K/2] uint8_t split-nibble
    Slice s; // [N, K/32] uint16 IEEE FP16 scales
    uint32_t N = 0;
    uint32_t K = 0;
    bool is_q4 = false;
};

static inline void quantize_bf16_to_q4_0_rows(
    const uint16_t* src_bf16, uint8_t* dst_w, uint16_t* dst_s,
    size_t row_start, size_t row_end, size_t K
) {
    size_t kg = K >> 5;
    size_t kb = K >> 1;
    for (size_t r = row_start; r < row_end; ++r) {
        const uint16_t* row = src_bf16 + r * K;
        uint8_t* wp = dst_w + r * kb;
        uint16_t* sp = dst_s + r * kg;
        for (size_t g = 0; g < kg; ++g) {
            const uint16_t* blk = row + g * 32;
            float max_pos = 0.0f, min_neg = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(blk[i]);
                vals[i] = v;
                if (v > max_pos) max_pos = v;
                if (v < min_neg) min_neg = v;
            }
            float sc = std::max(max_pos / 7.0f, -min_neg / 8.0f);
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[g] = f32_to_fp16(sc);
            uint8_t* wblk = wp + g * 16;
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < 4; ++j) {
                    int q0 = std::max(-8, std::min(7, (int)std::lrintf(vals[s * 8 + j] * inv_sc)));
                    int q1 = std::max(-8, std::min(7, (int)std::lrintf(vals[s * 8 + j + 4] * inv_sc)));
                    wblk[s * 4 + j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
                }
            }
        }
    }
}

static inline void quantize_bf16_to_q8_0_rows(
    const uint16_t* src_bf16, int8_t* dst_w, uint16_t* dst_s,
    size_t row_start, size_t row_end, size_t K
) {
    size_t kg = K >> 5;
    for (size_t r = row_start; r < row_end; ++r) {
        const uint16_t* row = src_bf16 + r * K;
        int8_t* wp = dst_w + r * K;
        uint16_t* sp = dst_s + r * kg;
        for (size_t g = 0; g < kg; ++g) {
            const uint16_t* blk = row + g * 32;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(blk[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = amax / 127.0f;
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[g] = f32_to_fp16(sc);
            int8_t* wblk = wp + g * 32;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(vals[i] * inv_sc);
                wblk[i] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
    }
}

struct DFlashLayerWeights {
    Slice attn_norm;    // [6144] BF16
    Slice ffn_norm;     // [6144] BF16
    Q8Linear q_proj;    // [16384, 6144]
    Q8Linear k_proj;    // [1024, 6144]
    Q8Linear v_proj;    // [1024, 6144]
    Q8Linear o_proj;    // [6144, 16384]
    Slice q_norm;       // [128] BF16
    Slice k_norm;       // [128] BF16
    Slice attn_sink;    // [128] F32
    Q8Linear gate_proj; // [16384, 6144]
    Q8Linear up_proj;   // [16384, 6144]
    Q8Linear down_proj; // [6144, 16384]
};

struct DFlashWeights {
    bool loaded = false;
    Slice fc;             // [6144, 30720] BF16
    Q8Linear fc_q8;       // [6144, 30720] Q4_0/Q8_0
    Slice hidden_norm;    // [6144] BF16
    Slice norm;           // [6144] BF16
    Slice mask_embedding; // [6144] BF16 (12288 B)
    Q8Linear lm_head_q8;  // [152576, 6144] Q4_0/Q8_0 (full vocab on Rank 0!)
    DFlashLayerWeights layers[MimoConfig::DFLASH_LAYERS];
};

struct MimoWeights {
    Slice embed_tokens; // [152576, 6144] BF16 (replicated, Bank 0)
    Slice lm_head;      // [76288, 6144]  BF16 (vocab-sharded TP=2, Bank 1)
    Slice norm_w;       // [6144] BF16 (Bank 1)
    LayerWeights layers[MimoConfig::NUM_LAYERS];
    DFlashWeights dflash;

    struct CopyJob {
        std::string key;
        void* dst = nullptr;
        size_t expected_bytes = 0; // destination bytes
        enum Kind {
            RAW,           // full tensor copy
            ROW_SLICE,     // contiguous byte range [src_off .. src_off + expected_bytes)
            COL_SLICE_2D,  // 2D matrix [rows, src_row_bytes] -> copy [col_byte_off .. +dst_row_bytes] per row
            BF16_TO_F32,   // contiguous BF16 slice -> F32
        } kind = RAW;
        size_t src_off = 0;       // for ROW_SLICE / BF16_TO_F32
        size_t rows = 0;          // for COL_SLICE_2D
        size_t src_row_bytes = 0; // for COL_SLICE_2D
        size_t dst_row_bytes = 0; // for COL_SLICE_2D
        size_t col_byte_off = 0;  // for COL_SLICE_2D
    };

    struct QkvUnfuseJob {
        std::string key_w;
        std::string key_s;
        void* dst_w = nullptr;
        void* dst_s = nullptr;
    };

    static bool load_mask_embedding_pt(const std::string& path, void* dst, size_t expected_bytes) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, fp) != (size_t)sz) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);
        const char* needle = "mask_embedding/data/0";
        size_t nlen = std::strlen(needle);
        for (size_t i = 0; i + 30 + nlen < buf.size(); ++i) {
            if (buf[i] == 0x50 && buf[i+1] == 0x4B && buf[i+2] == 0x03 && buf[i+3] == 0x04) {
                uint16_t comp = (uint16_t)(buf[i+8] | (buf[i+9] << 8));
                uint32_t csize = (uint32_t)(buf[i+18] | (buf[i+19] << 8) | (buf[i+20] << 16) | (buf[i+21] << 24));
                uint16_t fnlen = (uint16_t)(buf[i+26] | (buf[i+27] << 8));
                uint16_t exlen = (uint16_t)(buf[i+28] | (buf[i+29] << 8));
                if (fnlen == nlen && std::memcmp(buf.data() + i + 30, needle, nlen) == 0) {
                    size_t data_off = i + 30 + fnlen + exlen;
                    if (comp == 0 && (csize == expected_bytes || csize == 0) && data_off + expected_bytes <= buf.size()) {
                        std::memcpy(dst, buf.data() + data_off, expected_bytes);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool load(const std::string& model_dir, int rank, int world_size,
              MetalArena& arena, MMPipeline* first_touch_pso, bool load_dflash = true) {
        if (world_size != 2 || (rank != 0 && rank != 1)) {
            fprintf(stderr, "[weights] mimo-pro-metal requires world_size=2 (got rank=%d world=%d)\n", rank, world_size);
            return false;
        }
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights][r%d] Indexed %zu tensors across %zu shards\n",
                rank, idx.tensors.size(), idx.shard_files.size());

        std::vector<CopyJob> jobs;
        std::vector<QkvUnfuseJob> qkv_jobs;
        jobs.reserve(170000);

        auto req_raw = [&](const std::string& key, size_t nbytes) -> Slice {
            Slice s = arena.alloc(nbytes);
            jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, CopyJob::RAW});
            return s;
        };
        auto req_row_slice = [&](const std::string& key, size_t src_off, size_t nbytes) -> Slice {
            Slice s = arena.alloc(nbytes);
            jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, CopyJob::ROW_SLICE, src_off});
            return s;
        };
        auto req_col_slice = [&](const std::string& key, size_t rows, size_t src_rb, size_t dst_rb, size_t col_off) -> Slice {
            size_t nbytes = rows * dst_rb;
            Slice s = arena.alloc(nbytes);
            jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, CopyJob::COL_SLICE_2D, 0, rows, src_rb, dst_rb, col_off});
            return s;
        };
        auto req_bf16_f32_slice = [&](const std::string& key, size_t elem_off, size_t n_elems) -> Slice {
            Slice s = arena.alloc(n_elems * sizeof(float));
            jobs.push_back(CopyJob{key, s.cpu_ptr, n_elems * sizeof(float), CopyJob::BF16_TO_F32, elem_off * 2});
            return s;
        };

        // ====================================================================
        // BANK 0: embed_tokens + Layers 0..34 (~130 GiB < 240 GiB IOGPU cap!)
        // ====================================================================
        arena.set_bank(0, 134ull << 30);

        embed_tokens = req_raw("model.embed_tokens.weight", (size_t)MimoConfig::VOCAB_SIZE * MimoConfig::H * 2);

        for (int l = 0; l < MimoConfig::NUM_LAYERS; ++l) {
            if (l == MimoConfig::SPLIT_LAYER) {
                // ============================================================
                // BANK 1: Layers 35..69 + norm + lm_head + DFlash (~135 GiB!)
                // ============================================================
                arena.set_bank(1, 140ull << 30);
            }
            auto& L = layers[l];
            L.is_swa = MimoConfig::is_swa_layer(l);
            L.is_moe = MimoConfig::is_moe_layer(l);
            std::string pfx = "model.layers." + std::to_string(l);

            L.attn_norm = req_raw(pfx + ".input_layernorm.weight", (size_t)MimoConfig::H * 2);
            L.ffn_norm  = req_raw(pfx + ".post_attention_layernorm.weight", (size_t)MimoConfig::H * 2);

            // QKV proj: TP=8 fused FP8 [27136, 6144] -> Rank 0 shards 0..3, Rank 1 shards 4..7 -> [13568, 6144] scale_shift=6!
            L.qkv_proj.N = MimoConfig::QKV_DIM; // 13568
            L.qkv_proj.K = MimoConfig::H;       // 6144
            L.qkv_proj.scale_shift = 6u;        // exact 64-row scale blocks (212 x 48)
            L.qkv_proj.w = arena.alloc((size_t)MimoConfig::QKV_DIM * MimoConfig::H);
            L.qkv_proj.s = arena.alloc((size_t)(MimoConfig::QKV_DIM >> 6) * (MimoConfig::H >> 7) * sizeof(float));
            qkv_jobs.push_back(QkvUnfuseJob{
                pfx + ".self_attn.qkv_proj.weight",
                pfx + ".self_attn.qkv_proj.weight_scale_inv",
                L.qkv_proj.w.cpu_ptr,
                L.qkv_proj.s.cpu_ptr
            });

            // o_proj: [6144, 16384] BF16 -> col-sliced [6144, 8192] BF16
            L.o_proj = req_col_slice(
                pfx + ".self_attn.o_proj.weight",
                MimoConfig::H,
                (size_t)MimoConfig::O_IN_DIM * 2 * 2, // 16384 * 2 bytes/row
                (size_t)MimoConfig::O_IN_DIM * 2,     // 8192 * 2 bytes/row
                (size_t)rank * MimoConfig::O_IN_DIM * 2
            );
            if (L.is_swa) {
                L.attn_sink = req_bf16_f32_slice(
                    pfx + ".self_attn.attention_sink_bias",
                    (size_t)rank * MimoConfig::Q_HEADS,
                    MimoConfig::Q_HEADS
                );
            }

            if (!L.is_moe) {
                // Layer 0 Dense MLP (FP8, TP=2: I=16384 -> 8192/rank)
                constexpr size_t DI = MimoConfig::DENSE_I; // 8192
                constexpr size_t H  = MimoConfig::H;       // 6144
                auto load_row_fp8 = [&](const std::string& mp) -> Fp8Linear {
                    Fp8Linear f;
                    f.N = DI; f.K = H; f.scale_shift = 7u;
                    f.w = req_row_slice(mp + ".weight", (size_t)rank * DI * H, DI * H);
                    size_t sb = (DI >> 7) * (H >> 7) * sizeof(float);
                    f.s = req_row_slice(mp + ".weight_scale_inv", (size_t)rank * sb, sb);
                    return f;
                };
                L.dense_mlp.gate = load_row_fp8(pfx + ".mlp.gate_proj");
                L.dense_mlp.up   = load_row_fp8(pfx + ".mlp.up_proj");

                // down_proj: [6144, 16384] -> col-sliced [6144, 8192], scale [48, 128] -> col-sliced [48, 64]
                L.dense_mlp.down.N = H; L.dense_mlp.down.K = DI; L.dense_mlp.down.scale_shift = 7u;
                L.dense_mlp.down.w = req_col_slice(
                    pfx + ".mlp.down_proj.weight",
                    H, MimoConfig::DENSE_I_TOTAL, DI, (size_t)rank * DI
                );
                L.dense_mlp.down.s = req_col_slice(
                    pfx + ".mlp.down_proj.weight_scale_inv",
                    H >> 7, (MimoConfig::DENSE_I_TOTAL >> 7) * sizeof(float),
                    (DI >> 7) * sizeof(float), (size_t)rank * (DI >> 7) * sizeof(float)
                );
            } else {
                // Layers 1..69 MoE: 384 MXFP4 experts, TP=2 split MOE_INTER=2048 -> 1024/rank!
                L.moe.gate_w    = req_raw(pfx + ".mlp.gate.weight", (size_t)MimoConfig::NUM_EXPERTS * MimoConfig::H * 2);
                L.moe.corr_bias = req_raw(pfx + ".mlp.gate.e_score_correction_bias", (size_t)MimoConfig::NUM_EXPERTS * sizeof(float));

                constexpr size_t E  = MimoConfig::NUM_EXPERTS;     // 384
                constexpr size_t MI = MimoConfig::MOE_INTER;       // 1024 (local)
                constexpr size_t H  = MimoConfig::H;               // 6144
                constexpr size_t w13_e = MI * (H / 2);             // 1024 * 3072 = 3,145,728 B
                constexpr size_t s13_e = MI * (H / 32);            // 1024 * 192  = 196,608 B
                constexpr size_t w2_e  = H * (MI / 2);             // 6144 * 512  = 3,145,728 B
                constexpr size_t s2_e  = H * (MI / 32);            // 6144 * 32   = 196,608 B

                L.moe.exp_w1_w = arena.alloc(E * w13_e);
                L.moe.exp_w1_s = arena.alloc(E * s13_e);
                L.moe.exp_w3_w = arena.alloc(E * w13_e);
                L.moe.exp_w3_s = arena.alloc(E * s13_e);
                L.moe.exp_w2_w = arena.alloc(E * w2_e);
                L.moe.exp_w2_s = arena.alloc(E * s2_e);

                for (size_t e = 0; e < E; ++e) {
                    std::string ep = pfx + ".mlp.experts." + std::to_string(e);
                    // gate & up: contiguous row slice [rank*1024 .. +1024]
                    jobs.push_back({ep + ".gate_proj.weight",       (uint8_t*)L.moe.exp_w1_w.cpu_ptr + e * w13_e, w13_e, CopyJob::ROW_SLICE, (size_t)rank * w13_e});
                    jobs.push_back({ep + ".gate_proj.weight_scale", (uint8_t*)L.moe.exp_w1_s.cpu_ptr + e * s13_e, s13_e, CopyJob::ROW_SLICE, (size_t)rank * s13_e});
                    jobs.push_back({ep + ".up_proj.weight",         (uint8_t*)L.moe.exp_w3_w.cpu_ptr + e * w13_e, w13_e, CopyJob::ROW_SLICE, (size_t)rank * w13_e});
                    jobs.push_back({ep + ".up_proj.weight_scale",   (uint8_t*)L.moe.exp_w3_s.cpu_ptr + e * s13_e, s13_e, CopyJob::ROW_SLICE, (size_t)rank * s13_e});
                    // down: 2D col slice [6144, rank*512 .. +512] and scales [6144, rank*32 .. +32]
                    jobs.push_back({ep + ".down_proj.weight",       (uint8_t*)L.moe.exp_w2_w.cpu_ptr + e * w2_e,  w2_e,  CopyJob::COL_SLICE_2D, 0, H, MI, MI / 2, (size_t)rank * (MI / 2)});
                    jobs.push_back({ep + ".down_proj.weight_scale", (uint8_t*)L.moe.exp_w2_s.cpu_ptr + e * s2_e,  s2_e,  CopyJob::COL_SLICE_2D, 0, H, MI / 16, MI / 32, (size_t)rank * (MI / 32)});
                }
            }
        }

        // Final norm & TP=2 vocab-sharded lm_head (Bank 1!)
        norm_w = req_raw("model.norm.weight", (size_t)MimoConfig::H * 2);
        lm_head = req_row_slice(
            "lm_head.weight",
            (size_t)rank * MimoConfig::VOCAB_LOCAL * MimoConfig::H * 2,
            (size_t)MimoConfig::VOCAB_LOCAL * MimoConfig::H * 2
        );

        // ====================================================================
        // DFlash 5L + Draft Full-Vocab lm_head (Rank 0 ONLY, Bank 1 -> ZERO RDMA!)
        // ====================================================================
        SafetensorsIndex df_idx;
        std::vector<CopyJob> df_jobs;
        struct DfQ8Job { std::string key; Q8Linear* dst = nullptr; };
        std::vector<DfQ8Job> df_q8_jobs;
        bool df_q4_body = true;
        bool df_q4_head = true;
        if (const char* env_q = std::getenv("MIMO_DFLASH_QUANT")) {
            if (std::strcmp(env_q, "q8") == 0) { df_q4_body = false; df_q4_head = false; }
            else if (std::strcmp(env_q, "q4_body") == 0) { df_q4_body = true; df_q4_head = false; }
            else if (std::strcmp(env_q, "q4") == 0) { df_q4_body = true; df_q4_head = true; }
        }
        if (load_dflash && rank == 0) {
            std::string df_file = model_dir + "/dflash/dflash_draft_model.safetensors";
            if (df_idx.parse_shard_header(df_file)) {
                auto req_df = [&](const std::string& key, size_t nbytes, CopyJob::Kind kind = CopyJob::RAW) -> Slice {
                    Slice s = arena.alloc(nbytes);
                    df_jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, kind});
                    return s;
                };
                auto alloc_df = [&](uint32_t N, uint32_t K, bool is_q4) -> Q8Linear {
                    Q8Linear q;
                    q.N = N; q.K = K; q.is_q4 = is_q4;
                    q.w = arena.alloc(is_q4 ? ((size_t)N * (K >> 1)) : ((size_t)N * K));
                    q.s = arena.alloc((size_t)N * (K >> 5) * sizeof(uint16_t));
                    return q;
                };
                dflash.fc             = req_df("fc.weight", (size_t)MimoConfig::H * (5 * MimoConfig::H) * 2);
                dflash.fc_q8          = alloc_df(MimoConfig::H, 5 * MimoConfig::H, df_q4_body);
                dflash.hidden_norm    = req_df("hidden_norm.weight", (size_t)MimoConfig::H * 2);
                dflash.norm           = req_df("norm.weight", (size_t)MimoConfig::H * 2);
                dflash.mask_embedding = arena.alloc((size_t)MimoConfig::H * 2);
                dflash.lm_head_q8     = alloc_df(MimoConfig::VOCAB_SIZE, MimoConfig::H, df_q4_head);
                for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                    auto& DL = dflash.layers[i];
                    std::string pfx = "layers." + std::to_string(i);
                    DL.attn_norm = req_df(pfx + ".input_layernorm.weight", (size_t)MimoConfig::H * 2);
                    DL.ffn_norm  = req_df(pfx + ".post_attention_layernorm.weight", (size_t)MimoConfig::H * 2);
                    DL.q_proj    = alloc_df(MimoConfig::DFLASH_Q_DIM,  MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.q_proj.weight", &DL.q_proj});
                    DL.k_proj    = alloc_df(MimoConfig::DFLASH_KV_DIM, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.k_proj.weight", &DL.k_proj});
                    DL.v_proj    = alloc_df(MimoConfig::DFLASH_KV_DIM, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.v_proj.weight", &DL.v_proj});
                    DL.o_proj    = alloc_df(MimoConfig::H, MimoConfig::DFLASH_Q_DIM,  df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.o_proj.weight", &DL.o_proj});
                    DL.q_norm    = req_df(pfx + ".self_attn.q_norm.weight", (size_t)MimoConfig::DFLASH_HEAD_DIM * 2);
                    DL.k_norm    = req_df(pfx + ".self_attn.k_norm.weight", (size_t)MimoConfig::DFLASH_HEAD_DIM * 2);
                    DL.attn_sink = req_df(pfx + ".self_attn.attention_sink_bias", (size_t)MimoConfig::DFLASH_Q_HEADS * sizeof(float), CopyJob::BF16_TO_F32);
                    DL.gate_proj = alloc_df(MimoConfig::DFLASH_INTER, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.gate_proj.weight", &DL.gate_proj});
                    DL.up_proj   = alloc_df(MimoConfig::DFLASH_INTER, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.up_proj.weight",   &DL.up_proj});
                    DL.down_proj = alloc_df(MimoConfig::H, MimoConfig::DFLASH_INTER, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.down_proj.weight", &DL.down_proj});
                }
                dflash.loaded = true;
            } else {
                fprintf(stderr, "[weights][r0] WARNING: dflash/dflash_draft_model.safetensors not found\n");
            }
        }

        // GPU first-touch page striping across all weight slabs BEFORE CPU pread!
        fprintf(stderr, "[weights][r%d] Allocated %.2f GiB across %zu slabs (2-Bank Split-Queue); running GPU first-touch...\n",
                rank, (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), arena.num_slabs());
        arena.commit_and_first_touch(first_touch_pso);

        // Group main jobs by shard file for optimal sequential Direct-DMA pread across 16 threads
        std::unordered_map<std::string, std::vector<const CopyJob*>> by_shard;
        for (const auto& j : jobs) {
            auto it = idx.tensors.find(j.key);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights][r%d] MISSING tensor: %s\n", rank, j.key.c_str());
                return false;
            }
            by_shard[it->second.file_path].push_back(&j);
        }

        std::vector<std::string> shards;
        shards.reserve(by_shard.size());
        for (auto& kv : by_shard) {
            std::sort(kv.second.begin(), kv.second.end(), [&](const CopyJob* a, const CopyJob* b) {
                return idx.tensors.at(a->key).file_offset < idx.tensors.at(b->key).file_offset;
            });
            shards.push_back(kv.first);
        }

        std::atomic<size_t> next_shard{0};
        std::atomic<bool> failed{false};
        const int n_threads = 16;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);

        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
                std::vector<uint8_t> tmp_buf;
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t si = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (si >= shards.size()) break;
                    const std::string& path = shards[si];
                    int fd = ::open(path.c_str(), O_RDONLY);
                    if (fd < 0) { failed.store(true); break; }
                    SafetensorsIndex::configure_direct_io(fd);
                    for (const CopyJob* j : by_shard[path]) {
                        const TensorInfo& ti = idx.tensors.at(j->key);
                        if (j->kind == CopyJob::RAW) {
                            if (ti.nbytes != j->expected_bytes) {
                                fprintf(stderr, "[weights] Size mismatch %s: got %llu expected %zu\n",
                                        j->key.c_str(), (unsigned long long)ti.nbytes, j->expected_bytes);
                                failed.store(true); break;
                            }
                            if (!SafetensorsIndex::pread_exact(fd, j->dst, ti.nbytes, ti.file_offset, bounce)) {
                                failed.store(true); break;
                            }
                        } else if (j->kind == CopyJob::ROW_SLICE) {
                            if (j->src_off + j->expected_bytes > ti.nbytes) {
                                fprintf(stderr, "[weights] ROW_SLICE OOB %s\n", j->key.c_str());
                                failed.store(true); break;
                            }
                            if (!SafetensorsIndex::pread_exact(fd, j->dst, j->expected_bytes, ti.file_offset + j->src_off, bounce)) {
                                failed.store(true); break;
                            }
                        } else if (j->kind == CopyJob::COL_SLICE_2D) {
                            if (ti.nbytes != j->rows * j->src_row_bytes) {
                                fprintf(stderr, "[weights] COL_SLICE size mismatch %s: got %llu expected %zu\n",
                                        j->key.c_str(), (unsigned long long)ti.nbytes, j->rows * j->src_row_bytes);
                                failed.store(true); break;
                            }
                            tmp_buf.resize(ti.nbytes);
                            if (!SafetensorsIndex::pread_exact(fd, tmp_buf.data(), ti.nbytes, ti.file_offset, bounce)) {
                                failed.store(true); break;
                            }
                            uint8_t* dst_p = static_cast<uint8_t*>(j->dst);
                            for (size_t r = 0; r < j->rows; ++r) {
                                std::memcpy(dst_p + r * j->dst_row_bytes,
                                            tmp_buf.data() + r * j->src_row_bytes + j->col_byte_off,
                                            j->dst_row_bytes);
                            }
                        } else if (j->kind == CopyJob::BF16_TO_F32) {
                            size_t n_el = j->expected_bytes / sizeof(float);
                            tmp_buf.resize(n_el * 2);
                            if (!SafetensorsIndex::pread_exact(fd, tmp_buf.data(), n_el * 2, ti.file_offset + j->src_off, bounce)) {
                                failed.store(true); break;
                            }
                            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(tmp_buf.data());
                            float* dst_f = static_cast<float*>(j->dst);
                            for (size_t i = 0; i < n_el; ++i) dst_f[i] = bf16_to_f32(src16[i]);
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& w : workers) w.join();
        if (failed.load()) return false;

        // Unfuse TP=8 QKV projections -> local TP=2 half (4 shards: r=0..3 for rank 0, r=4..7 for rank 1)
        // Exact contiguous [Q(12288), K(768), V(512)] FP8 with 64-row scale grid [212, 48]!
        {
            std::atomic<size_t> qidx{0};
            std::atomic<bool> qfail{false};
            std::vector<std::thread> qw;
            for (int t = 0; t < 8; ++t) {
                qw.emplace_back([&]() {
                    SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
                    constexpr size_t K = MimoConfig::H;       // 6144
                    constexpr size_t KB = K / 128;            // 48
                    constexpr int LOCAL_SHARDS = 4;           // half of TP=8
                    constexpr size_t q_r = 16 * 192;          // 3072
                    constexpr size_t k_r = 1 * 192;           // 192
                    constexpr size_t v_r = 1 * 128;           // 128
                    constexpr size_t shard = q_r + k_r + v_r; // 3392
                    constexpr size_t s_per_shard = 27;        // ceil(3392 / 128)
                    constexpr size_t half_w_bytes = LOCAL_SHARDS * shard * K;
                    constexpr size_t half_s_floats = LOCAL_SHARDS * s_per_shard * KB;
                    std::vector<uint8_t> raw_w(half_w_bytes);
                    std::vector<float> raw_s(half_s_floats);
                    while (!qfail.load(std::memory_order_relaxed)) {
                        size_t qi = qidx.fetch_add(1, std::memory_order_relaxed);
                        if (qi >= qkv_jobs.size()) break;
                        const auto& qj = qkv_jobs[qi];
                        auto itw = idx.tensors.find(qj.key_w);
                        auto its = idx.tensors.find(qj.key_s);
                        if (itw == idx.tensors.end() || its == idx.tensors.end()) { qfail.store(true); break; }
                        const TensorInfo& tw = itw->second;
                        const TensorInfo& ts = its->second;
                        int fdw = ::open(tw.file_path.c_str(), O_RDONLY);
                        SafetensorsIndex::configure_direct_io(fdw);
                        bool ok = SafetensorsIndex::pread_exact(fdw, raw_w.data(), half_w_bytes, tw.file_offset + (size_t)rank * half_w_bytes, bounce);
                        ::close(fdw);
                        int fds = ::open(ts.file_path.c_str(), O_RDONLY);
                        SafetensorsIndex::configure_direct_io(fds);
                        ok = ok && SafetensorsIndex::pread_exact(fds, raw_s.data(), half_s_floats * sizeof(float), ts.file_offset + (size_t)rank * half_s_floats * sizeof(float), bounce);
                        ::close(fds);
                        if (!ok) { qfail.store(true); break; }

                        constexpr size_t q_tot = LOCAL_SHARDS * q_r; // 12288
                        constexpr size_t k_tot = LOCAL_SHARDS * k_r; // 768
                        uint8_t* dw = static_cast<uint8_t*>(qj.dst_w);
                        float* ds = static_cast<float*>(qj.dst_s);
                        for (int r = 0; r < LOCAL_SHARDS; ++r) {
                            const uint8_t* rw = raw_w.data() + (size_t)r * shard * K;
                            const float* rs = raw_s.data() + (size_t)r * s_per_shard * KB;
                            std::memcpy(dw + (size_t)r * q_r * K, rw, q_r * K);
                            std::memcpy(dw + (q_tot + (size_t)r * k_r) * K, rw + q_r * K, k_r * K);
                            std::memcpy(dw + (q_tot + k_tot + (size_t)r * v_r) * K, rw + (q_r + k_r) * K, v_r * K);

                            // Exact 64-row scale blocks: Q=48 half-blocks, K=3 half-blocks, V=2 half-blocks
                            for (size_t hb = 0; hb < 48; ++hb) {
                                std::memcpy(ds + ((size_t)r * 48 + hb) * KB, rs + (hb / 2) * KB, KB * sizeof(float));
                            }
                            std::memcpy(ds + (192 + (size_t)r * 3 + 0) * KB, rs + 24 * KB, KB * sizeof(float));
                            std::memcpy(ds + (192 + (size_t)r * 3 + 1) * KB, rs + 24 * KB, KB * sizeof(float));
                            std::memcpy(ds + (192 + (size_t)r * 3 + 2) * KB, rs + 25 * KB, KB * sizeof(float));
                            std::memcpy(ds + (204 + (size_t)r * 2 + 0) * KB, rs + 25 * KB, KB * sizeof(float));
                            std::memcpy(ds + (204 + (size_t)r * 2 + 1) * KB, rs + 26 * KB, KB * sizeof(float));
                        }
                    }
                });
            }
            for (auto& th : qw) th.join();
            if (qfail.load()) return false;
        }

        // Load & Q4_0/Q8_0 quantize DFlash 5L + full-vocab draft lm_head on Rank 0!
        if (dflash.loaded && rank == 0) {
            std::string df_file = model_dir + "/dflash/dflash_draft_model.safetensors";
            int fd = ::open(df_file.c_str(), O_RDONLY);
            if (fd < 0) return false;
            SafetensorsIndex::configure_direct_io(fd);
            SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
            std::vector<uint16_t> tmp_bf16;
            for (const auto& j : df_jobs) {
                auto it = df_idx.tensors.find(j.key);
                if (it == df_idx.tensors.end()) {
                    fprintf(stderr, "[weights] MISSING DFlash tensor: %s\n", j.key.c_str());
                    ::close(fd); return false;
                }
                const TensorInfo& ti = it->second;
                if (j.kind == CopyJob::RAW) {
                    if (!SafetensorsIndex::pread_exact(fd, j.dst, ti.nbytes, ti.file_offset, bounce)) {
                        ::close(fd); return false;
                    }
                } else {
                    size_t n_el = ti.nbytes / 2;
                    tmp_bf16.resize(n_el);
                    if (!SafetensorsIndex::pread_exact(fd, tmp_bf16.data(), ti.nbytes, ti.file_offset, bounce)) {
                        ::close(fd); return false;
                    }
                    float* dst_f = static_cast<float*>(j.dst);
                    for (size_t i = 0; i < n_el; ++i) dst_f[i] = bf16_to_f32(tmp_bf16[i]);
                }
            }
            ::close(fd);

            auto quant_parallel = [&](const uint16_t* src, Q8Linear& dst) {
                const int nt = 16;
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    size_t r0 = (size_t)dst.N * t / nt;
                    size_t r1 = (size_t)dst.N * (t + 1) / nt;
                    ts.emplace_back([&, r0, r1]() {
                        if (dst.is_q4) {
                            quantize_bf16_to_q4_0_rows(src, static_cast<uint8_t*>(dst.w.cpu_ptr),
                                                       static_cast<uint16_t*>(dst.s.cpu_ptr), r0, r1, dst.K);
                        } else {
                            quantize_bf16_to_q8_0_rows(src, static_cast<int8_t*>(dst.w.cpu_ptr),
                                                       static_cast<uint16_t*>(dst.s.cpu_ptr), r0, r1, dst.K);
                        }
                    });
                }
                for (auto& th : ts) th.join();
            };
            quant_parallel(static_cast<const uint16_t*>(dflash.fc.cpu_ptr), dflash.fc_q8);

            // Quantize full-vocab lm_head [152576, 6144] for Rank-0 draft head (read full lm_head from shard)
            {
                const TensorInfo& ti_lmh = idx.tensors.at("lm_head.weight");
                std::vector<uint16_t> full_lmh((size_t)MimoConfig::VOCAB_SIZE * MimoConfig::H);
                int fdl = ::open(ti_lmh.file_path.c_str(), O_RDONLY);
                SafetensorsIndex::configure_direct_io(fdl);
                bool ok = SafetensorsIndex::pread_exact(fdl, full_lmh.data(), ti_lmh.nbytes, ti_lmh.file_offset, bounce);
                ::close(fdl);
                if (!ok) return false;
                quant_parallel(full_lmh.data(), dflash.lm_head_q8);
            }

            std::atomic<size_t> qj_idx{0};
            std::atomic<bool> q_fail{false};
            std::vector<std::thread> qworkers;
            for (int t = 0; t < 12; ++t) {
                qworkers.emplace_back([&]() {
                    int qfd = ::open(df_file.c_str(), O_RDONLY);
                    if (qfd < 0) { q_fail.store(true); return; }
                    SafetensorsIndex::configure_direct_io(qfd);
                    SafetensorsIndex::AlignedBounce qb(8u * 1024u * 1024u);
                    std::vector<uint16_t> buf;
                    while (!q_fail.load(std::memory_order_relaxed)) {
                        size_t ji = qj_idx.fetch_add(1, std::memory_order_relaxed);
                        if (ji >= df_q8_jobs.size()) break;
                        const auto& qj = df_q8_jobs[ji];
                        auto it = df_idx.tensors.find(qj.key);
                        if (it == df_idx.tensors.end()) { q_fail.store(true); break; }
                        const TensorInfo& ti = it->second;
                        buf.resize(ti.nbytes / 2);
                        if (!SafetensorsIndex::pread_exact(qfd, buf.data(), ti.nbytes, ti.file_offset, qb)) {
                            q_fail.store(true); break;
                        }
                        if (qj.dst->is_q4) {
                            quantize_bf16_to_q4_0_rows(buf.data(), static_cast<uint8_t*>(qj.dst->w.cpu_ptr),
                                                       static_cast<uint16_t*>(qj.dst->s.cpu_ptr), 0, qj.dst->N, qj.dst->K);
                        } else {
                            quantize_bf16_to_q8_0_rows(buf.data(), static_cast<int8_t*>(qj.dst->w.cpu_ptr),
                                                       static_cast<uint16_t*>(qj.dst->s.cpu_ptr), 0, qj.dst->N, qj.dst->K);
                        }
                    }
                    ::close(qfd);
                });
            }
            for (auto& th : qworkers) th.join();
            if (q_fail.load()) return false;

            if (!load_mask_embedding_pt(model_dir + "/dflash/mask_embedding.pt",
                                        dflash.mask_embedding.cpu_ptr, (size_t)MimoConfig::H * 2)) {
                fprintf(stderr, "[weights] Failed to load dflash/mask_embedding.pt\n");
                return false;
            }
            fprintf(stderr, "[weights][r0] Loaded & quantized DFlash 5L (%s) + full-vocab draft lm_head (%s)\n",
                    df_q4_body ? "Q4_0 ~1.56 GB" : "Q8_0 ~2.94 GB",
                    df_q4_head ? "Q4_0 ~0.53 GB" : "Q8_0 ~1.00 GB");
        }

        return true;
    }
};

} // namespace mimo
