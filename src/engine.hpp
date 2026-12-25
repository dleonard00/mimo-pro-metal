#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "rdma_transport.h"
#include "weights.hpp"

namespace mimo {

using ergo::MetalArena;
using ergo::Slice;

// Parameter structs matching Metal shaders exactly
struct EmbedParams { uint32_t B, H; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct VecAddParams { uint32_t count; };
struct Fp8GemvParams { uint32_t B, N, K, n_kb, scale_shift, flags; };
struct Bf16GemvParams { uint32_t B, N, K, flags; };
struct Q8NaxParams { uint32_t M, N, K, flags; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct RouterParams { uint32_t B, E, H, top_k; };
struct MoeMxfp4Params { uint32_t B, top_k, N, K; };
struct MoeCombineAddParams { uint32_t B, D, top_k; };
struct QkvPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, v_dim, qkv_dim, cache_cap, is_swa, q_head_major;
    uint32_t slot_stride_k, slot_stride_v, tree_row, tree_kv_pos, max_pages_per_slot;
    float rope_base, v_scale;
};
struct GqaDecodeParams {
    uint32_t B, q_heads, kv_heads, head_dim, v_dim, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v, tree_row, tree_kv_pos, max_pages_per_slot;
    float scale;
};
struct Fp8NaxParams { uint32_t M, N, K, n_kb, scale_shift, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
struct PairElemParams { uint32_t n; };
struct MoeBucketBuildParams { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_down, tile_m; };
struct MoeBucketNaxParams { uint32_t top_k, N, K, tile_m; };
struct GqaPrefillParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v, max_pages_per_slot;
    float scale;
};
struct RouterBucketsParams { uint32_t B, E, top_k, n_tiles_gu, n_tiles_down, tile_m; };
struct DFlashConcatParams { uint32_t B, H; };
struct DFlashHeadPrepParams {
    uint32_t B, n_heads, start_pos, write_kv, ring_cap;
    float eps, rope_base, v_scale;
};
struct DFlashAttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
struct DFlashBatchHeadPrepParams { uint32_t B_streams, q_per_stream, n_heads, ring_cap; float eps, rope_base, v_scale; };
struct DFlashBatchAttnParams { uint32_t B_streams, q_per_stream, window, ring_cap, slot_stride; float scale; };
struct DFlashGatherDraftParams { uint32_t B_streams, K, H; };
struct MoeBkt128R4Params { uint32_t total_slots, num_experts, tile_m, n_tiles_gu, n_tiles_dn; };
struct MoeSegR4Params { uint32_t top_k, N, K; };
struct Fp8SegR4Params { uint32_t B, N, K, n_kb, scale_shift, flags; };
struct Fp8SkBn32R4Params { uint32_t B, N, K, n_kb, scale_shift, sk, flags; };
struct Bf16SkR4Params { int32_t M, N, K; uint32_t sk; };
struct SplitKReduceR4Params { uint32_t B, N, sk, flags; };
struct MoeVerifyR4Params { uint32_t top_k, N, K, tile_m; };
struct CandExtractParams { uint32_t B, V, chunks, max_cands, id_offset; float delta; };
struct GqaSplitKVR5Params {
    uint32_t B, start_pos, slot, q_heads, kv_heads, cache_cap, num_splits;
    uint32_t slot_stride_k, slot_stride_v, max_pages_per_slot;
    float scale;
};
struct GatherRowsParams { uint32_t K, H; };
struct RouterBktSplitR6Params {
    uint32_t B, E, top_k, split_thresh, hi_tile_off;
    uint32_t lo_gu_tiles, lo_dn_tiles, hi_gu_tiles, hi_dn_tiles;
};
struct MoeNax16R6Params { uint32_t top_k, N, K, hi_tile_off; };
struct DFlashConcatBatchR6Params { uint32_t B_tot, H; };
struct DFlashIngestBatchR6Params {
    uint32_t B_tot, n_heads, ring_cap, slot_stride;
    float eps, rope_base, v_scale;
};

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

struct LocalArgmaxEntry {
    int32_t tok;
    float val;
    float sum;
    float pad;
};

// Compact RPC control message broadcast from Rank 0 -> Rank 1 over TCP side-channel (0% idle CPU!)
enum RpcOp : uint32_t {
    RPC_FWD_SINGLE     = 1,
    RPC_FWD_BATCH      = 2,
    RPC_RESET_SLOT     = 3,
    RPC_SAVE_PREFIX    = 4,
    RPC_RESTORE_PREFIX = 5,
    RPC_FIXUP_TREE     = 6,
    RPC_WARM_GPU       = 7,
    RPC_FWD_BATCH_PF   = 8,
    RPC_APPEND_PAGES   = 9,
    RPC_FWD_SINGLE_MM  = 10,
    RPC_SHUTDOWN       = 99,
};

struct RpcMsg {
    uint32_t op = 0;
    uint32_t B = 0;
    int32_t slot = 0;
    uint32_t start_pos = 0;
    uint32_t flags = 0; // bit0=compute_all_logits, bit1=gather_full_logits, bit2=capture_dflash_h(r0 only)
    uint32_t extra = 0; // snap_idx, restore_len, tree_row, fixup dst_pos, or gather_K
    uint32_t extra2 = 0; // restore_len, tree_kv_pos, or fixup src_pos
    uint32_t extra3 = 0; // tree_pos
    float cand_temp = 0.0f; // >0 => TP=2 GPU batched candidate extraction (150x less RDMA!)
    int32_t tok_ids[64] = {};
    int32_t slot_ids[64] = {};
    uint32_t pos_ids[64] = {};
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens; // only populated on rank 0
    uint32_t len = 0;
    // Full layers (10): [10][4 * len * 192] K + [10][4 * len * 128] V (local 4 KV heads!)
    std::vector<std::vector<uint16_t>> full_k;
    std::vector<std::vector<uint16_t>> full_v;
    // SWA layers (60): last min(len, 256) entries
    uint32_t swa_len = 0;
    std::vector<std::vector<uint16_t>> swa_k;
    std::vector<std::vector<uint16_t>> swa_v;
    // DFlash (5 layers, Rank 0 only): last min(len, 1024) entries
    uint32_t df_len = 0;
    std::vector<std::vector<uint16_t>> df_k;
    std::vector<std::vector<uint16_t>> df_v;
};

class MimoEngine {
public:
    static constexpr uint32_t MAX_SLOTS = 16;
    static constexpr uint32_t SWA_RING = 8192;
    static constexpr uint32_t DFLASH_RING = 1024;
    static constexpr uint32_t PREFILL_CHUNK = 4224;
    static constexpr uint32_t MAX_VERIFY_B = 64;
    static constexpr uint32_t CAND_MAX = 256;
    static constexpr uint32_t HI_TILE_OFF = 2048;
    static constexpr uint32_t KV_PAGE_SIZE = 1024;
    static constexpr uint32_t KV_PAGE_SHIFT = 10;
    static constexpr uint32_t KV_PAGE_MASK = KV_PAGE_SIZE - 1u;
    static constexpr uint32_t MAX_PREFIX_SNAP_TOKENS = 65536;
    static constexpr uint32_t MAX_PREFIX_CACHE_TOTAL_TOKENS = 131072;

    MimoEngine() = default;
    ~MimoEngine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        if (rank_ == 0 && rdma_ && !shutdown_sent_) {
            RpcMsg msg{};
            msg.op = RPC_SHUTDOWN;
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            shutdown_sent_ = true;
        }
        mm_residency_release(ctx_);
        if (at_ring_[0]) { mm_argtable_destroy(at_ring_[0]); at_ring_[0] = nullptr; }
        if (at_ring_[1]) { mm_argtable_destroy(at_ring_[1]); at_ring_[1] = nullptr; }
        if (at_ring_[2]) { mm_argtable_destroy(at_ring_[2]); at_ring_[2] = nullptr; }
        at_ = nullptr;
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch_); dp(p_embed_); dp(p_rms_norm_); dp(p_vec_add_); dp(p_vec_add_rms_norm_);
        dp(p_fp8_b1_); dp(p_fp8_gu_b1_); dp(p_fp8_mb_); dp(p_fp8_mb_hi_); dp(p_fp8_gu_mb_);
        dp(p_bf16_b1_); dp(p_bf16_mb_); dp(p_bf16_mb_hi_); dp(p_bf16_gu_mb_);
        dp(p_q8_nax_); dp(p_q8_gu_nax_);
        dp(p_q8_nax_gemm_); dp(p_q8_gu_nax_gemm_);
        dp(p_q4_mb_); dp(p_q4_mb_2r_); dp(p_q4_gu_mb_);
        dp(p_q4_nax_gemm_); dp(p_q4_gu_nax_gemm_);
        dp(p_argmax1_); dp(p_argmax2_); dp(p_argmax2_local_); dp(p_router_topk_); dp(p_router_topk_buckets_);
        dp(p_moe_gu_mb_); dp(p_moe_down_mb_); dp(p_moe_combine_add_); dp(p_moe_combine_partial_);
        dp(p_qkv_prep_); dp(p_gqa_decode_);
        dp(p_fp8_nax_); dp(p_bf16_nax_); dp(p_silu_pair_);
        dp(p_moe_buckets_); dp(p_moe_bkt_gu_); dp(p_moe_bkt_down_);
        dp(p_moe_ver_gu_); dp(p_moe_ver_down_); dp(p_gqa_prefill_); dp(p_gqa_prefill_full_);
        dp(p_df_concat5_); dp(p_df_qk_prep_); dp(p_df_v_prep_); dp(p_df_sdpa_);
        dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_gather_draft_);
        dp(p_moe_bkt128_r4_); dp(p_moe_up_seg128_r4_); dp(p_moe_dn_seg128_r4_);
        dp(p_fp8_seg128_r4_); dp(p_fp8_sk_m16_r4_); dp(p_fp8_sk_m32_r4_); dp(p_fp8_sk_m64_r4_);
        dp(p_bf16_sk_m16_r4_); dp(p_bf16_sk_m32_r4_); dp(p_bf16_sk_m64_r4_); dp(p_sk_reduce_r4_);
        dp(p_moe_ver_gu_r4_); dp(p_moe_ver_dn_r4_); dp(p_gqa_prefill_full_r4_);
        dp(p_cand_max_r4_); dp(p_cand_filter_r4_); dp(p_bf16_swiz_64x128_r4_);
        dp(p_argmax_top2_1_); dp(p_argmax_top2_2_);
        dp(p_gqa_full_bk128_r5_); dp(p_gqa_full_skv_bk128_r5_); dp(p_gqa_full_skv_red_r5_);
        dp(p_gqa_swa_direct_r5_); dp(p_gather_rows_r5_);
        dp(p_router_bkt_split_r6_); dp(p_moe_nax16_db_gu_r6_); dp(p_moe_nax16_db_dn_r6_);
        dp(p_df_concat5_batch_r6_); dp(p_df_qk_ingest_batch_r6_); dp(p_df_v_ingest_batch_r6_);
        dp(p_q4_nax_bm64_r6_); dp(p_q4_gu_nax_bm64_r6_); dp(p_q8_nax_bm64_r6_);
        kv_arena_.reset();
        if (rdma_send_mm_[0]) { mm_buf_free(ctx_, rdma_send_mm_[0]); rdma_send_mm_[0] = nullptr; }
        if (rdma_send_mm_[1]) { mm_buf_free(ctx_, rdma_send_mm_[1]); rdma_send_mm_[1] = nullptr; }
        w_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
        if (rdma_ && owns_rdma_) {
            rdma_destroy(rdma_);
            rdma_ = nullptr;
        }
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              int rank, int world_size, RdmaContext* rdma, bool owns_rdma,
              uint32_t max_ctx = 1048576, bool load_dflash = true, uint32_t num_slots = MAX_SLOTS) {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        rank_ = rank;
        world_size_ = world_size;
        rdma_ = rdma;
        owns_rdma_ = owns_rdma;
        max_ctx_ = ((std::max<uint32_t>(max_ctx, KV_PAGE_SIZE) + KV_PAGE_MASK) & ~KV_PAGE_MASK);
        num_slots_ = std::min(num_slots, MAX_SLOTS);
        max_pages_per_slot_ = max_ctx_ >> KV_PAGE_SHIFT;

        // Elastic Paged-1024 Full-KV Pool sizing:
        // Keeps Bank 1 (~137 GiB) + Shared Residency (~45.25 GiB at 1M pool) <= 185 GiB (< 240 GiB IOGPU cap!),
        // while delivering FULL 1,048,576 native context with +0.00 GiB cold RSS (lazy page fault on demand!).
        uint64_t def_pool_toks = std::min<uint64_t>(
            (uint64_t)num_slots_ * max_ctx_,
            std::max<uint64_t>(max_ctx_, 1048576ull)
        );
        if (const char* env_pool = std::getenv("MIMO_KV_POOL_TOKENS")) {
            uint64_t v = std::strtoull(env_pool, nullptr, 10);
            if (v >= max_ctx_) def_pool_toks = v;
        }
        kv_pool_tokens_ = (uint32_t)((def_pool_toks + KV_PAGE_MASK) & ~(uint64_t)KV_PAGE_MASK);
        num_pool_pages_ = kv_pool_tokens_ >> KV_PAGE_SHIFT;

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine][r%d] mm_init failed for %s\n", rank_, metallib_path.c_str());
            return false;
        }
        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[engine][r%d] Device: %s (%.1f GiB RAM, Metal4=%u, RDMA rails=%d)\n",
                rank_, di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0),
                di.supports_metal4, rdma_ ? rdma_num_rails(rdma_) : 0);

        auto load_p = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine][r%d] FAILED pipeline: %s\n", rank_, name);
            return p;
        };

        p_first_touch_         = load_p("first_touch_stripe");
        p_embed_               = load_p("embed_gather_bf16");
        p_rms_norm_            = load_p("rms_norm_bf16");
        p_vec_add_             = load_p("vec_add_bf16");
        p_vec_add_rms_norm_    = load_p("vec_add_rms_norm_bf16");
        p_fp8_b1_              = load_p("gemv_fp8_b1");
        p_fp8_gu_b1_           = load_p("gemv_fp8_gate_up_silu_b1");
        p_fp8_mb_              = load_p("gemv_fp8_mb");
        p_fp8_mb_hi_           = load_p("gemv_fp8_mb_hi");
        p_fp8_gu_mb_           = load_p("gemv_fp8_gate_up_silu_mb");
        p_bf16_b1_             = load_p("gemv_bf16_b1");
        p_bf16_mb_             = load_p("gemv_bf16_mb");
        p_bf16_mb_hi_          = load_p("gemv_bf16_mb_hi");
        p_bf16_gu_mb_          = load_p("gemv_bf16_gate_up_silu_mb");
        p_q8_nax_              = load_p("gemv_q8_mb");
        p_q8_gu_nax_           = load_p("gemv_q8_gate_up_silu_mb");
        p_q8_nax_gemm_         = load_p("gemm_q8_nax");
        p_q8_gu_nax_gemm_      = load_p("gemm_q8_gu_silu_nax");
        p_q4_mb_               = load_p("gemv_q4_mb");
        p_q4_mb_2r_            = load_p("gemv_q4_mb_2r_k");
        p_q4_gu_mb_            = load_p("gemv_q4_gate_up_silu_mb");
        p_q4_nax_gemm_         = load_p("gemm_q4_nax");
        p_q4_gu_nax_gemm_      = load_p("gemm_q4_gu_silu_nax");
        p_argmax1_             = load_p("argmax_f32_stage1");
        p_argmax2_             = load_p("argmax_f32_stage2");
        p_argmax2_local_       = load_p("argmax_f32_stage2_local");
        p_router_topk_         = load_p("mimo_router_topk_select");
        p_router_topk_buckets_ = load_p("mimo_router_topk_and_buckets");
        p_moe_gu_mb_           = load_p("moe_mxfp4_gate_up_silu_mb");
        p_moe_down_mb_         = load_p("moe_mxfp4_down_mb");
        p_moe_combine_add_     = load_p("moe_combine_add_bf16");
        p_moe_combine_partial_ = load_p("moe_combine_partial_bf16");
        p_qkv_prep_            = load_p("mimo_qkv_rope_kv_write");
        p_gqa_decode_          = load_p("mimo_gqa_decode_sdpa");
        p_fp8_nax_             = load_p("gemm_fp8_nax");
        p_bf16_nax_            = load_p("gemm_bf16_nax");
        p_silu_pair_           = load_p("silu_pair_bf16");
        p_moe_buckets_         = load_p("moe_build_buckets");
        p_moe_bkt_gu_          = load_p("moe_mxfp4_bucket_gu_silu");
        p_moe_bkt_down_        = load_p("moe_mxfp4_bucket_down");
        p_moe_ver_gu_          = load_p("moe_mxfp4_verify_gu_silu");
        p_moe_ver_down_        = load_p("moe_mxfp4_verify_down");
        p_gqa_prefill_         = load_p("mimo_gqa_prefill_nax");
        p_gqa_prefill_full_    = load_p("mimo_gqa_prefill_full_nax");
        p_df_concat5_          = load_p("dflash_concat5_bf16");
        p_df_qk_prep_          = load_p("dflash_qk_norm_rope");
        p_df_v_prep_           = load_p("dflash_v_scale_write");
        p_df_sdpa_             = load_p("dflash_noncausal_sdpa");
        p_df_qk_batch_         = load_p("dflash_qk_norm_rope_batch");
        p_df_sdpa_batch_       = load_p("dflash_noncausal_sdpa_batch");
        p_df_gather_draft_     = load_p("dflash_gather_draft_rows");
        p_moe_bkt128_r4_       = load_p("moe_build_buckets_128_r4");
        p_moe_up_seg128_r4_    = load_p("moe_mxfp4_up_seg128_r4");
        p_moe_dn_seg128_r4_    = load_p("moe_mxfp4_dn_seg128_r4");
        p_fp8_seg128_r4_       = load_p("gemm_fp8_seg128_r4");
        p_fp8_sk_m16_r4_       = load_p("gemm_fp8_nax_sk_bn32_m16_r4");
        p_fp8_sk_m32_r4_       = load_p("gemm_fp8_nax_sk_bn32_m32_r4");
        p_fp8_sk_m64_r4_       = load_p("gemm_fp8_nax_sk_bn32_m64_r4");
        p_bf16_sk_m16_r4_      = load_p("gemm_bf16_sk_m16_r4");
        p_bf16_sk_m32_r4_      = load_p("gemm_bf16_sk_m32_r4");
        p_bf16_sk_m64_r4_      = load_p("gemm_bf16_sk_m64_r4");
        p_sk_reduce_r4_        = load_p("splitk_reduce_f32_to_bf16_r4");
        p_moe_ver_gu_r4_       = load_p("moe_mxfp4_verify_gu_silu_r4");
        p_moe_ver_dn_r4_       = load_p("moe_mxfp4_verify_down_r4");
        p_gqa_prefill_full_r4_ = load_p("mimo_gqa_prefill_full_nax_r4");
        p_cand_max_r4_         = load_p("topk_cands_stage1_max");
        p_cand_filter_r4_      = load_p("topk_cands_stage2_filter");
        p_bf16_swiz_64x128_r4_ = load_p("gemm_bf16_nax_swiz_64x128_r4");
        p_argmax_top2_1_       = load_p("argmax_top2_stage1_r4");
        p_argmax_top2_2_       = load_p("argmax_top2_stage2_r4");
        p_gqa_full_bk128_r5_     = load_p("mimo_gqa_prefill_full_bk128_r5");
        p_gqa_full_skv_bk128_r5_ = load_p("mimo_gqa_prefill_full_splitkv_bk128_r5");
        p_gqa_full_skv_red_r5_   = load_p("mimo_gqa_prefill_full_splitkv_reduce_r5");
        p_gqa_swa_direct_r5_     = load_p("mimo_gqa_prefill_swa_direct_r5");
        p_gather_rows_r5_        = load_p("gather_rows_bf16");
        p_router_bkt_split_r6_   = load_p("mimo_router_bkt_split_r6");
        p_moe_nax16_db_gu_r6_    = load_p("mimo_moe_mxfp4_nax16_db_gu");
        p_moe_nax16_db_dn_r6_    = load_p("mimo_moe_mxfp4_nax16_db_dn");
        p_df_concat5_batch_r6_   = load_p("dflash_concat5_batch_r6");
        p_df_qk_ingest_batch_r6_ = load_p("dflash_qk_norm_rope_ingest_batch_r6");
        p_df_v_ingest_batch_r6_  = load_p("dflash_v_scale_write_batch_r6");
        p_q4_nax_bm64_r6_        = load_p("gemm_q4_nax_bm64_r6");
        p_q4_gu_nax_bm64_r6_     = load_p("gemm_q4_gu_silu_nax_bm64_r6");
        p_q8_nax_bm64_r6_        = load_p("gemm_q8_nax_bm64_r6");

        if (!p_first_touch_ || !p_vec_add_rms_norm_ || !p_moe_combine_partial_ || !p_argmax2_local_ ||
            !p_gqa_decode_ || !p_gqa_prefill_ || !p_gqa_prefill_full_ || !p_df_sdpa_ || !p_df_gather_draft_ ||
            !p_moe_up_seg128_r4_ || !p_moe_dn_seg128_r4_ || !p_fp8_seg128_r4_ || !p_gqa_prefill_full_r4_ ||
            !p_moe_ver_gu_r4_ || !p_moe_ver_dn_r4_ || !p_cand_filter_r4_ || !p_bf16_swiz_64x128_r4_ ||
            !p_argmax_top2_1_ || !p_argmax_top2_2_ ||
            !p_gqa_full_bk128_r5_ || !p_gqa_full_skv_bk128_r5_ || !p_gqa_full_skv_red_r5_ || !p_gqa_swa_direct_r5_ || !p_gather_rows_r5_ ||
            !p_router_bkt_split_r6_ || !p_moe_nax16_db_gu_r6_ || !p_moe_nax16_db_dn_r6_ ||
            !p_df_concat5_batch_r6_ || !p_df_qk_ingest_batch_r6_ || !p_df_v_ingest_batch_r6_ ||
            !p_fp8_sk_m64_r4_ || !p_bf16_sk_m64_r4_ ||
            !p_q4_nax_bm64_r6_ || !p_q4_gu_nax_bm64_r6_ || !p_q8_nax_bm64_r6_) {
            return false;
        }
        at_ring_[0] = mm_argtable_create(ctx_, 16);
        at_ring_[1] = mm_argtable_create(ctx_, 16);
        at_ring_[2] = mm_argtable_create(ctx_, 16);
        at_ = at_ring_[0];

        // 2-Bank Split-Queue weight arena (~130 GiB Bank 0 + ~135 GiB Bank 1, BOTH << 240 GiB IOGPU cap!)
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, 272ull << 30, false, true);
        if (!weights_.load(model_dir, rank_, world_size_, *w_arena_, p_first_touch_, load_dflash && (rank_ == 0))) {
            fprintf(stderr, "[engine][r%d] Weight load failed\n", rank_);
            return false;
        }

        // Split Lazy KV arena (zero upfront first-touch -> +0.00 GiB cold RSS for unused KV pages/slots!)
        // Exact 2.5 GiB slab size + total_hint packs 10x(1.5G K + 1.0G V) Full + 60x320M SWA with 0 wasted residency!
        const size_t full_kv_bytes = (size_t)MimoConfig::NUM_FULL_LAYERS * num_pool_pages_ *
                                     KV_PAGE_SIZE * MimoConfig::KV_HEADS * (MimoConfig::HEAD_DIM + MimoConfig::V_HEAD_DIM) * 2ull;
        const size_t swa_kv_bytes  = (size_t)MimoConfig::NUM_SWA_LAYERS * num_slots_ *
                                     SWA_RING * MimoConfig::KV_HEADS * (MimoConfig::HEAD_DIM + MimoConfig::V_HEAD_DIM) * 2ull;
        s_arena_  = std::make_unique<MetalArena>(ctx_, 2ull << 30, 0, false, false);
        kv_arena_ = std::make_unique<MetalArena>(ctx_, 2560ull << 20, full_kv_bytes + swa_kv_bytes, false, false);
        alloc_runtime_buffers();
        init_page_pool();
        if (rdma_) {
            for (int sl = 0; sl < 2; ++sl) {
                rdma_send_mm_[sl] = mm_buf_wrap_nocopy(ctx_, rdma_send_buf_slot(rdma_, sl), rdma_slot_bytes(rdma_));
                rdma_send_gpu_[sl] = rdma_send_mm_[sl] ? mm_buf_gpu_addr(rdma_send_mm_[sl]) : 0;
            }
        }
        s_arena_->commit_and_first_touch(p_first_touch_);
        mm_residency_commit(ctx_);

        // Map Full layer index (0..9) and SWA layer index (0..59)
        int fi = 0, si = 0;
        for (int l = 0; l < MimoConfig::NUM_LAYERS; ++l) {
            if (MimoConfig::is_swa_layer(l)) swa_idx_[l] = si++;
            else full_idx_[l] = fi++;
        }

        if (const char* env_tau = std::getenv("MIMO_DFLASH_TAU")) dflash_tau_ = std::strtof(env_tau, nullptr);
        if (const char* env_pr = std::getenv("MIMO_DFLASH_PRUNER")) bayes_pruner_ = (std::strcmp(env_pr, "tau") != 0);
        if (const char* env_dn = std::getenv("MIMO_DFLASH_NAX")) df_use_nax_c1_ = (std::atoi(env_dn) != 0);
        if (const char* env_bk = std::getenv("MIMO_BATCH_K")) {
            int bk = std::atoi(env_bk);
            if (bk >= 0 && bk <= 7) batch_k_ = (uint32_t)bk;
        }
        if (const char* env_bm = std::getenv("MIMO_BATCH_MAX_M")) {
            int bm = std::atoi(env_bm);
            if (bm >= 4 && bm <= (int)MAX_VERIFY_B) { batch_max_m_ = (uint32_t)bm; batch_max_m_fixed_ = true; }
        }
        if (const char* env_sp = std::getenv("MIMO_MOE_SPLIT_THRESH")) {
            moe_split_thresh_ = (uint32_t)std::max(0, std::atoi(env_sp));
        }
        if (const char* env_bd = std::getenv("MIMO_BATCH_DF_INGEST")) {
            use_batch_df_ingest_r6_ = (std::atoi(env_bd) != 0);
        }
        if (const char* env_dbp = std::getenv("MIMO_DB_PREFILL")) {
            db_prefill_enabled_ = (std::atoi(env_dbp) != 0);
        }
        if (const char* env_pc = std::getenv("MIMO_PIPE_CB")) use_pipe_cb_ = (std::atoi(env_pc) != 0);
        if (const char* env_rs = std::getenv("MIMO_RDMA_STREAM")) use_rdma_stream_ = (std::atoi(env_rs) != 0);
        if (const char* env_cn = std::getenv("MIMO_CPU_NORM")) cpu_norm_enabled_ = (std::atoi(env_cn) != 0);
        if (const char* env_tr = std::getenv("MIMO_DFLASH_TREE")) tree_br_ = (uint32_t)std::clamp(std::atoi(env_tr), 1, 2);
        if (const char* env_pld = std::getenv("MIMO_PLD")) pld_enabled_ = (std::atoi(env_pld) != 0);
        if (const char* env_ka = std::getenv("MIMO_R1_KEEPALIVE")) r1_keepalive_ = (uint32_t)std::clamp(std::atoi(env_ka), 0, 32);
        if (const char* env_sk = std::getenv("MIMO_SK_MIN_B")) sk_min_b_ = (uint32_t)std::clamp(std::atoi(env_sk), 4, 16);
        if (const char* env_ts = std::getenv("MIMO_TRACE_SPEC")) trace_spec_ = (std::atoi(env_ts) != 0);
        init_pruner_state();

        if (rdma_) rdma_barrier(rdma_);
        // Warm up Metal 4 pipelines & GPU page tables on BOTH ranks (eliminates 1.15s first-request cold TTFT!)
        {
            uint32_t* pt = static_cast<uint32_t*>(s_page_table_.cpu_ptr);
            pt[0] = 0u;
            slot_pages_[0] = {0u};
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            int32_t wtok = 151644;
            run_single_slot_local(0, &wtok, 1u, 0u, false, false, false);
            slot_pages_[0].clear();
            reset_slot_local(0);
            if (rdma_) rdma_barrier(rdma_);
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[engine][r%d] Ready in %.2fs (weights=%.2f GiB, runtime=%.2f GiB, kv_virt=%.2f GiB, dflash=%s, max_ctx=%u, kv_pool=%u [%u pages], slots=%u)\n",
                rank_, sec,
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena_->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                weights_.dflash.loaded ? "ON" : "OFF", max_ctx_, kv_pool_tokens_, num_pool_pages_, num_slots_);
        return true;
    }

    int rank() const { return rank_; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t kv_pool_tokens() const { return kv_pool_tokens_; }
    uint32_t num_pool_pages() const { return num_pool_pages_; }
    uint32_t free_kv_pages() const { return (uint32_t)free_pages_.size(); }
    static constexpr uint32_t pages_for_tokens(uint32_t n) {
        return n ? ((n + KV_PAGE_MASK) >> KV_PAGE_SHIFT) : 0u;
    }
    uint32_t allocated_tokens(int slot) const {
        return (uint32_t)slot_pages_[slot].size() << KV_PAGE_SHIFT;
    }
    bool can_grow_slot(int slot, uint32_t required_tokens) const {
        if (required_tokens > max_ctx_) return false;
        uint32_t req_p = pages_for_tokens(required_tokens);
        uint32_t cur_p = (uint32_t)slot_pages_[slot].size();
        if (req_p <= cur_p) return true;
        return free_pages_.size() >= (size_t)(req_p - cur_p);
    }
    uint32_t batch_k() const { return batch_k_; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    bool has_dflash() const { return weights_.dflash.loaded; }
    bool dflash_enabled() const { return dflash_enabled_ && weights_.dflash.loaded; }
    void set_dflash_enabled(bool e) { dflash_enabled_ = e; }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return full_logits_.data() + (size_t)row * MimoConfig::VOCAB_SIZE;
    }

    // ========================================================================
    // Rank 1 Dedicated Worker Loop (0% Idle CPU via TCP Side-Channel!)
    // ========================================================================
    void run_worker_loop() {
        if (rank_ != 1 || !rdma_) return;
        fprintf(stderr, "[worker][r1] Entering idle-0%% RPC loop...\n");
        std::vector<int32_t> pref_toks;
        while (true) {
            RpcMsg msg{};
            if (rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg)) != 0) {
                fprintf(stderr, "[worker][r1] Control channel closed, exiting.\n");
                break;
            }
            if (msg.op == RPC_SHUTDOWN) {
                fprintf(stderr, "[worker][r1] Shutdown RPC received (cum attn_gpu=%.1f attn_rdma=%.1f moe_gpu=%.1f moe_rdma=%.1f lmh=%.1f ms).\n",
                        prof_attn_gpu_, prof_attn_rdma_, prof_moe_gpu_, prof_moe_rdma_, prof_lmh_);
                break;
            } else if (msg.op == RPC_RESET_SLOT) {
                reset_slot_local(msg.slot);
            } else if (msg.op == RPC_APPEND_PAGES) {
                int sl = msg.slot;
                uint32_t base_p = msg.extra;
                uint32_t cnt = msg.extra2;
                std::vector<uint32_t> added;
                const uint32_t* src = msg.pos_ids;
                if (cnt > 64u) {
                    added.resize(cnt);
                    if (rdma_ctrl_broadcast(rdma_, added.data(), (size_t)cnt * sizeof(uint32_t)) != 0) break;
                    src = added.data();
                }
                if (sl >= 0 && sl < (int)MAX_SLOTS && base_p + cnt <= max_pages_per_slot_) {
                    if (slot_pages_[sl].size() < base_p + cnt) slot_pages_[sl].resize(base_p + cnt);
                    uint32_t* pt = static_cast<uint32_t*>(s_page_table_.cpu_ptr) + (size_t)sl * max_pages_per_slot_;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        slot_pages_[sl][base_p + i] = src[i];
                        pt[base_p + i] = src[i];
                    }
                    __atomic_thread_fence(__ATOMIC_SEQ_CST);
                }
            } else if (msg.op == RPC_FWD_SINGLE_MM) {
                uint32_t B = msg.B;
                uint32_t M_chunk = msg.extra;
                const int32_t* tptr = msg.tok_ids;
                if (B > 64u) {
                    pref_toks.resize(B);
                    if (rdma_ctrl_broadcast(rdma_, pref_toks.data(), (size_t)B * sizeof(int32_t)) != 0) break;
                    tptr = pref_toks.data();
                }
                std::vector<int32_t> mm_rel_pos(M_chunk);
                if (M_chunk > 0u) {
                    if (rdma_ctrl_broadcast(rdma_, mm_rel_pos.data(), (size_t)M_chunk * sizeof(int32_t)) != 0) break;
                }
                std::vector<uint16_t> mm_rx((size_t)M_chunk * MimoConfig::H);
                if (M_chunk > 0u) {
                    if (rdma_broadcast(rdma_, mm_rx.data(), mm_rx.size() * sizeof(uint16_t), 0) != 0) break;
                }
                fill_hidden_with_mm(tptr, B, mm_rel_pos.data(), mm_rx.data(), M_chunk);
                bool comp_all = (msg.flags & 1u) != 0;
                bool gather_full = (msg.flags & 2u) != 0;
                run_single_slot_local(msg.slot, tptr, B, msg.start_pos, comp_all, gather_full, false,
                                      msg.cand_temp, 0xFFFFFFFFu, 0u, 0u, /*precomputed_hidden=*/true);
            } else if (msg.op == RPC_SAVE_PREFIX) {
                slot_seq_len_[msg.slot] = msg.extra;
                save_prefix_snapshot_local(msg.slot);
            } else if (msg.op == RPC_RESTORE_PREFIX) {
                uint32_t snap_idx = msg.extra;
                uint32_t restore_len = msg.extra2;
                if (snap_idx < prefix_cache_.size()) {
                    restore_prefix_snapshot_local(msg.slot, prefix_cache_[snap_idx], restore_len);
                    slot_seq_len_[msg.slot] = restore_len;
                }
            } else if (msg.op == RPC_FIXUP_TREE) {
                fixup_tree_branch_hit_local(msg.slot, msg.extra, msg.extra2, 0u, 0u, false);
            } else if (msg.op == RPC_WARM_GPU) {
                // Move 37 Rank-1 Zero-Gap GPU Keepalive + Layer-0 SLC Pre-Warm (non-blocking on FIFO Bank 0!)
                uint32_t n_warm = std::min<uint32_t>(msg.extra, 32u);
                if (n_warm > 0u) {
                    mm_cmd_set_bank(ctx_, 0);
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    at_ = at_ring_[0];
                    // Sweep down to Layer 0 so Layer 0's QKV weights finish HOT in M5 Ultra SLC!
                    for (int l = (int)n_warm - 1; l >= 0; --l) {
                        enc_fp8_linear(s_norm_.gpu_addr, weights_.layers[l].qkv_proj, 0, s_qkv_.gpu_addr, 8u, 0u);
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_pipelined(ctx_, 0, 0);
                }
            } else if (msg.op == RPC_FWD_SINGLE) {
                uint32_t B = msg.B;
                const int32_t* tptr = msg.tok_ids;
                if (B > 64u) {
                    pref_toks.resize(B);
                    if (rdma_ctrl_broadcast(rdma_, pref_toks.data(), (size_t)B * sizeof(int32_t)) != 0) break;
                    tptr = pref_toks.data();
                }
                bool comp_all = (msg.flags & 1u) != 0;
                bool gather_full = (msg.flags & 2u) != 0;
                double ag0 = prof_attn_gpu_, ar0 = prof_attn_rdma_, mg0 = prof_moe_gpu_, mr0 = prof_moe_rdma_;
                run_single_slot_local(msg.slot, tptr, B, msg.start_pos, comp_all, gather_full, false,
                                      msg.cand_temp, msg.extra, msg.extra3, msg.extra2);
                if (trace_spec_ && B <= 8u) {
                    static uint32_t r1_cnt = 0;
                    if (++r1_cnt <= 38) {
                        fprintf(stderr, "  [r1 cyc=%u B=%u] ag=%.1f ar=%.1f mg=%.1f mr=%.1f\n",
                                r1_cnt, B, prof_attn_gpu_ - ag0, prof_attn_rdma_ - ar0,
                                prof_moe_gpu_ - mg0, prof_moe_rdma_ - mr0);
                    }
                }
            } else if (msg.op == RPC_FWD_BATCH) {
                uint32_t B = msg.B;
                bool gather_full = (msg.flags & 2u) != 0;
                run_batch_local(msg.tok_ids, msg.slot_ids, msg.pos_ids, B, gather_full, false, msg.cand_temp);
            } else if (msg.op == RPC_FWD_BATCH_PF) {
                uint32_t B = msg.B;
                uint32_t K = msg.extra;
                bool gather_full = (msg.flags & 2u) != 0;
                std::vector<int32_t> bt(B), bs(B);
                std::vector<uint32_t> bp(B), bg(K);
                if (rdma_ctrl_broadcast(rdma_, bt.data(), (size_t)B * sizeof(int32_t)) != 0) break;
                if (rdma_ctrl_broadcast(rdma_, bs.data(), (size_t)B * sizeof(int32_t)) != 0) break;
                if (rdma_ctrl_broadcast(rdma_, bp.data(), (size_t)B * sizeof(uint32_t)) != 0) break;
                if (rdma_ctrl_broadcast(rdma_, bg.data(), (size_t)K * sizeof(uint32_t)) != 0) break;
                std::memcpy(s_tok_ids_.cpu_ptr, bt.data(), B * sizeof(int32_t));
                std::memcpy(s_slot_ids_.cpu_ptr, bs.data(), B * sizeof(int32_t));
                std::memcpy(s_pos_ids_.cpu_ptr, bp.data(), B * sizeof(uint32_t));
                std::memcpy(s_gather_idx_.cpu_ptr, bg.data(), K * sizeof(uint32_t));
                run_target_layers_tp2(B, false, 0, 0, false, gather_full, false, msg.cand_temp, 0xFFFFFFFFu, 0u, K);
            }
        }
    }

    // ========================================================================
    // Exact Stochastic Sampling + Leviathan/Chen Lossless Speculative Helpers
    // ========================================================================
    static inline uint64_t xorshift64(uint64_t& state) {
        uint64_t x = state ? state : 0x9E3779B97F4A7C15ull;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return state = x;
    }
    static inline float rand_u01(uint64_t& state) {
        return (float)((xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
    }

    struct FilteredDist {
        std::vector<std::pair<int32_t, float>> items;
    };

    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p) {
        FilteredDist d;
        float max_l = -INFINITY;
        for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        float thresh = max_l - 18.0f * std::max(temp, 1e-5f);
        d.items.reserve(256);
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= thresh) {
                float p = std::exp((logits[i] - max_l) * inv_t);
                d.items.emplace_back((int32_t)i, p);
            }
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0;
            for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0;
            size_t keep = 1;
            for (size_t i = 0; i < d.items.size(); ++i) {
                cum += d.items[i].second / norm;
                keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0;
        for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }

    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    static int32_t sample_dist(const FilteredDist& d, uint64_t& rng) {
        if (d.items.empty()) return 0;
        float u = rand_u01(rng);
        float c = 0.0f;
        for (const auto& kv : d.items) {
            c += kv.second;
            if (u <= c) return kv.first;
        }
        return d.items.back().first;
    }

    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, uint64_t& rng) {
        std::vector<std::pair<int32_t, float>> res;
        res.reserve(p.items.size());
        double z = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { res.emplace_back(kv.first, diff); z += diff; }
        }
        if (z <= 0.0) return sample_dist(p, rng);
        float u = rand_u01(rng) * (float)z;
        float c = 0.0f;
        for (const auto& kv : res) {
            c += kv.second;
            if (u <= c) return kv.first;
        }
        return res.back().first;
    }

    // ========================================================================
    // Coordinated Rank-0 Entrypoints (Automatically Mirror RPC to Rank 1!)
    // ========================================================================
    void reset_slot(int slot) {
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_RESET_SLOT;
            msg.slot = slot;
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
        }
        reset_slot_local(slot);
    }

    bool ensure_slot_pages(int slot, uint32_t required_tokens) {
        if (slot < 0 || slot >= (int)num_slots_ || required_tokens > max_ctx_) return false;
        uint32_t req_p = pages_for_tokens(required_tokens);
        uint32_t cur_p = (uint32_t)slot_pages_[slot].size();
        if (req_p <= cur_p) return true;
        uint32_t need = req_p - cur_p;
        if (free_pages_.size() < need) return false;
        std::vector<uint32_t> added(need);
        uint32_t* pt = static_cast<uint32_t*>(s_page_table_.cpu_ptr) + (size_t)slot * max_pages_per_slot_;
        for (uint32_t i = 0; i < need; ++i) {
            uint32_t pg = free_pages_.back();
            free_pages_.pop_back();
            added[i] = pg;
            slot_pages_[slot].push_back(pg);
            pt[cur_p + i] = pg;
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_APPEND_PAGES;
            msg.slot = slot;
            msg.extra = cur_p;
            msg.extra2 = need;
            if (need <= 64u) {
                std::memcpy(msg.pos_ids, added.data(), (size_t)need * sizeof(uint32_t));
            }
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            if (need > 64u) {
                rdma_ctrl_broadcast(rdma_, added.data(), (size_t)need * sizeof(uint32_t));
            }
        }
        return true;
    }

    static FilteredDist build_filtered_dist_from_cands(
        const int32_t* ids, const float* vals, uint32_t cnt, float max_l,
        float temp, int32_t top_k, float top_p
    ) {
        FilteredDist d;
        float eff_t = std::max(temp, 1e-5f);
        float inv_t = 1.0f / eff_t;
        float thresh = max_l - 18.0f * eff_t;
        d.items.reserve(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (vals[i] >= thresh) {
                d.items.emplace_back(ids[i], std::exp((vals[i] - max_l) * inv_t));
            }
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0;
            for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0;
            size_t keep = 1;
            for (size_t i = 0; i < d.items.size(); ++i) {
                cum += d.items[i].second / norm;
                keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0;
        for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }

    FilteredDist build_target_dist(uint32_t row, float temp, int32_t top_k, float top_p) const {
        if (row < target_cand_valid_.size() && target_cand_valid_[row]) {
            return build_filtered_dist_from_cands(
                target_cand_ids_[row].data(), target_cand_vals_[row].data(),
                (uint32_t)target_cand_ids_[row].size(), target_cand_max_[row], temp, top_k, top_p
            );
        }
        return build_filtered_dist(last_logits(row), MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
    }

    FilteredDist build_dflash_dist(uint32_t row, float temp, int32_t top_k, float top_p) const {
        const uint32_t cnt = static_cast<const uint32_t*>(s_cand_cnt_.cpu_ptr)[row];
        if (df_cand_ready_ && cnt > 0u && cnt <= CAND_MAX) {
            const float mx = static_cast<const float*>(s_cand_max_.cpu_ptr)[row];
            const int32_t* ids = static_cast<const int32_t*>(s_cand_ids_.cpu_ptr) + (size_t)row * CAND_MAX;
            const float* vals  = static_cast<const float*>(s_cand_vals_.cpu_ptr) + (size_t)row * CAND_MAX;
            return build_filtered_dist_from_cands(ids, vals, cnt, mx, temp, top_k, top_p);
        }
        const float* dlog = static_cast<const float*>(s_df_logits_.cpu_ptr) + (uint64_t)row * MimoConfig::VOCAB_SIZE;
        return build_filtered_dist(dlog, MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
    }

    int32_t forward_single_slot(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h, bool gather_full_logits = false, float cand_temp = 0.0f,
        uint32_t tree_row = 0xFFFFFFFFu, uint32_t tree_pos = 0u, uint32_t tree_kv_pos = 0u
    ) {
        uint32_t need_tok = std::max(start_pos + B, (tree_row < B) ? (tree_kv_pos + 1u) : 0u);
        if (!ensure_slot_pages(slot, need_tok)) {
            fprintf(stderr, "[engine][r%d] FATAL: KV page pool exhausted in forward_single_slot(slot=%d need=%u free=%zu)\n",
                    rank_, slot, need_tok, free_pages_.size());
            return 0;
        }
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_FWD_SINGLE;
            msg.B = B;
            msg.slot = slot;
            msg.start_pos = start_pos;
            msg.flags = (compute_all_logits ? 1u : 0u) | (gather_full_logits ? 2u : 0u);
            msg.extra = tree_row;
            msg.extra2 = tree_kv_pos;
            msg.extra3 = tree_pos;
            msg.cand_temp = cand_temp;
            if (B <= 64u) std::memcpy(msg.tok_ids, tokens, B * sizeof(int32_t));
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            if (B > 64u) rdma_ctrl_broadcast(rdma_, const_cast<int32_t*>(tokens), (size_t)B * sizeof(int32_t));
        }
        return run_single_slot_local(slot, tokens, B, start_pos, compute_all_logits, gather_full_logits, capture_dflash_h,
                                     cand_temp, tree_row, tree_pos, tree_kv_pos, /*precomputed_hidden=*/false);
    }

    int32_t forward_single_slot_mm(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        const int32_t* mm_rel_pos, const uint16_t* mm_embeds_bf16, uint32_t M_chunk,
        bool compute_all_logits, bool capture_dflash_h, bool gather_full_logits = false, float cand_temp = 0.0f
    ) {
        if (M_chunk == 0u) {
            return forward_single_slot(slot, tokens, B, start_pos, compute_all_logits, capture_dflash_h,
                                       gather_full_logits, cand_temp);
        }
        if (!ensure_slot_pages(slot, start_pos + B)) {
            fprintf(stderr, "[engine][r%d] FATAL: KV page pool exhausted in forward_single_slot_mm(slot=%d need=%u free=%zu)\n",
                    rank_, slot, start_pos + B, free_pages_.size());
            return 0;
        }
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_FWD_SINGLE_MM;
            msg.B = B;
            msg.slot = slot;
            msg.start_pos = start_pos;
            msg.flags = (compute_all_logits ? 1u : 0u) | (gather_full_logits ? 2u : 0u);
            msg.extra = M_chunk;
            msg.cand_temp = cand_temp;
            if (B <= 64u) std::memcpy(msg.tok_ids, tokens, B * sizeof(int32_t));
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            if (B > 64u) rdma_ctrl_broadcast(rdma_, const_cast<int32_t*>(tokens), (size_t)B * sizeof(int32_t));
            rdma_ctrl_broadcast(rdma_, const_cast<int32_t*>(mm_rel_pos), (size_t)M_chunk * sizeof(int32_t));
            // Broadcast sparse multimodal BF16 embeddings over 4-rail TB5 RDMA (chunked <= 3 MiB/rail!)
            rdma_broadcast(rdma_, const_cast<uint16_t*>(mm_embeds_bf16),
                           (size_t)M_chunk * MimoConfig::H * sizeof(uint16_t), 0);
        }
        fill_hidden_with_mm(tokens, B, mm_rel_pos, mm_embeds_bf16, M_chunk);
        return run_single_slot_local(slot, tokens, B, start_pos, compute_all_logits, gather_full_logits, capture_dflash_h,
                                     cand_temp, 0xFFFFFFFFu, 0u, 0u, /*precomputed_hidden=*/true);
    }

    void forward_batch_decode(const int32_t* slot_ids, const int32_t* tok_ids, uint32_t B,
                              int32_t* out_argmax, bool gather_full_logits = false, float cand_temp = 0.0f) {
        uint32_t pos_ids[MAX_VERIFY_B];
        for (uint32_t i = 0; i < B; ++i) pos_ids[i] = slot_seq_len_[slot_ids[i]];
        forward_batch_var(tok_ids, slot_ids, pos_ids, B, gather_full_logits, false, cand_temp);
        for (uint32_t i = 0; i < B; ++i) {
            out_argmax[i] = merged_tok_[i];
            slot_seq_len_[slot_ids[i]] += 1u;
        }
    }

    void forward_batch_var(const int32_t* tok_ids, const int32_t* slot_ids, const uint32_t* pos_ids,
                           uint32_t B, bool gather_full_logits, bool capture_dflash_h, float cand_temp = 0.0f) {
        uint32_t max_req[MAX_SLOTS] = {};
        for (uint32_t i = 0; i < B; ++i) {
            int s = slot_ids[i];
            if (s >= 0 && s < (int)MAX_SLOTS) {
                uint32_t p1 = pos_ids[i] + 1u;
                if (p1 > max_req[s]) max_req[s] = p1;
            }
        }
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (max_req[s] > 0u) ensure_slot_pages((int)s, max_req[s]);
        }
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_FWD_BATCH;
            msg.B = B;
            msg.flags = 1u | (gather_full_logits ? 2u : 0u);
            msg.cand_temp = cand_temp;
            std::memcpy(msg.tok_ids, tok_ids, B * sizeof(int32_t));
            std::memcpy(msg.slot_ids, slot_ids, B * sizeof(int32_t));
            std::memcpy(msg.pos_ids, pos_ids, B * sizeof(uint32_t));
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
        }
        run_batch_local(tok_ids, slot_ids, pos_ids, B, gather_full_logits, capture_dflash_h, cand_temp);
    }

    bool has_prefix_match(const std::vector<int32_t>& prompt) const {
        uint32_t N = (uint32_t)prompt.size();
        for (const auto& snap : prefix_cache_) {
            uint32_t lim = std::min(N > 1 ? N - 1 : 0, snap.len);
            uint32_t m = 0;
            while (m < lim && snap.tokens[m] == prompt[m]) ++m;
            if (m >= 256u && (snap.len - m) <= MimoConfig::SWA_WINDOW) return true;
        }
        return false;
    }

    // Move 37 R3 Multi-Slot Batched Cold Prefill: packs 2..16 short pure-text prompts into ONE dual-Mac pass!
    bool prefill_batch_cold(
        const int32_t* slot_ids, const std::vector<const std::vector<int32_t>*>& prompts,
        bool init_dflash, const float* temps, const int32_t* top_ks, const float* top_ps,
        uint64_t* rngs, int32_t* first_toks_out, double* prefill_ms_out = nullptr
    ) {
        const uint32_t K = (uint32_t)prompts.size();
        if (K < 2u || K > num_slots_) return false;
        uint32_t B_tot = 0u;
        uint32_t pages_tot = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const uint32_t len = (uint32_t)prompts[i]->size();
            if (len == 0u || len > 512u) return false;
            B_tot += len;
            pages_tot += pages_for_tokens(len);
        }
        const bool want_df = init_dflash && dflash_enabled();
        if (B_tot > PREFILL_CHUNK || (want_df && B_tot > DFLASH_RING)) return false;
        if (free_pages_.size() < pages_tot) return false;

        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();

        int32_t* tids = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t* sids = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* pids = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        uint32_t* gidx = static_cast<uint32_t*>(s_gather_idx_.cpu_ptr);
        uint32_t row_off[MAX_SLOTS] = {};
        float max_temp = 0.0f;
        uint32_t cur = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const int s = slot_ids[i];
            reset_slot(s);
            const auto& pr = *prompts[i];
            const uint32_t len = (uint32_t)pr.size();
            ensure_slot_pages(s, len);
            row_off[i] = cur;
            for (uint32_t j = 0; j < len; ++j) {
                tids[cur] = pr[j];
                sids[cur] = s;
                pids[cur] = j;
                ++cur;
            }
            gidx[i] = cur - 1u;
            if (temps[i] > max_temp) max_temp = temps[i];
        }

        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_FWD_BATCH_PF;
            msg.B = B_tot;
            msg.extra = K;
            msg.flags = (max_temp > 0.0f) ? 2u : 0u;
            msg.cand_temp = max_temp;
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            rdma_ctrl_broadcast(rdma_, tids, (size_t)B_tot * sizeof(int32_t));
            rdma_ctrl_broadcast(rdma_, sids, (size_t)B_tot * sizeof(int32_t));
            rdma_ctrl_broadcast(rdma_, pids, (size_t)B_tot * sizeof(uint32_t));
            rdma_ctrl_broadcast(rdma_, gidx, (size_t)K * sizeof(uint32_t));
        }

        run_target_layers_tp2(B_tot, false, 0, 0, false, (max_temp > 0.0f), want_df && (rank_ == 0), max_temp, 0xFFFFFFFFu, 0u, K);

        for (uint32_t i = 0; i < K; ++i) {
            const int s = slot_ids[i];
            const auto& pr = *prompts[i];
            const uint32_t len = (uint32_t)pr.size();
            slot_seq_len_[s] = len;
            slot_prompt_len_[s] = len;
            slot_tokens_[s] = pr;
            pending_snap_slot_[s] = (len >= 256u);
            if (want_df) {
                pending_df_row_off_[s] = row_off[i];
                pending_df_pos_[s] = 0u;
                pending_df_cnt_[s] = len;
                slot_df_len_[s] = len;
            }
            int32_t tok = merged_tok_[i];
            if (temps[i] > 0.0f) {
                auto dist = build_target_dist(i, temps[i], top_ks[i], top_ps[i]);
                tok = sample_dist(dist, rngs[i]);
            }
            first_toks_out[i] = tok;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    // ========================================================================
    // Prefill with Exact Dual-Mac Prefix Cache + Rank-0 DFlash Context Ingestion
    // ========================================================================
    int32_t prefill_slot_cached(
        int slot, const std::vector<int32_t>& prompt, bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        reset_slot(slot);
        uint32_t N = (uint32_t)prompt.size();
        if (!ensure_slot_pages(slot, N)) {
            fprintf(stderr, "[engine][r%d] ERROR: insufficient KV pages for prefill(len=%u, free_pages=%zu)\n",
                    rank_, N, free_pages_.size());
            if (cached_out) *cached_out = 0;
            if (prefill_ms_out) *prefill_ms_out = 0.0;
            return 0;
        }
        uint32_t matched = 0;
        int best_idx = -1;

        for (size_t idx = 0; idx < prefix_cache_.size(); ++idx) {
            const auto& snap = prefix_cache_[idx];
            uint32_t lim = std::min(N > 1 ? N - 1 : 0, snap.len);
            uint32_t m = 0;
            while (m < lim && snap.tokens[m] == prompt[m]) ++m;
            if (m >= 256u && (snap.len - m) <= MimoConfig::SWA_WINDOW && m > matched) {
                matched = m;
                best_idx = (int)idx;
            }
        }
        if (best_idx >= 0 && matched > 0) {
            if (rank_ == 0 && rdma_) {
                RpcMsg msg{};
                msg.op = RPC_RESTORE_PREFIX;
                msg.slot = slot;
                msg.extra = (uint32_t)best_idx;
                msg.extra2 = matched;
                rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
            }
            restore_prefix_snapshot_local(slot, prefix_cache_[best_idx], matched);
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = prefix_cache_[best_idx].df_len > 0 ? matched : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        }

        uint32_t pos = matched;
        uint32_t df_need_from = (N > DFLASH_RING) ? (N - DFLASH_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        int32_t first_argmax = 0;
        while (pos < N) {
            uint32_t rem = N - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = (rem + n_chunks - 1u) / n_chunks;
            bool is_last = (pos + chunk == N);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            bool need_full_logits = is_last && (temp > 0.0f);
            first_argmax = forward_single_slot(slot, prompt.data() + pos, chunk, pos, false, cap_df, need_full_logits, need_full_logits ? temp : 0.0f);
            if (cap_df) {
                uint32_t cap_off = (chunk > DFLASH_RING) ? (chunk - DFLASH_RING) : 0u;
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t rel_off = (keep_off >= cap_off) ? (keep_off - cap_off) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                if (is_last) {
                    // Move 37 R3 Emit-Before-Ingest: emit Token #1 BEFORE running DFlash KV ingest (~80ms faster TTFT!)
                    pending_df_row_off_[slot] = rel_off;
                    pending_df_pos_[slot] = pos + keep_off;
                    pending_df_cnt_[slot] = keep_cnt;
                } else {
                    dflash_ingest_captured(slot, rel_off, keep_cnt, pos + keep_off);
                }
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = prompt;
        slot_prompt_len_[slot] = N;
        pending_snap_slot_[slot] = (N >= 256u && N <= MAX_PREFIX_SNAP_TOKENS);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_target_dist(0, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }

        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    // ========================================================================
    // Dual-Mac Multimodal Prefill (mimo_v2 Vision + Audio + Video via mm-sidecar)
    // - Always bypasses text-only prefix cache (lookup & save) so media placeholder
    //   token IDs never collide across different images/audio/videos.
    // - Broadcasts ONLY sparse (mm_rel_pos, mm_embeds_bf16) per chunk from Rank 0 -> Rank 1
    //   over 4-rail TB5 RDMA; pure-text chunks run standard zero-overhead forward_single_slot!
    // ========================================================================
    int32_t prefill_slot_mm(
        int slot, const std::vector<int32_t>& prompt,
        const std::vector<int32_t>& mm_positions,
        const std::vector<uint16_t>& mm_embeds_bf16,
        bool init_dflash, float temp, int32_t top_k, float top_p, uint64_t& rng,
        double* prefill_ms_out = nullptr
    ) {
        if (mm_positions.empty()) {
            uint32_t cached = 0;
            return prefill_slot_cached(slot, prompt, init_dflash, temp, top_k, top_p, rng, &cached, prefill_ms_out);
        }
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        reset_slot(slot);
        uint32_t N = (uint32_t)prompt.size();
        if (!ensure_slot_pages(slot, N)) {
            fprintf(stderr, "[engine][r%d] ERROR: insufficient KV pages for mm prefill(len=%u, free_pages=%zu)\n",
                    rank_, N, free_pages_.size());
            if (prefill_ms_out) *prefill_ms_out = 0.0;
            return 0;
        }

        uint32_t pos = 0;
        uint32_t df_need_from = (N > DFLASH_RING) ? (N - DFLASH_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        const size_t total_mm = mm_positions.size();
        std::vector<int32_t> chunk_rel_pos;
        std::vector<uint16_t> chunk_embeds;
        int32_t first_argmax = 0;

        while (pos < N) {
            uint32_t rem = N - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = (rem + n_chunks - 1u) / n_chunks;
            bool is_last = (pos + chunk == N);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            bool need_full_logits = is_last && (temp > 0.0f);

            // Slice multimodal embeddings falling inside [pos, pos + chunk)
            chunk_rel_pos.clear();
            chunk_embeds.clear();
            for (size_t i = 0; i < total_mm; ++i) {
                int32_t mp = mm_positions[i];
                if (mp >= (int32_t)pos && mp < (int32_t)(pos + chunk)) {
                    chunk_rel_pos.push_back(mp - (int32_t)pos);
                }
            }
            if (!chunk_rel_pos.empty()) {
                chunk_embeds.resize(chunk_rel_pos.size() * MimoConfig::H);
                size_t out_i = 0;
                for (size_t i = 0; i < total_mm; ++i) {
                    int32_t mp = mm_positions[i];
                    if (mp >= (int32_t)pos && mp < (int32_t)(pos + chunk)) {
                        std::memcpy(
                            chunk_embeds.data() + out_i * MimoConfig::H,
                            mm_embeds_bf16.data() + i * MimoConfig::H,
                            (size_t)MimoConfig::H * sizeof(uint16_t)
                        );
                        ++out_i;
                    }
                }
                first_argmax = forward_single_slot_mm(
                    slot, prompt.data() + pos, chunk, pos,
                    chunk_rel_pos.data(), chunk_embeds.data(), (uint32_t)chunk_rel_pos.size(),
                    false, cap_df, need_full_logits, need_full_logits ? temp : 0.0f
                );
            } else {
                first_argmax = forward_single_slot(
                    slot, prompt.data() + pos, chunk, pos,
                    false, cap_df, need_full_logits, need_full_logits ? temp : 0.0f
                );
            }

            if (cap_df) {
                uint32_t cap_off = (chunk > DFLASH_RING) ? (chunk - DFLASH_RING) : 0u;
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t rel_off = (keep_off >= cap_off) ? (keep_off - cap_off) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                if (is_last) {
                    pending_df_row_off_[slot] = rel_off;
                    pending_df_pos_[slot] = pos + keep_off;
                    pending_df_cnt_[slot] = keep_cnt;
                } else {
                    dflash_ingest_captured(slot, rel_off, keep_cnt, pos + keep_off);
                }
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = prompt;
        slot_prompt_len_[slot] = N;
        pending_snap_slot_[slot] = false; // NEVER cache multimodal prefixes by text token ID!

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_target_dist(0, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        uint32_t len = slot_seq_len_[slot];
        if (len < 256u || len > MAX_PREFIX_SNAP_TOKENS || len > max_ctx_) return;
        for (const auto& s : prefix_cache_) {
            if (s.len == len && s.tokens == slot_tokens_[slot]) return;
        }
        // Flush deferred DFlash ingest AFTER Token #1 is emitted to SSE, BEFORE saving snapshot!
        flush_all_pending_dflash_ingests();
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_SAVE_PREFIX;
            msg.slot = slot;
            msg.extra = len;
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
        }
        save_prefix_snapshot_local(slot);
    }

    struct PldHit { uint32_t count = 0; uint32_t ngram = 0; };

    // Move 37 R3 Collision-Free Longest-Suffix Prompt/History Lookup (`12->8->6`-gram):
    // Strictly requires prompt_len >= 128 so zero false triggers on short prompts; >=10-gram bypasses cooldown!
    PldHit find_pld_match(int slot, int32_t anchor_tok, int32_t* out_draft, uint32_t max_k) const {
        const size_t plen = slot_prompt_len_[slot];
        if (plen < 128u || max_k == 0u) return {};
        const auto& hist = slot_tokens_[slot];
        const size_t n = hist.size();
        if (n < 7u) return {};
        constexpr uint32_t NGRAMS[3] = {12u, 8u, 6u};
        for (uint32_t ng : NGRAMS) {
            if (n < ng - 1u || plen <= ng) continue;
            const size_t pref = ng - 1u;
            const size_t search_end = (ng >= 8u) ? n : plen;
            if (search_end <= ng) continue;
            const size_t search_hi = search_end - ng;
            const size_t search_lo = (search_hi > 8192u) ? (search_hi - 8192u) : 0u;
            for (size_t pos = search_hi; pos > search_lo; --pos) {
                const size_t p = pos - 1u;
                if (hist[p + pref] != anchor_tok) continue;
                bool ok = true;
                for (size_t j = 0u; j < pref; ++j) {
                    if (hist[p + j] != hist[n - pref + j]) { ok = false; break; }
                }
                if (ok) {
                    const size_t avail = search_end - (p + ng);
                    if (avail >= 4u) {
                        uint32_t k = (uint32_t)std::min<size_t>(avail, max_k);
                        for (uint32_t i = 0u; i < k; ++i) out_draft[i] = hist[p + ng + i];
                        return {k, ng};
                    }
                }
            }
        }
        return {};
    }

    // ========================================================================
    // Lossless DFlash Block-8 Speculative Decode Step (c1, T=0.0 AND T>0.0!)
    // ========================================================================
    int32_t dflash_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out
    ) {
        constexpr uint32_t BS = MimoConfig::DFLASH_BLOCK; // 8
        constexpr uint32_t K = BS - 1u;                   // 7
        uint32_t start = slot_seq_len_[slot];

        // 1. Move 37 R3 Collision-Free Escalating PLD (K=7 -> 15 -> 23 -> 31, greedy only, 100% bitwise exact!)
        if (pld_enabled_ && temp <= 0.0f) {
            const uint32_t pld_cap_k = (pld_streak_[slot] >= 3u) ? 31u
                                     : (pld_streak_[slot] == 2u) ? 23u
                                     : (pld_streak_[slot] == 1u) ? 15u : K;
            if ((start + pld_cap_k + 1u) < max_ctx_) {
                int32_t pld_toks[32];
                pld_toks[0] = anchor_tok;
                PldHit hit = find_pld_match(slot, anchor_tok, pld_toks + 1, pld_cap_k);
                if (hit.count >= 4u && (pld_cooldown_[slot] == 0u || hit.ngram >= 10u)) {
                    pld_cooldown_[slot] = 0u;
                    if (pending_df_cnt_[slot] > 0u) {
                        dflash_ingest_captured(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]);
                        pending_df_cnt_[slot] = 0u;
                    }
                    uint32_t tot_B = hit.count + 1u;
                    auto tv0 = std::chrono::steady_clock::now();
                    forward_single_slot(slot, pld_toks, tot_B, start, true, true, false, 0.0f);
                    auto tv1 = std::chrono::steady_clock::now();
                    if (tot_B <= 8u && start < 2048u) {
                        update_ver_c1_ema(tot_B, std::chrono::duration<double, std::milli>(tv1 - tv0).count());
                    }
                    uint32_t acc = 0u;
                    while (acc < hit.count && merged_tok_[acc] == pld_toks[acc + 1u]) {
                        emitted_out.push_back(pld_toks[acc + 1u]);
                        ++acc;
                    }
                    int32_t bonus = merged_tok_[acc];
                    emitted_out.push_back(bonus);
                    if (acc < 4u) { pld_cooldown_[slot] = 4u; pld_streak_[slot] = 0u; }
                    else if (acc >= 5u && acc + 1u >= hit.count) { pld_streak_[slot] = std::min(pld_streak_[slot] + 1u, 6u); }
                    else { pld_streak_[slot] = 0u; }

                    uint32_t n_commit = acc + 1u;
                    slot_tokens_[slot].push_back(anchor_tok);
                    for (uint32_t i = 0u; i < acc; ++i) slot_tokens_[slot].push_back(pld_toks[i + 1u]);
                    slot_seq_len_[slot] = start + n_commit;
                    pending_df_row_off_[slot] = 0u;
                    pending_df_pos_[slot] = start;
                    pending_df_cnt_[slot] = n_commit;
                    slot_df_len_[slot] = start + n_commit;
                    df_stats_.cycles += 1;
                    df_stats_.proposed += hit.count;
                    df_stats_.accepted += acc;
                    df_stats_.emitted += acc + 1u;
                    return bonus;
                }
            }
            pld_streak_[slot] = 0u;
            if (pld_cooldown_[slot] > 0u) --pld_cooldown_[slot];
        }

        // 1b. Rank-0 local 1-CB DFlash propose (ZERO RDMA!) — optionally pre-warm Rank 1 GPU in parallel!
        const bool pld_hit = false;
        const int32_t pld_toks[BS] = {};
        double prop_ms = 0.0;
        {
            if (r1_keepalive_ > 0u && rdma_) {
                RpcMsg wmsg{};
                wmsg.op = RPC_WARM_GPU;
                wmsg.extra = r1_keepalive_;
                rdma_ctrl_broadcast(rdma_, &wmsg, sizeof(wmsg));
            }
            auto tp0 = std::chrono::steady_clock::now();
            dflash_draft_block(slot, anchor_tok, start, temp);
            auto tp1 = std::chrono::steady_clock::now();
            prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            ema_prop_c1_ms_ = 0.85 * ema_prop_c1_ms_ + 0.15 * std::clamp(prop_ms, 0.5, 20.0);
        }

        const float* probs = static_cast<const float*>(s_df_margin_.cpu_ptr);
        const float* probs2 = static_cast<const float*>(s_df_prob2_.cpu_ptr);
        const int32_t* dtok1 = pld_hit ? pld_toks : static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
        const int32_t* dtok2 = static_cast<const int32_t*>(s_df_out_tok2_.cpu_ptr);
        int mode = (temp > 0.0f) ? 1 : 0;

        // 2. Bayes-Optimal Martingale Verify Depth Pruner (eff_K in 0..7)
        uint32_t eff_K = K;
        double best_rate = 1.0 / (ema_prop_c1_ms_ + ema_ver_c1_ms_[1]);
        double best_e_emit = 1.0;
        double surv_arr[BS] = {};
        surv_arr[0] = 1.0;
        if (!pld_hit && bayes_pruner_) {
            eff_K = 0u;
            double surv = 1.0;
            double e_emit = 1.0;
            for (uint32_t k = 1u; k <= K; ++k) {
                float cal = std::clamp(cal_num_[mode][k - 1u] / std::max(cal_den_[mode][k - 1u], 1e-3f), 0.35f, 1.15f);
                double p_hat = std::clamp((double)probs[k - 1u] * (double)cal, 0.0, 0.99);
                surv *= p_hat;
                surv_arr[k] = surv;
                e_emit += surv;
                double rate = e_emit / (ema_prop_c1_ms_ + ema_ver_c1_ms_[k + 1u]);
                if (rate > best_rate) { best_rate = rate; best_e_emit = e_emit; eff_K = k; }
            }
            if (eff_K == 0u && probs[0] >= 0.25f) { eff_K = 1u; best_e_emit = 1.0 + surv_arr[1]; }
        } else if (dflash_tau_ > 0.0f) {
            float cum_p = 1.0f;
            eff_K = 1u;
            for (uint32_t i = 0; i < K; ++i) {
                cum_p *= probs[i];
                if (cum_p >= dflash_tau_) eff_K = i + 1u;
                else break;
            }
        }
        uint32_t eff_B = eff_K + 1u;

        // 2b. Bayes-Optimal 2-Branch Speculative Tree (adds 1 branch leaf at best b_par when strictly +EV!)
        bool use_tree = false;
        uint32_t tree_b_par = 0u;
        int32_t branch_tok = 0;
        if (!pld_hit && bayes_pruner_ && tree_br_ >= 2u && eff_K >= 1u && eff_K <= 6u && (start + eff_B + 1u) < max_ctx_) {
            float cal2 = std::clamp(cal_tree_num_[mode] / std::max(cal_tree_den_[mode], 1e-3f), 0.35f, 1.15f);
            double best_gain = 0.0;
            uint32_t best_bp = 0u;
            for (uint32_t bp = 0u; bp < eff_K; ++bp) {
                double g = surv_arr[bp] * std::clamp((double)probs2[bp] * (double)cal2, 0.0, 0.90);
                if (g > best_gain) { best_gain = g; best_bp = bp; }
            }
            double tree_rate = (best_e_emit + best_gain) / (ema_prop_c1_ms_ + ema_ver_c1_ms_[eff_B + 1u]);
            if (tree_rate > best_rate * 1.03 && probs2[best_bp] >= 0.22f) {
                use_tree = true;
                tree_b_par = best_bp;
                branch_tok = dtok2[best_bp];
            }
        }

        int32_t block_toks[BS + 1u];
        block_toks[0] = anchor_tok;
        std::vector<FilteredDist> q_dists;
        if (temp > 0.0f && eff_K > 0u) {
            q_dists.resize(eff_K);
            for (uint32_t i = 0; i < eff_K; ++i) {
                q_dists[i] = build_dflash_dist(i, temp, top_k, top_p);
                block_toks[1u + i] = sample_dist(q_dists[i], rng);
            }
            if (use_tree && branch_tok == block_toks[1u + tree_b_par]) {
                branch_tok = dtok1[tree_b_par];
                if (branch_tok == block_toks[1u + tree_b_par]) use_tree = false;
            }
        } else if (eff_K > 0u) {
            for (uint32_t i = 0; i < eff_K; ++i) block_toks[1u + i] = dtok1[i];
            if (use_tree && branch_tok == block_toks[1u + tree_b_par]) use_tree = false;
        }
        uint32_t tot_B = eff_B + (use_tree ? 1u : 0u);
        if (use_tree) block_toks[eff_B] = branch_tok;

        // 3. Dual-Mac TP=2 Target Verify of tot_B tokens (+ capture hidden states {0,15,31,47,69} on Rank 0!)
        auto tv0 = std::chrono::steady_clock::now();
        if (trace_spec_) prof_reset();
        forward_single_slot(
            slot, block_toks, tot_B, start, true, true, temp > 0.0f, temp,
            use_tree ? eff_B : 0xFFFFFFFFu,
            use_tree ? (start + tree_b_par + 1u) : 0u,
            use_tree ? (start + eff_B) : 0u
        );
        auto tv1 = std::chrono::steady_clock::now();
        double ver_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        if (start < 2048u) update_ver_c1_ema(tot_B, ver_ms);

        // 4. Exact lossless acceptance (greedy or Leviathan/Chen) + 2-Branch Tree Bonus!
        uint32_t acc = 0;
        int32_t bonus = 0;
        if (temp <= 0.0f) {
            while (acc < eff_K && block_toks[1u + acc] == merged_tok_[acc]) {
                emitted_out.push_back(block_toks[1u + acc]);
                ++acc;
            }
            bonus = merged_tok_[acc];
            emitted_out.push_back(bonus);
        } else {
            bool rejected = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                auto p_dist = build_target_dist(i, temp, top_k, top_p);
                int32_t dtok = block_toks[1u + i];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[i], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(rng) <= ratio) {
                    emitted_out.push_back(dtok);
                    ++acc;
                } else {
                    bonus = sample_residual(p_dist, q_dists[i], rng);
                    emitted_out.push_back(bonus);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                auto p_last = build_target_dist(eff_K, temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // 4b. Check 2-Branch Tree Hit (when trunk rejected at tree_b_par and bonus == branch_tok!)
        uint32_t tree_extra = 0u;
        if (use_tree && acc == tree_b_par) {
            constexpr float DECAY = 0.985f;
            bool hit = (bonus == branch_tok);
            cal_tree_num_[mode] = DECAY * cal_tree_num_[mode] + (hit ? 1.0f : 0.0f);
            cal_tree_den_[mode] = DECAY * cal_tree_den_[mode] + probs2[tree_b_par];
            if (hit) {
                int32_t b_next = 0;
                if (temp <= 0.0f) {
                    b_next = merged_tok_[eff_B];
                } else {
                    auto p_br = build_target_dist(eff_B, temp, top_k, top_p);
                    b_next = sample_dist(p_br, rng);
                }
                emitted_out.push_back(b_next);
                bonus = b_next;
                tree_extra = 1u;
                // Copy 1 winning branch KV token on BOTH ranks + 5 captured hidden rows on Rank 0 (~0.04ms!)
                fixup_tree_branch_hit(slot, start + tree_b_par + 1u, start + eff_B, tree_b_par + 1u, eff_B);
            }
        }

        // 5. Unbiased Martingale calibration update
        if (!pld_hit && eff_K > 0u) {
            constexpr float DECAY = 0.985f;
            uint32_t obs_end = std::min(eff_K, acc + 1u);
            for (uint32_t i = 0u; i < obs_end; ++i) {
                float y = (i < acc) ? 1.0f : 0.0f;
                cal_num_[mode][i] = DECAY * cal_num_[mode][i] + y;
                cal_den_[mode][i] = DECAY * cal_den_[mode][i] + probs[i];
            }
        }
        if (pld_enabled_) {
            slot_tokens_[slot].push_back(anchor_tok);
            for (size_t i = 0; i + 1 < emitted_out.size(); ++i) slot_tokens_[slot].push_back(emitted_out[i]);
        }

        uint32_t n_commit = acc + 1u + tree_extra;
        slot_seq_len_[slot] = start + n_commit;
        pending_df_row_off_[slot] = 0u;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;

        df_stats_.cycles += 1;
        df_stats_.proposed += eff_K + (use_tree ? 1u : 0u);
        df_stats_.accepted += acc + tree_extra;
        df_stats_.emitted += n_commit;
        if (trace_spec_ && df_stats_.cycles <= 36) {
            fprintf(stderr, "  [spec cyc=%llu] prop=%.2fms eff_B=%u ver=%.2fms (ag=%.1f ar=%.1f mg=%.1f mr=%.1f) acc=%u/%u\n",
                    (unsigned long long)df_stats_.cycles, prop_ms, eff_B, ver_ms,
                    prof_attn_gpu_, prof_attn_rdma_, prof_moe_gpu_, prof_moe_rdma_, acc, eff_K);
        }
        return bonus;
    }

    // ========================================================================
    // Multi-Stream c2..c4 Marginal-Cost Bayes-Optimal R* Pruner (100% Lossless!)
    // ========================================================================
    void dflash_batch_step_k(
        const int32_t* slot_ids, const int32_t* anchors,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        uint32_t B_streams, int32_t* emitted_out, int32_t* cnts_out, int32_t* new_anchors
    ) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;
        // Move 37 R3 Dynamic per-concurrency max_m & K_draft (Count-Split nax16_db at B>=16 + SK=4 B<=64!)
        uint32_t default_m = (moe_split_thresh_ < 999u)
            ? ((B_streams >= 12u) ? 64u : ((B_streams >= 8u) ? 32u : 28u))
            : ((B_streams >= 8u) ? 32u : 28u);
        uint32_t dyn_max_m = batch_max_m_fixed_
            ? batch_max_m_
            : std::min<uint32_t>(MAX_VERIFY_B, std::max<uint32_t>(batch_max_m_, default_m));
        uint32_t max_m = std::max<uint32_t>(B_streams, std::min<uint32_t>(MAX_VERIFY_B, dyn_max_m));
        uint32_t k_cap = (B_streams >= 12u) ? 3u : ((B_streams >= 8u) ? 3u : ((B_streams >= 4u) ? 5u : 7u));
        uint32_t K_draft = (batch_k_ > 0u) ? std::min(batch_k_, std::min(k_cap, (max_m / B_streams) > 0u ? (max_m / B_streams) - 1u : 1u))
                                           : std::min<uint32_t>(k_cap, std::max<uint32_t>(1u, (max_m > B_streams) ? std::min<uint32_t>(k_cap, max_m - B_streams) : 1u));
        // Ensure tot_q = B_streams * (K_draft + 1) fits inside MAX_VERIFY_B (64)!
        while (K_draft > 1u && B_streams * (K_draft + 1u) > MAX_VERIFY_B) --K_draft;
        uint32_t QPS = K_draft + 1u;
        uint32_t tot_q = B_streams * QPS;
        uint32_t tot_draft = B_streams * K_draft;

        // 1. Build batched noise embeddings locally on Rank 0 (+ optionally pre-warm Rank 1 GPU in parallel!)
        if (r1_keepalive_ > 0u && rdma_) {
            RpcMsg wmsg{};
            wmsg.op = RPC_WARM_GPU;
            wmsg.extra = std::min<uint32_t>(r1_keepalive_ * 2u, 32u);
            rdma_ctrl_broadcast(rdma_, &wmsg, sizeof(wmsg));
        }
        uint8_t* dst = static_cast<uint8_t*>(s_df_h_.cpu_ptr);
        const uint8_t* msk = static_cast<const uint8_t*>(DF.mask_embedding.cpu_ptr);
        int32_t* b_slots = static_cast<int32_t*>(s_df_b_slots_.cpu_ptr);
        uint32_t* b_ctxs = static_cast<uint32_t*>(s_df_b_ctxs_.cpu_ptr);
        uint32_t* b_qpos = static_cast<uint32_t*>(s_df_b_qpos_.cpu_ptr);
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            b_slots[i] = s;
            b_ctxs[i] = st;
            const uint8_t* emb = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchors[i] * H * 2;
            std::memcpy(dst + (size_t)(i * QPS) * H * 2, emb, H * 2);
            b_qpos[i * QPS] = st;
            for (uint32_t k = 1u; k <= K_draft; ++k) {
                std::memcpy(dst + (size_t)(i * QPS + k) * H * 2, msk, H * 2);
                b_qpos[i * QPS + k] = st + k;
            }
        }

        // 2. ONE Rank-0 local Bank-1 GPU CB: [flush pending ingests] + [5L DFlash] + [draft lm_head]
        auto tp0 = std::chrono::steady_clock::now();
        mm_cmd_set_bank(ctx_, 1);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (use_batch_df_ingest_r6_) {
            encode_dflash_ingest_batch_r6(slot_ids, B_streams);
        } else {
            for (uint32_t i = 0; i < B_streams; ++i) {
                int s = slot_ids[i];
                if (pending_df_cnt_[s] > 0) {
                    encode_dflash_ingest(s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                    pending_df_cnt_[s] = 0;
                }
            }
        }
        for (int l = 0; l < MimoConfig::DFLASH_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_rms_norm(s_df_h_.gpu_addr, DL.attn_norm.gpu_addr, s_df_norm_.gpu_addr, tot_q, H);
            mm_enc_barrier(ctx_);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, tot_q, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, tot_q, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, tot_q, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashBatchHeadPrepParams qp{B_streams, QPS, MimoConfig::DFLASH_Q_HEADS, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_b_qpos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_Q_HEADS, tot_q, 1, 128, 1, 1);

                DFlashBatchHeadPrepParams kp{B_streams, QPS, MimoConfig::DFLASH_KV_HEADS, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_b_qpos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, tot_q, 1, 128, 1, 1);

                DFlashHeadPrepParams vp{tot_q, MimoConfig::DFLASH_KV_HEADS, 0u, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, tot_q, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlashBatchAttnParams ap{B_streams, QPS, MimoConfig::DFLASH_WINDOW, DFLASH_RING, df_kv_stride_, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 5, DL.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_b_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_df_b_ctxs_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_Q_HEADS, tot_q, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_aout_.gpu_addr, DL.o_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, tot_q, 3u);
            mm_enc_barrier(ctx_);
            enc_rms_norm(s_df_h_.gpu_addr, DL.ffn_norm.gpu_addr, s_df_norm_.gpu_addr, tot_q, H);
            mm_enc_barrier(ctx_);
            enc_q8_gu_silu(s_df_norm_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, tot_q);
            mm_enc_barrier(ctx_);
            enc_q8_linear(s_df_mlp_.gpu_addr, DL.down_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, tot_q, 3u);
            mm_enc_barrier(ctx_);
        }
        {
            DFlashGatherDraftParams gp{B_streams, K_draft, H};
            mm_enc_set_pipeline(ctx_, p_df_gather_draft_);
            mm_argtable_set_addr(at_, 0, s_df_h_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_ctx_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tot_draft, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.norm.gpu_addr, s_df_norm_.gpu_addr, tot_draft, H);
        mm_enc_barrier(ctx_);
        enc_q8_linear(s_df_norm_.gpu_addr, DF.lm_head_q8, 0, s_df_logits_.gpu_addr, tot_draft, 0u);
        mm_enc_barrier(ctx_);
        enc_argmax_full(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr, tot_draft, MimoConfig::VOCAB_SIZE);
        float max_batch_temp = 0.0f;
        for (uint32_t i = 0; i < B_streams; ++i) if (temps[i] > max_batch_temp) max_batch_temp = temps[i];
        df_cand_ready_ = false;
        if (max_batch_temp > 0.0f) {
            mm_enc_barrier(ctx_);
            enc_cand_extract_full(s_df_logits_.gpu_addr, tot_draft, max_batch_temp);
            df_cand_ready_ = true;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto tp1 = std::chrono::steady_clock::now();
        double prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ema_prop_batch_ms_[B_streams] = 0.85 * ema_prop_batch_ms_[B_streams] + 0.15 * std::clamp(prop_ms, 0.5, 30.0);

        // 3. Marginal-Cost Bayes-Optimal R* allocation
        const float* dprobs = static_cast<const float*>(s_df_margin_.cpu_ptr);
        uint32_t k_r[MAX_SLOTS] = {};
        if (batch_k_ > 0u) {
            for (uint32_t i = 0; i < B_streams; ++i) k_r[i] = K_draft;
        } else {
            struct Cand { double gain; uint32_t stream; uint32_t pos; };
            Cand cands[MAX_SLOTS * 8];
            uint32_t nc = 0u;
            for (uint32_t i = 0; i < B_streams; ++i) {
                int mode = (temps[i] > 0.0f) ? 1 : 0;
                double surv = 1.0;
                for (uint32_t k = 0; k < K_draft; ++k) {
                    float cal = std::clamp(cal_num_[mode][k] / std::max(cal_den_[mode][k], 1e-3f), 0.35f, 1.15f);
                    double p_hat = std::clamp((double)dprobs[i * K_draft + k] * (double)cal, 0.0, 0.99);
                    surv *= p_hat;
                    cands[nc++] = Cand{surv, i, k};
                }
            }
            std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.stream < b.stream;
            });
            double t_prop = ema_prop_batch_ms_[B_streams];
            double best_rate = (double)B_streams / (t_prop + ema_ver_batch_ms_[B_streams][B_streams]);
            uint32_t best_R = 0u;
            double sum_g = 0.0;
            uint32_t r_lim = std::min<uint32_t>(nc, (max_m > B_streams) ? (max_m - B_streams) : 0u);
            for (uint32_t R = 1u; R <= r_lim; ++R) {
                sum_g += cands[R - 1u].gain;
                uint32_t M = B_streams + R;
                double rate = ((double)B_streams + sum_g) / (t_prop + ema_ver_batch_ms_[B_streams][M]);
                if (rate > best_rate) { best_rate = rate; best_R = R; }
            }
            for (uint32_t t = 0; t < best_R; ++t) k_r[cands[t].stream] += 1u;
        }

        // 4. Pick k_r[i] draft tokens per stream
        int32_t draft_toks[MAX_SLOTS][8];
        std::vector<FilteredDist> q_dists(tot_draft);
        const int32_t* dtok_gpu = static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
        bool any_stoch = false;
        for (uint32_t i = 0; i < B_streams; ++i) {
            if (temps[i] > 0.0f) any_stoch = true;
            for (uint32_t k = 0; k < k_r[i]; ++k) {
                uint32_t d_idx = i * K_draft + k;
                if (temps[i] > 0.0f) {
                    q_dists[d_idx] = build_dflash_dist(d_idx, temps[i], top_ks[i], top_ps[i]);
                    draft_toks[i][k] = sample_dist(q_dists[d_idx], rngs[i]);
                } else {
                    draft_toks[i][k] = dtok_gpu[d_idx];
                }
            }
        }

        // 5. Pack M_tot tokens and run Dual-Mac TP=2 Target Verify!
        int32_t tids[MAX_VERIFY_B];
        int32_t sids[MAX_VERIFY_B];
        uint32_t pids[MAX_VERIFY_B];
        uint32_t row_off[MAX_SLOTS] = {};
        uint32_t M_tot = 0u;
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            row_off[i] = M_tot;
            tids[M_tot] = anchors[i]; sids[M_tot] = s; pids[M_tot] = st;
            ++M_tot;
            for (uint32_t k = 0; k < k_r[i]; ++k) {
                tids[M_tot] = draft_toks[i][k];
                sids[M_tot] = s;
                pids[M_tot] = st + 1u + k;
                ++M_tot;
            }
        }
        auto tv0 = std::chrono::steady_clock::now();
        if (trace_spec_) prof_reset();
        forward_batch_var(tids, sids, pids, M_tot, any_stoch, true, max_batch_temp);
        auto tv1 = std::chrono::steady_clock::now();
        double ver_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        uint32_t max_pos = 0u;
        for (uint32_t i = 0; i < B_streams; ++i) max_pos = std::max(max_pos, slot_seq_len_[slot_ids[i]]);
        if (max_pos < 2048u) update_ver_batch_ema(B_streams, M_tot, ver_ms);

        // 6. Exact lossless verification per stream
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            uint32_t r0 = row_off[i];
            uint32_t ki = k_r[i];
            uint32_t acc = 0;
            int32_t bonus = 0;
            if (temps[i] <= 0.0f) {
                while (acc < ki && draft_toks[i][acc] == merged_tok_[r0 + acc]) {
                    emitted_out[i * 8u + acc] = draft_toks[i][acc];
                    ++acc;
                }
                bonus = merged_tok_[r0 + acc];
                emitted_out[i * 8u + acc] = bonus;
            } else {
                bool rejected = false;
                for (uint32_t k = 0; k < ki; ++k) {
                    auto p_dist = build_target_dist(r0 + k, temps[i], top_ks[i], top_ps[i]);
                    int32_t dtok = draft_toks[i][k];
                    float pv = dist_prob(p_dist, dtok);
                    float qv = dist_prob(q_dists[i * K_draft + k], dtok);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rngs[i]) <= ratio) {
                        emitted_out[i * 8u + acc] = dtok;
                        ++acc;
                    } else {
                        bonus = sample_residual(p_dist, q_dists[i * K_draft + k], rngs[i]);
                        emitted_out[i * 8u + acc] = bonus;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = build_target_dist(r0 + ki, temps[i], top_ks[i], top_ps[i]);
                    bonus = sample_dist(p_last, rngs[i]);
                    emitted_out[i * 8u + acc] = bonus;
                }
            }
            if (ki > 0u) {
                int mode = (temps[i] > 0.0f) ? 1 : 0;
                constexpr float DECAY = 0.985f;
                uint32_t obs_end = std::min(ki, acc + 1u);
                for (uint32_t k = 0u; k < obs_end; ++k) {
                    float y = (k < acc) ? 1.0f : 0.0f;
                    cal_num_[mode][k] = DECAY * cal_num_[mode][k] + y;
                    cal_den_[mode][k] = DECAY * cal_den_[mode][k] + dprobs[i * K_draft + k];
                }
            }
            uint32_t n_commit = acc + 1u;
            cnts_out[i] = (int32_t)n_commit;
            slot_seq_len_[s] = st + n_commit;
            pending_df_row_off_[s] = r0;
            pending_df_pos_[s] = st;
            pending_df_cnt_[s] = n_commit;
            slot_df_len_[s] = st + n_commit;
            new_anchors[i] = bonus;
            df_stats_.proposed += ki;
            df_stats_.accepted += acc;
            df_stats_.emitted += n_commit;
        }
        df_stats_.cycles += 1;
        if (trace_spec_) {
            static uint32_t c4_tr = 0;
            if (++c4_tr <= 8) {
                uint32_t te = 0; for (uint32_t i = 0; i < B_streams; ++i) te += (uint32_t)cnts_out[i];
                fprintf(stderr, "  [c4 cyc=%u] prop=%.2fms M=%u ver=%.2fms (ag=%.1f ar=%.1f mg=%.1f mr=%.1f) emit=%u\n",
                        c4_tr, prop_ms, M_tot, ver_ms,
                        prof_attn_gpu_, prof_attn_rdma_, prof_moe_gpu_, prof_moe_rdma_, te);
            }
        }
    }

        // Detailed Dual-Mac Timing Profile (Rank 0 only)
    void profile_breakdown(int slot, int32_t anchor_tok) {
        if (rank_ != 0) return;
        uint32_t start = slot_seq_len_[slot];
        int32_t toks[24];
        for (int i = 0; i < 24; ++i) toks[i] = anchor_tok + i;

        if (weights_.dflash.loaded) dflash_draft_block(slot, anchor_tok, start);
        forward_single_slot(slot, toks, 8u, start, true, weights_.dflash.loaded, false);

        auto bench_ms = [&](auto fn, int iters) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        printf("=== DUAL-MAC MIMO-PRO PROFILE BREAKDOWN ===\n");
        // Empty CB submit+wait overhead
        double cb_us = bench_ms([&]() {
            mm_cmd_set_bank(ctx_, 0);
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }, 50) * 1000.0;
        printf("Empty CB submit+wait (spin): %.1f us (x140 = %.2f ms)\n", cb_us, cb_us * 140.0 / 1000.0);

        if (weights_.dflash.loaded) {
            double df_ms = bench_ms([&]() { dflash_draft_block(slot, anchor_tok, start); }, 5);
            double ing_ms = bench_ms([&]() { dflash_ingest_captured(slot, 0u, 5u, start); }, 5);
            printf("dflash_draft_block (5L Q4/Q8 + lm_head, B=8): %.2f ms\n", df_ms);
            printf("dflash_ingest_captured (B=5):                 %.2f ms\n", ing_ms);
        }

        // Warm up BOTH ranks right before tracing B=1, B=8, B=16, B=24 so Rank-1 GPU clock is hot!
        forward_single_slot(slot, toks, 8u, start, true, weights_.dflash.loaded, false);
        for (uint32_t B : {1u, 8u, 16u, 24u}) {
            prof_reset();
            prof_trace_ = true;
            printf("--- Layer Trace B=%u ---\n", B);
            forward_single_slot(slot, toks, B, start, true, weights_.dflash.loaded, false);
            prof_trace_ = false;
            printf("target B=%2u (70L TP=2): attn_gpu=%.2f attn_rdma=%.2f moe_gpu=%.2f moe_rdma=%.2f lmh=%.2f (tot=%.2f)\n",
                   B, prof_attn_gpu_, prof_attn_rdma_, prof_moe_gpu_, prof_moe_rdma_, prof_lmh_,
                   prof_attn_gpu_ + prof_attn_rdma_ + prof_moe_gpu_ + prof_moe_rdma_ + prof_lmh_);
        }
        // Test writing o_proj to rdma_send_gpu_ vs s_partial_.gpu_addr!
        {
            const auto& L1 = weights_.layers[1];
            const auto& L50 = weights_.layers[50];
            auto t_o_part = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 0); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_bf16_linear(s_attn_out_.gpu_addr, L1.o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 20);
            auto t_o_rdma = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 0); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_bf16_linear(s_attn_out_.gpu_addr, L1.o_proj.gpu_addr, 0, rdma_send_gpu_[0], 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 20);
            auto t_o_l50 = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 1); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_bf16_linear(s_attn_out_.gpu_addr, L50.o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 20);
            // Measure cold DRAM BW across ALL 70 o_proj weights (7.05 GB > 192 MB SLC!)
            auto t_all70_o = bench_ms([&]() {
                for (int l = 0; l < 70; ++l) {
                    mm_cmd_set_bank(ctx_, MimoConfig::layer_bank(l)); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                    mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                }
            }, 3);
            auto t_all70_o_1cb = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 0); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 0; l < 35; ++l) enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                mm_cmd_set_bank(ctx_, 1); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 35; l < 70; ++l) enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 3);
            auto t_all70_o_pipe = bench_ms([&]() {
                uint64_t gt[70], ct[70];
                for (int l = 0; l < 70; ++l) { gt[l] = mm_alloc_gpu_ticket(ctx_); ct[l] = mm_alloc_cpu_ticket(ctx_); }
                auto sub_o = [&](int l, uint64_t wc, uint64_t sg) {
                    at_ = at_ring_[l & 1];
                    mm_cmd_set_bank(ctx_, MimoConfig::layer_bank(l)); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                    enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 1u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                    mm_enc_end(ctx_); mm_cmd_submit_pipelined(ctx_, wc, sg);
                };
                sub_o(0, 0, gt[0]);
                for (int l = 0; l < 69; ++l) {
                    sub_o(l + 1, ct[l], gt[l + 1]);
                    mm_wait_gpu_event(ctx_, gt[l]);
                    mm_signal_cpu_event(ctx_, ct[l]);
                }
                mm_wait_gpu_event(ctx_, gt[69]);
                at_ = at_ring_[0];
            }, 3);
            printf("DIAG o_proj B=1: L1_part=%.3fms L1_rdma_zc=%.3fms L50_part=%.3fms | ALL70_70CB=%.2fms (%.0f GB/s) ALL70_PIPE=%.2fms (%.0f GB/s) ALL70_2CB=%.2fms (%.0f GB/s)\n",
                   t_o_part, t_o_rdma, t_o_l50,
                   t_all70_o, 7046.4 / t_all70_o,
                   t_all70_o_pipe, 7046.4 / t_all70_o_pipe,
                   t_all70_o_1cb, 7046.4 / t_all70_o_1cb);
            // Measure cold DRAM BW across ALL 70 qkv_proj and o_proj at B=8 (12.97 GB total!)
            auto t_all70_qkv_b8 = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 0); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 0; l < 35; ++l) enc_fp8_linear(s_norm_.gpu_addr, weights_.layers[l].qkv_proj, 0, s_qkv_.gpu_addr, 8u, 0);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                mm_cmd_set_bank(ctx_, 1); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 35; l < 70; ++l) enc_fp8_linear(s_norm_.gpu_addr, weights_.layers[l].qkv_proj, 0, s_qkv_.gpu_addr, 8u, 0);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 3);
            auto t_all70_o_b8 = bench_ms([&]() {
                mm_cmd_set_bank(ctx_, 0); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 0; l < 35; ++l) enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 8u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                mm_cmd_set_bank(ctx_, 1); mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                for (int l = 35; l < 70; ++l) enc_bf16_linear(s_attn_out_.gpu_addr, weights_.layers[l].o_proj.gpu_addr, 0, s_partial_.gpu_addr, 8u, MimoConfig::H, MimoConfig::O_IN_DIM, 1u);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }, 3);
            printf("DIAG B=8 2CB: ALL70_qkv=%.2fms (%.0f GB/s) ALL70_o=%.2fms (%.0f GB/s) sum=%.2fms\n",
                   t_all70_qkv_b8, 5926.0 / t_all70_qkv_b8,
                   t_all70_o_b8, 7046.4 / t_all70_o_b8,
                   t_all70_qkv_b8 + t_all70_o_b8);
        }

        // Per-op GPU kernel timestamps on Layer 1 (Bank 0) at B=1, B=4, B=8, B=2048!
        const auto& L1 = weights_.layers[1];
        constexpr uint32_t H = MimoConfig::H;
        auto run_gpu_ms = [&](auto enc_fn) {
            mm_cmd_set_bank(ctx_, 0);
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_fn();
            mm_enc_end(ctx_);
            MMCommitTiming tm{};
            mm_cmd_submit_and_wait(ctx_, &tm);
            return (tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
        };
        for (uint32_t B : {1u, 4u, 8u}) {
            int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
            uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
            for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start + i; }
            run_gpu_ms([&]() {
                enc_bf16_linear(s_norm_.gpu_addr, L1.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, B, MimoConfig::NUM_EXPERTS, H, 0u);
                mm_enc_barrier(ctx_);
                RouterParams rp{B, MimoConfig::NUM_EXPERTS, H, 8u};
                mm_enc_set_pipeline(ctx_, p_router_topk_);
                mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, L1.moe.corr_bias.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                if (B > 1u) {
                    MoeBucketBuildParams bp{B * 8u, MimoConfig::NUM_EXPERTS, MimoConfig::MOE_INTER >> 3, H >> 3, 16u};
                    mm_enc_set_pipeline(ctx_, p_moe_buckets_);
                    mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr); mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                }
            });
            uint32_t uniq_e = (B == 1u) ? 8u : static_cast<const uint32_t*>(s_ind_gu_.cpu_ptr)[1];
            double t_qkv = 0, t_gqa = 0, t_o = 0, t_rtr = 0, t_mgu = 0, t_mdn = 0;
            for (int it = 0; it < 5; ++it) {
                t_qkv += run_gpu_ms([&]() { enc_fp8_linear(s_norm_.gpu_addr, L1.qkv_proj, 0, s_qkv_.gpu_addr, B, 0); });
                t_gqa += run_gpu_ms([&]() {
                    GqaDecodeParams gp{B, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, 192u, 128u, SWA_RING, 1u, 128u, 1u, swa_k_stride_, swa_v_stride_, 0xFFFFFFFFu, 0u, max_pages_per_slot_, 1.0f/std::sqrt(192.0f)};
                    mm_enc_set_pipeline(ctx_, p_gqa_decode_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, kv_swa_k_[0].gpu_addr);
                    mm_argtable_set_addr(at_, 2, kv_swa_v_[0].gpu_addr); mm_argtable_set_addr(at_, 3, L1.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_argtable_set_addr(at_, 8, s_page_table_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, B, 1, 256, 1, 1);
                });
                t_o   += run_gpu_ms([&]() { enc_bf16_linear(s_attn_out_.gpu_addr, L1.o_proj.gpu_addr, 0, s_partial_.gpu_addr, B, H, MimoConfig::O_IN_DIM, 1u); });
                t_rtr += run_gpu_ms([&]() { enc_bf16_linear(s_norm_.gpu_addr, L1.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, B, MimoConfig::NUM_EXPERTS, H, 0u); });
                if (B == 1u) {
                    t_mgu += run_gpu_ms([&]() {
                        MoeMxfp4Params gp{1u, 8u, MimoConfig::MOE_INTER, H};
                        mm_enc_set_pipeline(ctx_, p_moe_gu_mb_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L1.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 3, L1.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, MimoConfig::MOE_INTER >> 2, 8u, 1, 64, 1, 1);
                    });
                    t_mdn += run_gpu_ms([&]() {
                        MoeMxfp4Params dp{1u, 8u, H, MimoConfig::MOE_INTER};
                        mm_enc_set_pipeline(ctx_, p_moe_down_mb_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L1.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 3, L1.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dp, sizeof(dp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, H >> 2, 8u, 1, 64, 1, 1);
                    });
                } else {
                    t_mgu += run_gpu_ms([&]() {
                        MoeBucketNaxParams gup{8u, MimoConfig::MOE_INTER, H, 16u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_gu_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L1.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 7, L1.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                    });
                    t_mdn += run_gpu_ms([&]() {
                        MoeBucketNaxParams dnp{8u, H, MimoConfig::MOE_INTER, 16u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_down_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
                    });
                }
            }
            printf("Per-op L1 B=%u (uniq_E=%u): qkv=%.3f(x70=%.1f) gqa=%.3f o=%.3f(x70=%.1f) rtr=%.3f mgu=%.3f(x69=%.1f) mdn=%.3f(x69=%.1f)\n",
                   B, uniq_e, t_qkv/5, t_qkv/5*70, t_gqa/5, t_o/5, t_o/5*70, t_rtr/5, t_mgu/5, t_mgu/5*69, t_mdn/5, t_mdn/5*69);
        }
        // Also time real 2048-token AND 4096-token prefill chunks!
        for (uint32_t pf_len : {2048u, 4096u}) {
            std::vector<int32_t> pbuf(pf_len, 8420);
            prof_reset();
            auto tpf0 = std::chrono::steady_clock::now();
            forward_single_slot(slot, pbuf.data(), pf_len, 0u, false, false, false);
            auto tpf1 = std::chrono::steady_clock::now();
            double pf_ms = std::chrono::duration<double, std::milli>(tpf1 - tpf0).count();
            printf("PREFILL B=%u: wall=%.1f ms (%.1f tok/s) | attn_gpu=%.1f attn_rdma=%.1f moe_gpu=%.1f moe_rdma=%.1f lmh=%.1f\n",
                   pf_len, pf_ms, (double)pf_len * 1000.0 / pf_ms, prof_attn_gpu_, prof_attn_rdma_, prof_moe_gpu_, prof_moe_rdma_, prof_lmh_);
        }
    }

private:
    void init_page_pool() {
        free_pages_.clear();
        if (rank_ == 0) {
            free_pages_.reserve(num_pool_pages_);
            // Push high-to-low so LIFO pops lowest page IDs (0, 1, 2, ...) first -> minimal faulted RSS!
            for (int64_t p = (int64_t)num_pool_pages_ - 1; p >= 0; --p) {
                free_pages_.push_back((uint32_t)p);
            }
        }
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) slot_pages_[s].clear();
        std::memset(s_page_table_.cpu_ptr, 0, s_page_table_.size);
    }

    void reset_slot_local(int slot) {
        if (rank_ == 0 && !slot_pages_[slot].empty()) {
            // Return pages in reverse order so lower page IDs stay on top of the LIFO stack
            for (auto it = slot_pages_[slot].rbegin(); it != slot_pages_[slot].rend(); ++it) {
                free_pages_.push_back(*it);
            }
        }
        slot_pages_[slot].clear();
        slot_seq_len_[slot] = 0;
        slot_prompt_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        pld_cooldown_[slot] = 0;
        pld_streak_[slot] = 0;
        slot_tokens_[slot].clear();
    }

    void fill_hidden_with_mm(const int32_t* tokens, uint32_t B,
                             const int32_t* mm_rel_pos, const uint16_t* mm_embeds_bf16, uint32_t M_chunk) {
        const uint16_t* emb_tbl = static_cast<const uint16_t*>(weights_.embed_tokens.cpu_ptr);
        uint16_t* hid_dst = static_cast<uint16_t*>(s_hidden_.cpu_ptr);
        constexpr size_t row_bytes = (size_t)MimoConfig::H * sizeof(uint16_t);
        for (uint32_t b = 0; b < B; ++b) {
            int32_t tok = tokens[b];
            if (tok < 0 || tok >= MimoConfig::VOCAB_SIZE) tok = 0;
            std::memcpy(hid_dst + (size_t)b * MimoConfig::H,
                        emb_tbl + (size_t)tok * MimoConfig::H,
                        row_bytes);
        }
        for (uint32_t i = 0; i < M_chunk; ++i) {
            int32_t r = mm_rel_pos[i];
            if (r >= 0 && (uint32_t)r < B) {
                std::memcpy(hid_dst + (size_t)r * MimoConfig::H,
                            mm_embeds_bf16 + (size_t)i * MimoConfig::H,
                            row_bytes);
            }
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }

    int32_t run_single_slot_local(int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
                                  bool compute_all_logits, bool gather_full_logits, bool capture_dflash_h, float cand_temp = 0.0f,
                                  uint32_t tree_row = 0xFFFFFFFFu, uint32_t tree_pos = 0u, uint32_t tree_kv_pos = 0u,
                                  bool precomputed_hidden = false) {
        std::memcpy(s_tok_ids_.cpu_ptr, tokens, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }
        if (tree_row < B) ps[tree_row] = tree_pos;
        run_target_layers_tp2(B, true, slot, start_pos, compute_all_logits, gather_full_logits, capture_dflash_h && (rank_ == 0),
                              cand_temp, tree_row, tree_kv_pos, 0u, precomputed_hidden);
        return merged_tok_[compute_all_logits ? (B - 1u) : 0u];
    }

    void fixup_tree_branch_hit(int slot, uint32_t dst_pos, uint32_t src_pos, uint32_t dst_row, uint32_t src_row) {
        if (rank_ == 0 && rdma_) {
            RpcMsg msg{};
            msg.op = RPC_FIXUP_TREE;
            msg.slot = slot;
            msg.extra = dst_pos;
            msg.extra2 = src_pos;
            rdma_ctrl_broadcast(rdma_, &msg, sizeof(msg));
        }
        fixup_tree_branch_hit_local(slot, dst_pos, src_pos, dst_row, src_row, rank_ == 0 && weights_.dflash.loaded);
    }

    void fixup_tree_branch_hit_local(int slot, uint32_t dst_pos, uint32_t src_pos, uint32_t dst_row, uint32_t src_row, bool copy_df_h) {
        constexpr uint32_t H = MimoConfig::H;
        size_t fk_tok_b = (size_t)MimoConfig::HEAD_DIM * 2ull;
        size_t fv_tok_b = (size_t)MimoConfig::V_HEAD_DIM * 2ull;
        uint32_t s_src = src_pos & (SWA_RING - 1u);
        uint32_t s_dst = dst_pos & (SWA_RING - 1u);

        uint32_t src_pg = slot_pages_[slot][src_pos >> KV_PAGE_SHIFT];
        uint32_t src_in = src_pos & KV_PAGE_MASK;
        uint32_t dst_pg = slot_pages_[slot][dst_pos >> KV_PAGE_SHIFT];
        uint32_t dst_in = dst_pos & KV_PAGE_MASK;

        mm_cmd_set_bank(ctx_, 0);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < MimoConfig::NUM_FULL_LAYERS; ++i) {
            for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                size_t src_el = (((size_t)src_pg * MimoConfig::KV_HEADS + h) * KV_PAGE_SIZE + src_in);
                size_t dst_el = (((size_t)dst_pg * MimoConfig::KV_HEADS + h) * KV_PAGE_SIZE + dst_in);
                mm_enc_copy_buf(ctx_, kv_full_k_[i].buf, kv_full_k_[i].offset + src_el * fk_tok_b,
                                kv_full_k_[i].buf, kv_full_k_[i].offset + dst_el * fk_tok_b, fk_tok_b);
                mm_enc_copy_buf(ctx_, kv_full_v_[i].buf, kv_full_v_[i].offset + src_el * fv_tok_b,
                                kv_full_v_[i].buf, kv_full_v_[i].offset + dst_el * fv_tok_b, fv_tok_b);
            }
        }
        size_t sk_cap_b = (size_t)SWA_RING * MimoConfig::HEAD_DIM * 2ull;
        size_t sv_cap_b = (size_t)SWA_RING * MimoConfig::V_HEAD_DIM * 2ull;
        for (int i = 0; i < MimoConfig::NUM_SWA_LAYERS; ++i) {
            size_t slot_ko = kv_swa_k_[i].offset + (size_t)slot * swa_k_stride_ * 2ull;
            size_t slot_vo = kv_swa_v_[i].offset + (size_t)slot * swa_v_stride_ * 2ull;
            for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)s_src * fk_tok_b,
                                kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)s_dst * fk_tok_b, fk_tok_b);
                mm_enc_copy_buf(ctx_, kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)s_src * fv_tok_b,
                                kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)s_dst * fv_tok_b, fv_tok_b);
            }
        }
        if (copy_df_h) {
            for (int k = 0; k < 5; ++k) {
                mm_enc_copy_buf(ctx_, s_df_cap_h_[k].buf, s_df_cap_h_[k].offset + (size_t)src_row * H * 2ull,
                                s_df_cap_h_[k].buf, s_df_cap_h_[k].offset + (size_t)dst_row * H * 2ull, (size_t)H * 2ull);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void run_batch_local(const int32_t* tok_ids, const int32_t* slot_ids, const uint32_t* pos_ids,
                         uint32_t B, bool gather_full_logits, bool capture_dflash_h, float cand_temp = 0.0f) {
        std::memcpy(s_tok_ids_.cpu_ptr, tok_ids, B * sizeof(int32_t));
        std::memcpy(s_slot_ids_.cpu_ptr, slot_ids, B * sizeof(int32_t));
        std::memcpy(s_pos_ids_.cpu_ptr, pos_ids, B * sizeof(uint32_t));
        run_target_layers_tp2(B, false, 0, 0, true, gather_full_logits, capture_dflash_h && (rank_ == 0), cand_temp);
    }

    void alloc_runtime_buffers() {
        constexpr uint32_t H = MimoConfig::H;
        constexpr uint32_t VL = MimoConfig::VOCAB_LOCAL;
        constexpr uint32_t V = MimoConfig::VOCAB_SIZE;
        constexpr uint32_t MAX_B = PREFILL_CHUNK;

        // 10 Full-attention layers Paged-1024 KV pools (Split Lazy kv_arena_ -> +0.00 GiB cold RSS!
        // Layout: [num_pool_pages_, KV_HEADS=4, KV_PAGE_SIZE=1024, dim] BF16 -> 1.5 MiB K + 1.0 MiB V per page/layer,
        // exact 25.0 GiB total for 1,048,576 pooled tokens across all 10 layers -> Bank 1 + Shared <= 183 GiB!)
        full_k_stride_ = KV_PAGE_SIZE * MimoConfig::KV_HEADS * MimoConfig::HEAD_DIM;
        full_v_stride_ = KV_PAGE_SIZE * MimoConfig::KV_HEADS * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < MimoConfig::NUM_FULL_LAYERS; ++i) {
            kv_full_k_[i] = kv_arena_->alloc((size_t)num_pool_pages_ * full_k_stride_ * 2ull);
            kv_full_v_[i] = kv_arena_->alloc((size_t)num_pool_pages_ * full_v_stride_ * 2ull);
        }
        // 60 SWA-128 layers head-major ring-8192 KV caches (Split Lazy kv_arena_!)
        swa_k_stride_ = SWA_RING * MimoConfig::KV_HEADS * MimoConfig::HEAD_DIM;
        swa_v_stride_ = SWA_RING * MimoConfig::KV_HEADS * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < MimoConfig::NUM_SWA_LAYERS; ++i) {
            kv_swa_k_[i] = kv_arena_->alloc((size_t)num_slots_ * swa_k_stride_ * 2ull);
            kv_swa_v_[i] = kv_arena_->alloc((size_t)num_slots_ * swa_v_stride_ * 2ull);
        }

        // Main activations (Zero-RSS Pool A aliasing for PREFILL_CHUNK = 4224!)
        s_page_table_ = s_arena_->alloc((size_t)MAX_SLOTS * max_pages_per_slot_ * sizeof(uint32_t));
        s_tok_ids_    = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_slot_ids_   = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_pos_ids_    = s_arena_->alloc(MAX_B * sizeof(uint32_t));
        s_gather_idx_ = s_arena_->alloc(MAX_SLOTS * sizeof(uint32_t));
        s_hidden_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_       = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_partial_    = s_arena_->alloc((size_t)MAX_B * H * 2);

        auto sub_slice = [](const Slice& base, size_t off, size_t sz) {
            Slice s = base;
            s.offset += off;
            s.gpu_addr += off;
            s.cpu_ptr = static_cast<uint8_t*>(s.cpu_ptr) + off;
            s.size = sz;
            return s;
        };
        constexpr size_t MB = 1024ull * 1024ull;
        // Pool A (488 MiB): aliases lifetime-disjoint Attention, Split-KV, Split-K, Dense-L0, and MoE scratch!
        s_pool_a_      = s_arena_->alloc(488ull * MB);
        // Attention phase (0..380 MiB, inside 488 MiB Pool A -> 0 extra RSS!)
        s_qkv_         = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::QKV_DIM * 2);
        s_q_rot_       = sub_slice(s_pool_a_, 116ull * MB, (size_t)MAX_B * MimoConfig::Q_DIM * 2);
        s_attn_out_    = sub_slice(s_pool_a_, 220ull * MB, (size_t)MAX_B * MimoConfig::O_IN_DIM * 2);
        s_sk_partial_  = sub_slice(s_pool_a_, 292ull * MB, 16ull * MB); // 64*16384*4*4 = 16 MiB (full SK=4 up to B=64!)
        s_skv_scratch_ = sub_slice(s_pool_a_, 308ull * MB, 72ull * MB); // Split-KV warm tail [<=128, 64, 16, 130] f32
        // Dense L0 MLP phase (0..136 MiB, disjoint from s_sk_partial_ at 292 MiB!)
        s_dense_g_     = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::DENSE_I * 2);
        s_dense_u_     = sub_slice(s_pool_a_, 68ull * MB,  (size_t)MAX_B * MimoConfig::DENSE_I * 2);
        // MoE L1..69 phase (0..488 MiB): s_moe_mid_ (72 MiB) + s_moe_out_ (416 MiB)
        s_moe_mid_     = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::TOP_K * MimoConfig::MOE_INTER * 2);
        s_moe_out_     = sub_slice(s_pool_a_, 72ull * MB,  (size_t)MAX_B * MimoConfig::TOP_K * H * 2);

        // MoE routing metadata (384 experts + Count-Split hi_tile_off)
        s_router_logits_ = s_arena_->alloc((size_t)MAX_B * MimoConfig::NUM_EXPERTS * sizeof(float));
        s_exp_ids_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_exp_weights_   = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(float));
        s_bkt_offsets_   = s_arena_->alloc((MimoConfig::NUM_EXPERTS + 1u) * sizeof(uint32_t));
        s_bkt_sorted_    = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_bkt_tiles_     = s_arena_->alloc((size_t)(HI_TILE_OFF + MimoConfig::NUM_EXPERTS + MAX_B * MimoConfig::TOP_K) * 8u);
        s_ind_gu_        = s_arena_->alloc(16);
        s_ind_down_      = s_arena_->alloc(16);
        s_ind_hi_gu_     = s_arena_->alloc(16);
        s_ind_hi_dn_     = s_arena_->alloc(16);

        // Local sharded logits [MAX_VERIFY_B, 76288] + argmax + GPU candidate extractor (T>0)
        uint32_t chunks = (V + 1023u) / 1024u; // large enough for both VL and V (DFlash)
        s_logits_     = s_arena_->alloc((size_t)MAX_VERIFY_B * VL * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_val2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_part_idx2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_part_sum_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_out_tok_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
        s_out_val_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_out_sum_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_cand_max_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_cand_cnt_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(uint32_t));
        s_cand_ids_   = s_arena_->alloc((size_t)MAX_VERIFY_B * CAND_MAX * sizeof(int32_t));
        s_cand_vals_  = s_arena_->alloc((size_t)MAX_VERIFY_B * CAND_MAX * sizeof(float));
        if (rank_ == 0) full_logits_.resize((size_t)MAX_VERIFY_B * V);

        // Rank-0 DFlash scratch & ring-1024 KV cache (capture buffers sized strictly to DFLASH_RING=1024!)
        if (weights_.dflash.loaded && rank_ == 0) {
            df_kv_stride_ = DFLASH_RING * MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                df_k_ring_[i] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[i] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) s_df_cap_h_[k] = s_arena_->alloc((size_t)DFLASH_RING * H * 2);
            s_df_concat_   = s_arena_->alloc((size_t)DFLASH_RING * 5u * H * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)DFLASH_RING * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)DFLASH_RING * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)DFLASH_RING * MimoConfig::DFLASH_KV_DIM * 2);
            s_df_h_        = s_arena_->alloc((size_t)MAX_VERIFY_B * H * 2);
            s_df_norm_     = s_arena_->alloc((size_t)MAX_VERIFY_B * H * 2);
            s_df_q_        = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_Q_DIM * 2);
            s_df_q_rot_    = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_Q_DIM * 2);
            s_df_k_        = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_KV_DIM * 2);
            s_df_k_rot_    = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_KV_DIM * 2);
            s_df_v_        = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_KV_DIM * 2);
            s_df_v_sc_     = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_KV_DIM * 2);
            s_df_aout_     = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_Q_DIM * 2);
            s_df_mlp_      = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DFLASH_INTER * 2);
            s_df_logits_   = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
            s_df_out_tok_  = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
            s_df_margin_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
            s_df_out_tok2_ = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
            s_df_prob2_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
            s_df_b_slots_  = s_arena_->alloc(MAX_SLOTS * sizeof(int32_t));
            s_df_b_ctxs_   = s_arena_->alloc(MAX_SLOTS * sizeof(uint32_t));
            s_df_b_qpos_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(uint32_t));
            s_df_ing_src_  = s_arena_->alloc((size_t)DFLASH_RING * sizeof(uint32_t));
            s_df_ing_slot_ = s_arena_->alloc((size_t)DFLASH_RING * sizeof(uint32_t));
            s_df_ing_pos_  = s_arena_->alloc((size_t)DFLASH_RING * sizeof(uint32_t));
        }
    }

    // ========================================================================
    // Dispatch Helpers
    // ========================================================================
    void enc_fp8_linear(uint64_t x_addr, const Fp8Linear& w, uint64_t aux_addr, uint64_t y_addr,
                        uint32_t B, uint32_t flags = 0) {
        if (B == 1u) {
            Fp8GemvParams p{1u, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_b1_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (B <= 4u) {
            Fp8GemvParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 3u) >> 2, 1, 128, 1, 1);
        } else if (B <= 8u && !(B >= sk_min_b_ && w.N <= 16384u)) {
            Fp8GemvParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_mb_hi_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 64u && w.N <= 16384u) {
            constexpr uint32_t SK = 4u; // 64*16384*4*4 = 16 MiB exact fit in s_sk_partial_!
            Fp8SkBn32R4Params p{B, w.N, w.K, w.n_kb(), w.scale_shift, SK, flags};
            mm_enc_set_pipeline(ctx_, (B <= 16u) ? p_fp8_sk_m16_r4_ : ((B <= 32u) ? p_fp8_sk_m32_r4_ : p_fp8_sk_m64_r4_));
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            SplitKReduceR4Params rp{B, w.N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_sk_reduce_r4_);
            mm_argtable_set_addr(at_, 0, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, ((uint64_t)B * w.N + 3ull) >> 2, 1, 1, 256, 1, 1);
        } else if (B < 128u) {
            Fp8NaxParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_nax_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        } else {
            Fp8SegR4Params p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_seg128_r4_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t aux_addr, uint64_t y_addr,
                         uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B == 1u) {
            Bf16GemvParams p{1u, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_b1_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (B <= 4u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, (B + 3u) >> 2, 1, 64, 1, 1);
        } else if (B <= 8u && !(B >= sk_min_b_ && (flags & 1u) && N <= 8192u && K >= 4096u)) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_hi_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, (B + 7u) >> 3, 1, 64, 1, 1);
        } else if (B <= 64u && (flags & 1u) && N <= 8192u && K >= 4096u) {
            constexpr uint32_t SK = 4u; // 64*8192*4*4 = 8 MiB exact fit in s_sk_partial_ (384 TGs on o_proj!)
            Bf16SkR4Params p{(int32_t)B, (int32_t)N, (int32_t)K, SK};
            mm_enc_set_pipeline(ctx_, (B <= 16u) ? p_bf16_sk_m16_r4_ : ((B <= 32u) ? p_bf16_sk_m32_r4_ : p_bf16_sk_m64_r4_));
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            SplitKReduceR4Params rp{B, N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_sk_reduce_r4_);
            mm_argtable_set_addr(at_, 0, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, ((uint64_t)B * N + 3ull) >> 2, 1, 1, 256, 1, 1);
        } else if (B >= 128u && (flags & 1u) && (N % 128u) == 0u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_swiz_64x128_r4_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
        } else {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        }
    }

    void enc_rms_norm(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, MimoConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, y_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_vec_add_rms_norm(uint64_t hidden_addr, uint64_t delta_addr, uint64_t w_addr, uint64_t norm_out_addr,
                              uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, MimoConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_vec_add_rms_norm_);
        mm_argtable_set_addr(at_, 0, hidden_addr);
        mm_argtable_set_addr(at_, 1, delta_addr);
        mm_argtable_set_addr(at_, 2, w_addr);
        mm_argtable_set_addr(at_, 3, norm_out_addr);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_q8_linear(uint64_t x_addr, const Q8Linear& w, uint64_t aux_addr, uint64_t y_addr,
                       uint32_t B, uint32_t flags) {
        bool use_bm64 = (B > 16u);
        bool use_nax = (B > 8u) || (df_use_nax_c1_ && B >= 7u);
        bool use_q4_2r = (!use_nax && w.is_q4 && B <= 8u);
        Q8NaxParams p{B, w.N, w.K, flags};
        if (use_bm64) mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_nax_bm64_r6_ : p_q8_nax_bm64_r6_);
        else if (use_nax) mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_nax_gemm_ : p_q8_nax_gemm_);
        else if (use_q4_2r) mm_enc_set_pipeline(ctx_, p_q4_mb_2r_);
        else mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_mb_ : p_q8_nax_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
        mm_argtable_set_addr(at_, 4, y_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (use_bm64) mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        else if (use_nax) mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        else if (use_q4_2r) mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        else if (!w.is_q4) mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        else mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
    }

    void enc_q8_gu_silu(uint64_t x_addr, const Q8Linear& wg, const Q8Linear& wu, uint64_t y_addr, uint32_t B) {
        bool use_bm64 = (B > 16u && wg.is_q4);
        bool use_nax = (B > 8u) || (df_use_nax_c1_ && B >= 7u);
        Q8NaxParams p{B, wg.N, wg.K, 1u};
        if (use_bm64) mm_enc_set_pipeline(ctx_, p_q4_gu_nax_bm64_r6_);
        else if (use_nax) mm_enc_set_pipeline(ctx_, wg.is_q4 ? p_q4_gu_nax_gemm_ : p_q8_gu_nax_gemm_);
        else mm_enc_set_pipeline(ctx_, wg.is_q4 ? p_q4_gu_mb_ : p_q8_gu_nax_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, wu.w.gpu_addr);
        mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
        mm_argtable_set_addr(at_, 5, y_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (use_bm64) mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        else if (use_nax) mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        else if (!wg.is_q4) mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        else mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
    }

    void enc_argmax_top2(uint64_t logits_addr, uint64_t out_tok_addr, uint64_t out_prob_addr,
                         uint64_t out_tok2_addr, uint64_t out_prob2_addr, uint32_t B, uint32_t V) {
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax_top2_1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_part_idx2_.gpu_addr);
        mm_argtable_set_addr(at_, 5, s_part_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 6, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax_top2_2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_idx2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_part_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 5, out_tok_addr);
        mm_argtable_set_addr(at_, 6, out_prob_addr);
        mm_argtable_set_addr(at_, 7, out_tok2_addr);
        mm_argtable_set_addr(at_, 8, out_prob2_addr);
        mm_argtable_set_addr(at_, 9, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_argmax_full(uint64_t logits_addr, uint64_t out_tok_addr, uint64_t out_margin_addr, uint32_t B, uint32_t V) {
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, out_tok_addr);
        mm_argtable_set_addr(at_, 4, out_margin_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_argmax_local(uint64_t logits_addr, uint32_t B, uint32_t VL) {
        uint32_t chunks = (VL + 1023u) / 1024u;
        ArgmaxParams p{B, VL, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax2_local_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_out_tok_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_out_val_.gpu_addr);
        mm_argtable_set_addr(at_, 5, s_out_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 6, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_cand_extract_full(uint64_t logits_addr, uint32_t B, float max_temp) {
        const uint32_t V = MimoConfig::VOCAB_SIZE;
        const uint32_t chunks = (V + 1023u) / 1024u;
        const float eff_t = std::max(max_temp, 1e-5f);
        CandExtractParams p{B, V, chunks, CAND_MAX, 0u, 18.0f * eff_t};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_cand_max_r4_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_cand_max_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_cand_cnt_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_cand_filter_r4_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_cand_max_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_cand_cnt_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_cand_ids_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_cand_vals_.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
    }

    // ========================================================================
    // Full 70-Layer Dual-Mac TP=2 Forward Pass
    // Move 37 R2: 1-Ahead GPU-Side Pre-Submission + Zero-Barrier Ping-Pong RDMA!
    // ========================================================================
    void run_target_layers_tp2(uint32_t B, bool single_slot, int slot, uint32_t start_pos,
                               bool compute_all_logits, bool gather_full_logits, bool capture_dflash_h,
                               float cand_temp = 0.0f, uint32_t tree_row = 0xFFFFFFFFu, uint32_t tree_kv_pos = 0u,
                               uint32_t gather_K = 0u, bool precomputed_hidden = false) {
        constexpr uint32_t H = MimoConfig::H;
        const size_t act_elems = (size_t)B * H;
        const size_t act_bytes = act_elems * 2;
        const size_t stream_cap = rdma_ ? ((size_t)std::max(1, rdma_num_rails(rdma_)) * (1024u * 1024u)) : 0u;
        const bool use_zc_rdma = (rdma_ != nullptr && rdma_send_gpu_[0] != 0 && rdma_send_gpu_[1] != 0 && act_bytes <= rdma_slot_bytes(rdma_));
        const bool use_stream_rdma = (use_zc_rdma && use_rdma_stream_ && use_pipe_cb_ && act_bytes <= stream_cap);
        auto partial_gpu_for = [&](int step) -> uint64_t {
            if (!use_zc_rdma) return s_partial_.gpu_addr;
            return use_stream_rdma ? rdma_send_gpu_[step & 1] : rdma_send_gpu_[0];
        };
        uint16_t* partial_cpu_s0 = use_zc_rdma ? static_cast<uint16_t*>(rdma_send_buf_slot(rdma_, 0))
                                               : static_cast<uint16_t*>(s_partial_.cpu_ptr);
        uint32_t logit_B = (gather_K > 0u) ? gather_K : (compute_all_logits ? B : 1u);
        const bool use_cpu_norm = (cpu_norm_enabled_ && rdma_ != nullptr && B <= 64u && gather_K == 0u);

        const uint32_t df_cap_off = (B > DFLASH_RING) ? (B - DFLASH_RING) : 0u;
        const size_t df_cap_byte_off = (size_t)df_cap_off * H * 2;
        const size_t df_cap_bytes = (size_t)(B - df_cap_off) * H * 2;
        int df_cap_slot = 0;
        auto encode_step = [&](int s) {
            if (s == 140) {
                uint64_t prev_partial = partial_gpu_for(139);
                mm_cmd_set_bank(ctx_, 1);
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (use_cpu_norm) {
                    // CPU NEON already computed hidden += delta, DFlash capture[4], and final RMSNorm into s_norm_[0..logit_B-1]!
                    enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, logit_B, MimoConfig::VOCAB_LOCAL, H, 0u);
                } else if (gather_K > 0u) {
                    // Batched cold prefill: update s_hidden_ + RMSNorm into s_qkv_, capture DFlash[4], gather K last rows into s_norm_!
                    enc_vec_add_rms_norm(s_hidden_.gpu_addr, prev_partial, weights_.norm_w.gpu_addr, s_qkv_.gpu_addr, B, H);
                    mm_enc_barrier(ctx_);
                    if (capture_dflash_h) {
                        mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + df_cap_byte_off, s_df_cap_h_[4].buf, s_df_cap_h_[4].offset, df_cap_bytes);
                        mm_enc_barrier(ctx_);
                    }
                    GatherRowsParams grp{gather_K, H};
                    mm_enc_set_pipeline(ctx_, p_gather_rows_r5_);
                    mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_gather_idx_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &grp, sizeof(grp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, gather_K, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, logit_B, MimoConfig::VOCAB_LOCAL, H, 0u);
                } else if (capture_dflash_h) {
                    enc_vec_add_rms_norm(s_hidden_.gpu_addr, prev_partial, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, B, H);
                    mm_enc_barrier(ctx_);
                    mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + df_cap_byte_off, s_df_cap_h_[4].buf, s_df_cap_h_[4].offset, df_cap_bytes);
                    mm_enc_barrier(ctx_);
                    uint64_t norm_src = compute_all_logits ? s_norm_.gpu_addr : (s_norm_.gpu_addr + (uint64_t)(B - 1u) * H * 2);
                    enc_bf16_linear(norm_src, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, logit_B, MimoConfig::VOCAB_LOCAL, H, 0u);
                } else {
                    uint64_t h_src = compute_all_logits ? s_hidden_.gpu_addr : (s_hidden_.gpu_addr + (uint64_t)(B - 1u) * H * 2);
                    uint64_t d_src = compute_all_logits ? prev_partial       : (prev_partial       + (uint64_t)(B - 1u) * H * 2);
                    enc_vec_add_rms_norm(h_src, d_src, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, logit_B, H);
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, logit_B, MimoConfig::VOCAB_LOCAL, H, 0u);
                }
                mm_enc_barrier(ctx_);
                enc_argmax_local(s_logits_.gpu_addr, logit_B, MimoConfig::VOCAB_LOCAL);
                mm_enc_end(ctx_);
                return;
            }
            int l = s >> 1;
            const auto& L = weights_.layers[l];
            uint64_t partial_gpu = partial_gpu_for(s);
            uint64_t prev_partial = (s > 0) ? partial_gpu_for(s - 1) : partial_gpu;
            mm_cmd_set_bank(ctx_, MimoConfig::layer_bank(l));
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if ((s & 1) == 0) {
                if (l == 0) {
                    if (!precomputed_hidden) {
                        EmbedParams ep{B, H};
                        mm_enc_set_pipeline(ctx_, p_embed_);
                        mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
                    mm_enc_barrier(ctx_);
                } else if (!use_cpu_norm) {
                    enc_vec_add_rms_norm(s_hidden_.gpu_addr, prev_partial, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
                    if (capture_dflash_h && df_cap_slot < 4 && (l - 1) == MimoConfig::DFLASH_TARGET_IDS[df_cap_slot]) {
                        mm_enc_barrier(ctx_);
                        mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + df_cap_byte_off,
                                        s_df_cap_h_[df_cap_slot].buf, s_df_cap_h_[df_cap_slot].offset, df_cap_bytes);
                        ++df_cap_slot;
                    }
                    mm_enc_barrier(ctx_);
                }
                enc_fp8_linear(s_norm_.gpu_addr, L.qkv_proj, 0, s_qkv_.gpu_addr, B, 0);
                mm_enc_barrier(ctx_);

                const Slice& kc = L.is_swa ? kv_swa_k_[swa_idx_[l]] : kv_full_k_[full_idx_[l]];
                const Slice& vc = L.is_swa ? kv_swa_v_[swa_idx_[l]] : kv_full_v_[full_idx_[l]];
                uint32_t cap = L.is_swa ? SWA_RING : max_ctx_;
                uint32_t sk  = L.is_swa ? swa_k_stride_ : full_k_stride_;
                uint32_t sv  = L.is_swa ? swa_v_stride_ : full_v_stride_;
                bool use_hm_nax   = (single_slot && B >= 16u && tree_row == 0xFFFFFFFFu);
                bool use_full_nax = (use_hm_nax && !L.is_swa);
                bool use_swa_nax  = (use_hm_nax &&  L.is_swa);
                {
                    QkvPrepParams qp{
                        B, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM,
                        L.qkv_proj.N, cap, L.is_swa ? 1u : 0u, use_hm_nax ? 1u : 0u, sk, sv, tree_row, tree_kv_pos,
                        max_pages_per_slot_,
                        L.is_swa ? MimoConfig::SWA_ROPE_THETA : MimoConfig::FULL_ROPE_THETA,
                        MimoConfig::V_SCALE
                    };
                    mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                    mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_slot_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_pos_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, kc.gpu_addr);
                    mm_argtable_set_addr(at_, 5, vc.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                    mm_argtable_set_addr(at_, 7, s_page_table_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS + MimoConfig::KV_HEADS, B, 1, 192, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                float attn_scale = 1.0f / std::sqrt((float)MimoConfig::HEAD_DIM);
                if (use_full_nax && B <= 128u && start_pos >= 1024u) {
                    // Move 37 R3 Split-KV BK=128 2-Barrier Full Attention NAX (Paged-1024, warm prefix tails!)
                    uint32_t total_kv = start_pos + B;
                    uint32_t SKV = std::min(16u, std::max(2u, (total_kv + 511u) / 512u));
                    GqaSplitKVR5Params gp{B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, cap, SKV, sk, sv, max_pages_per_slot_, attn_scale};
                    uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
                    size_t po_bytes = (size_t)B * MimoConfig::Q_HEADS * SKV * 128u * sizeof(float);
                    size_t pm_bytes = (size_t)B * MimoConfig::Q_HEADS * SKV * sizeof(float);
                    uint64_t po_addr = s_skv_scratch_.gpu_addr;
                    uint64_t pm_addr = po_addr + po_bytes;
                    uint64_t pl_addr = pm_addr + pm_bytes;
                    mm_enc_set_pipeline(ctx_, p_gqa_full_skv_bk128_r5_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                    mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                    mm_argtable_set_addr(at_, 3, po_addr);
                    mm_argtable_set_addr(at_, 4, pm_addr);
                    mm_argtable_set_addr(at_, 5, pl_addr);
                    mm_argtable_set_addr(at_, 6, pa);
                    mm_argtable_set_addr(at_, 7, s_page_table_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, SKV, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    mm_enc_set_pipeline(ctx_, p_gqa_full_skv_red_r5_);
                    mm_argtable_set_addr(at_, 0, po_addr);
                    mm_argtable_set_addr(at_, 1, pm_addr);
                    mm_argtable_set_addr(at_, 2, pl_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, pa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, B, 1, 128, 1, 1);
                } else if (use_full_nax) {
                    // Move 37 R3 2-Barrier fast::exp2 BQ=32 BK=128 Full Attention NAX (Paged-1024)
                    GqaPrefillParams gp{B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, cap, 0u, MimoConfig::SWA_WINDOW, 0u, sk, sv, max_pages_per_slot_, attn_scale};
                    mm_enc_set_pipeline(ctx_, p_gqa_full_bk128_r5_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                    mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_argtable_set_addr(at_, 5, s_page_table_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                } else if (use_swa_nax) {
                    // Move 37 R3 Direct-Device Head-Major Zero-smQ/smK/smV SWA-128 NAX (60/70 layers!)
                    GqaPrefillParams gp{B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, cap, 1u, MimoConfig::SWA_WINDOW, 1u, sk, sv, max_pages_per_slot_, attn_scale};
                    mm_enc_set_pipeline(ctx_, p_gqa_swa_direct_r5_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                    mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                } else {
                    GqaDecodeParams gp{B, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM, cap, L.is_swa ? 1u : 0u, MimoConfig::SWA_WINDOW, L.is_swa ? 1u : 0u, sk, sv, tree_row, tree_kv_pos, max_pages_per_slot_, attn_scale};
                    mm_enc_set_pipeline(ctx_, p_gqa_decode_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                    mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.is_swa ? L.attn_sink.gpu_addr : s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_argtable_set_addr(at_, 8, s_page_table_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, B, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
                enc_bf16_linear(s_attn_out_.gpu_addr, L.o_proj.gpu_addr, 0, partial_gpu, B, H, MimoConfig::O_IN_DIM, 1u);
            } else {
                if (!use_cpu_norm) {
                    enc_vec_add_rms_norm(s_hidden_.gpu_addr, prev_partial, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
                    mm_enc_barrier(ctx_);
                }
                if (!L.is_moe) {
                    if (B == 1u) {
                        Fp8GemvParams p{1u, MimoConfig::DENSE_I, H, H >> 7, 7u, 0u};
                        mm_enc_set_pipeline(ctx_, p_fp8_gu_b1_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.dense_mlp.gate.w.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L.dense_mlp.gate.s.gpu_addr);
                        mm_argtable_set_addr(at_, 3, L.dense_mlp.up.w.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.dense_mlp.up.s.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (MimoConfig::DENSE_I + 3u) >> 2, 1, 1, 64, 1, 1);
                    } else if (B <= 8u) {
                        Fp8GemvParams p{B, MimoConfig::DENSE_I, H, H >> 7, 7u, 0u};
                        mm_enc_set_pipeline(ctx_, p_fp8_gu_mb_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.dense_mlp.gate.w.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L.dense_mlp.gate.s.gpu_addr);
                        mm_argtable_set_addr(at_, 3, L.dense_mlp.up.w.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.dense_mlp.up.s.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (MimoConfig::DENSE_I + 3u) >> 2, (B + 3u) >> 2, 1, 64, 1, 1);
                    } else {
                        enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.gate, 0, s_dense_g_.gpu_addr, B, 0);
                        enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.up,   0, s_dense_u_.gpu_addr, B, 0);
                        mm_enc_barrier(ctx_);
                        PairElemParams pp{B * MimoConfig::DENSE_I};
                        mm_enc_set_pipeline(ctx_, p_silu_pair_);
                        mm_argtable_set_addr(at_, 0, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_dense_u_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                    enc_fp8_linear(s_dense_g_.gpu_addr, L.dense_mlp.down, 0, partial_gpu, B, 0u);
                } else {
                    enc_bf16_linear(s_norm_.gpu_addr, L.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, B, MimoConfig::NUM_EXPERTS, H, 0u);
                    mm_enc_barrier(ctx_);
                    if (B == 1u) {
                        RouterParams rp{1u, MimoConfig::NUM_EXPERTS, H, MimoConfig::TOP_K};
                        mm_enc_set_pipeline(ctx_, p_router_topk_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeMxfp4Params gp{1u, MimoConfig::TOP_K, MimoConfig::MOE_INTER, H};
                        mm_enc_set_pipeline(ctx_, p_moe_gu_mb_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 3, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (MimoConfig::MOE_INTER + 3u) >> 2, MimoConfig::TOP_K, 1, 64, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeMxfp4Params dp{1u, MimoConfig::TOP_K, H, MimoConfig::MOE_INTER};
                        mm_enc_set_pipeline(ctx_, p_moe_down_mb_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 3, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dp, sizeof(dp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, (H + 3u) >> 2, MimoConfig::TOP_K, 1, 64, 1, 1);
                        mm_enc_barrier(ctx_);
                    } else if (B >= 128u) {
                        // Move 37 R2 Tier-3 Prefill: Direct-Gather BM=128 BN=64(32G+32U) BK=128 8-SG MXFP4 MoE!
                        // Zero silu_pair_bf16 (-69 dispatches), zero bank conflicts (Ws[64*136])!
                        RouterParams rp{B, MimoConfig::NUM_EXPERTS, H, MimoConfig::TOP_K};
                        mm_enc_set_pipeline(ctx_, p_router_topk_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeBkt128R4Params bp{B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, 128u, MimoConfig::MOE_INTER >> 5, H >> 6};
                        mm_enc_set_pipeline(ctx_, p_moe_bkt128_r4_);
                        mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeSegR4Params gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H};
                        mm_enc_set_pipeline(ctx_, p_moe_up_seg128_r4_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeSegR4Params dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER};
                        mm_enc_set_pipeline(ctx_, p_moe_dn_seg128_r4_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    } else if (B >= 16u && B < 128u && moe_split_thresh_ < 999u) {
                        // Move 37 R3 Count-Split Double-Buffered BM=16 MXFP4 NAX (384 experts, B=16..127):
                        //   c <= split_thresh -> zero-barrier GEMV (ver_gu_r4 / ver_dn_r4)
                        //   c >  split_thresh -> 2-SG Double-Buffered BM=16 NAX (nax16_db_gu / dn)
                        //   Both run CONCURRENTLY in the SAME GPU wave with ZERO gather/scatter & ZERO extra barriers!
                        RouterBktSplitR6Params rbp{
                            B, MimoConfig::NUM_EXPERTS, MimoConfig::TOP_K, moe_split_thresh_, HI_TILE_OFF,
                            (uint32_t)(MimoConfig::MOE_INTER >> 3), (uint32_t)(H >> 3),
                            (uint32_t)(MimoConfig::MOE_INTER >> 5), (uint32_t)(H >> 6)
                        };
                        mm_enc_set_pipeline(ctx_, p_router_bkt_split_r6_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, s_ind_gu_.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_ind_down_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, s_ind_hi_gu_.gpu_addr);
                        mm_argtable_set_addr(at_, 10, s_ind_hi_dn_.gpu_addr);
                        mm_argtable_set_addr(at_, 11, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        if (moe_split_thresh_ > 0u) {
                            MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, 32u};
                            mm_enc_set_pipeline(ctx_, p_moe_ver_gu_r4_);
                            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                            mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                            mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                            mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                            mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                        }
                        {
                            MoeNax16R6Params gup_hi{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, HI_TILE_OFF};
                            mm_enc_set_pipeline(ctx_, p_moe_nax16_db_gu_r6_);
                            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                            mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                            mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                            mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                            mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup_hi, sizeof(gup_hi)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg_indirect(ctx_, s_ind_hi_gu_.gpu_addr, 64, 1, 1);
                        }
                        mm_enc_barrier(ctx_);

                        if (moe_split_thresh_ > 0u) {
                            MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, 32u};
                            mm_enc_set_pipeline(ctx_, p_moe_ver_dn_r4_);
                            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                            mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                            mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
                        }
                        {
                            MoeNax16R6Params dnp_hi{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, HI_TILE_OFF};
                            mm_enc_set_pipeline(ctx_, p_moe_nax16_db_dn_r6_);
                            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                            mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                            mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp_hi, sizeof(dnp_hi)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg_indirect(ctx_, s_ind_hi_dn_.gpu_addr, 64, 1, 1);
                        }
                        mm_enc_barrier(ctx_);
                    } else {
                        bool use_nax = (B >= 33u);
                        uint32_t tm = use_nax ? 64u : 32u;
                        uint32_t n_tiles_gu   = use_nax ? (uint32_t)((MimoConfig::MOE_INTER >> 6) * 2u) : (uint32_t)(MimoConfig::MOE_INTER >> 3);
                        uint32_t n_tiles_down = use_nax ? (uint32_t)(H >> 6) : (uint32_t)(H >> 3);
                        if (B <= 32u) {
                            // Fused 1-TG Router TopK + Bucket Build (kills 69 dispatches + 69 device barriers!)
                            RouterBucketsParams rbp{B, MimoConfig::NUM_EXPERTS, MimoConfig::TOP_K, n_tiles_gu, n_tiles_down, tm};
                            mm_enc_set_pipeline(ctx_, p_router_topk_buckets_);
                            mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 7, s_ind_gu_.gpu_addr);
                            mm_argtable_set_addr(at_, 8, s_ind_down_.gpu_addr);
                            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx_);
                        } else {
                            RouterParams rp{B, MimoConfig::NUM_EXPERTS, H, MimoConfig::TOP_K};
                            mm_enc_set_pipeline(ctx_, p_router_topk_);
                            mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx_);

                            MoeBucketBuildParams bp{B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, n_tiles_gu, n_tiles_down, tm};
                            mm_enc_set_pipeline(ctx_, p_moe_buckets_);
                            mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                            mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                            mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx_);
                        }

                        MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, tm};
                        mm_enc_set_pipeline(ctx_, use_nax ? p_moe_bkt_gu_ : p_moe_ver_gu_r4_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                        if (use_nax) {
                            mm_argtable_set_addr(at_, 9, s_moe_out_.gpu_addr);
                            mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        } else {
                            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        }
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                        mm_enc_barrier(ctx_);
                        if (use_nax) {
                            PairElemParams pp{B * MimoConfig::TOP_K * MimoConfig::MOE_INTER};
                            mm_enc_set_pipeline(ctx_, p_silu_pair_);
                            mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 1, s_moe_out_.gpu_addr);
                            mm_argtable_set_addr(at_, 2, s_moe_mid_.gpu_addr);
                            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx_);
                        }

                        MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, tm};
                        mm_enc_set_pipeline(ctx_, use_nax ? p_moe_bkt_down_ : p_moe_ver_dn_r4_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    {
                        MoeCombineAddParams cp{B, H, MimoConfig::TOP_K};
                        mm_enc_set_pipeline(ctx_, p_moe_combine_partial_);
                        mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, partial_gpu);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 8u, B, 1, 256, 1, 1);
                    }
                }
            }
            mm_enc_end(ctx_);
        };

        int df_cap_slot_cpu = 0;
        auto run_rdma_step = [&](int s) {
            if (!rdma_) return;
            if (!use_cpu_norm) {
                if (use_stream_rdma) {
                    uint16_t* dst_p = static_cast<uint16_t*>(rdma_send_buf_slot(rdma_, s & 1));
                    rdma_stream_allreduce_sum_bf16(rdma_, s & 1, dst_p, act_elems);
                } else {
                    rdma_allreduce_sum_bf16(rdma_, partial_cpu_s0, partial_cpu_s0, act_elems);
                }
                return;
            }
            const uint16_t* nw = nullptr;
            uint32_t row_start = 0u, row_count = B;
            if (s < 139) {
                int l = s >> 1;
                if ((s & 1) == 0) nw = static_cast<const uint16_t*>(weights_.layers[l].ffn_norm.cpu_ptr);
                else              nw = static_cast<const uint16_t*>(weights_.layers[l + 1].attn_norm.cpu_ptr);
            } else {
                nw = static_cast<const uint16_t*>(weights_.norm_w.cpu_ptr);
                row_start = compute_all_logits ? 0u : (B - 1u);
                row_count = logit_B;
            }
            if (use_stream_rdma) {
                rdma_stream_allreduce_add_rmsnorm_bf16(
                    rdma_, s & 1,
                    static_cast<uint16_t*>(s_hidden_.cpu_ptr), nw,
                    static_cast<uint16_t*>(s_norm_.cpu_ptr),
                    B, H, MimoConfig::RMS_EPS, row_start, row_count
                );
            } else {
                rdma_allreduce_add_rmsnorm_bf16(
                    rdma_, partial_cpu_s0,
                    static_cast<uint16_t*>(s_hidden_.cpu_ptr), nw,
                    static_cast<uint16_t*>(s_norm_.cpu_ptr),
                    B, H, MimoConfig::RMS_EPS, row_start, row_count
                );
            }
            if (capture_dflash_h && (s & 1) == 1) {
                int l = s >> 1;
                if (l == 69) {
                    std::memcpy(s_df_cap_h_[4].cpu_ptr, s_hidden_.cpu_ptr, act_bytes);
                } else if (df_cap_slot_cpu < 4 && l == MimoConfig::DFLASH_TARGET_IDS[df_cap_slot_cpu]) {
                    std::memcpy(s_df_cap_h_[df_cap_slot_cpu].cpu_ptr, s_hidden_.cpu_ptr, act_bytes);
                    ++df_cap_slot_cpu;
                }
            }
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        };

        const bool use_db_prefill = (db_prefill_enabled_ && rdma_ != nullptr && use_pipe_cb_ && single_slot &&
                                     !compute_all_logits && gather_K == 0u && tree_row == 0xFFFFFFFFu &&
                                     B >= 2048u && !use_zc_rdma);

        if (use_db_prefill) {
            // ================================================================
            // Move 37 R3 Cross-Layer Double-Buffered Prefill (99.65% RDMA Hidden!)
            // Splits B into B0 + B1 (each >= 1024): GPU computes Half (1-h) while
            // CPU+TB5 RDMA executes AllReduce on Half h across all 140 sub-steps!
            // ================================================================
            const uint32_t B0 = (B / 2u) & ~63u;
            const uint32_t B1 = B - B0;
            const uint32_t half_b[2]   = {B0, B1};
            const uint32_t half_off[2] = {0u, B0};
            const float attn_scale = 1.0f / std::sqrt((float)MimoConfig::HEAD_DIM);
            int df_cap_db = 0;

            auto encode_half_step = [&](int s, int h) {
                const int l = s >> 1;
                const auto& L = weights_.layers[l];
                const uint32_t hb = half_b[h];
                const uint32_t ro = half_off[h];
                const uint32_t h_start = start_pos + ro;
                const uint64_t tok_gpu  = s_tok_ids_.gpu_addr  + (uint64_t)ro * sizeof(int32_t);
                const uint64_t slot_gpu = s_slot_ids_.gpu_addr + (uint64_t)ro * sizeof(int32_t);
                const uint64_t pos_gpu  = s_pos_ids_.gpu_addr  + (uint64_t)ro * sizeof(uint32_t);
                const uint64_t hid_gpu  = s_hidden_.gpu_addr   + (uint64_t)ro * H * 2;
                const size_t   hid_boff = s_hidden_.offset     + (size_t)ro * H * 2;
                const uint64_t part_gpu = s_partial_.gpu_addr  + (uint64_t)ro * H * 2;

                mm_cmd_set_bank(ctx_, MimoConfig::layer_bank(l));
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if ((s & 1) == 0) {
                    if (l == 0) {
                        if (!precomputed_hidden) {
                            EmbedParams ep{hb, H};
                            mm_enc_set_pipeline(ctx_, p_embed_);
                            mm_argtable_set_addr(at_, 0, tok_gpu);
                            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
                            mm_argtable_set_addr(at_, 2, hid_gpu);
                            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
                            mm_enc_set_argtable(ctx_, at_);
                            mm_enc_dispatch_tg(ctx_, hb, 1, 1, 256, 1, 1);
                            mm_enc_barrier(ctx_);
                        }
                        enc_rms_norm(hid_gpu, L.attn_norm.gpu_addr, s_norm_.gpu_addr, hb, H);
                        mm_enc_barrier(ctx_);
                    } else {
                        enc_vec_add_rms_norm(hid_gpu, part_gpu, L.attn_norm.gpu_addr, s_norm_.gpu_addr, hb, H);
                        if (capture_dflash_h && h == 1 && df_cap_db < 4 && (l - 1) == MimoConfig::DFLASH_TARGET_IDS[df_cap_db]) {
                            mm_enc_barrier(ctx_);
                            const size_t c_off = hid_boff + (size_t)(hb - DFLASH_RING) * H * 2;
                            mm_enc_copy_buf(ctx_, s_hidden_.buf, c_off,
                                            s_df_cap_h_[df_cap_db].buf, s_df_cap_h_[df_cap_db].offset,
                                            (size_t)DFLASH_RING * H * 2);
                            ++df_cap_db;
                        }
                        mm_enc_barrier(ctx_);
                    }
                    enc_fp8_linear(s_norm_.gpu_addr, L.qkv_proj, 0, s_qkv_.gpu_addr, hb, 0);
                    mm_enc_barrier(ctx_);

                    const Slice& kc = L.is_swa ? kv_swa_k_[swa_idx_[l]] : kv_full_k_[full_idx_[l]];
                    const Slice& vc = L.is_swa ? kv_swa_v_[swa_idx_[l]] : kv_full_v_[full_idx_[l]];
                    uint32_t cap = L.is_swa ? SWA_RING : max_ctx_;
                    uint32_t sk  = L.is_swa ? swa_k_stride_ : full_k_stride_;
                    uint32_t sv  = L.is_swa ? swa_v_stride_ : full_v_stride_;
                    {
                        QkvPrepParams qp{
                            hb, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM,
                            L.qkv_proj.N, cap, L.is_swa ? 1u : 0u, 1u, sk, sv, 0xFFFFFFFFu, 0u, max_pages_per_slot_,
                            L.is_swa ? MimoConfig::SWA_ROPE_THETA : MimoConfig::FULL_ROPE_THETA,
                            MimoConfig::V_SCALE
                        };
                        mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                        mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, slot_gpu);
                        mm_argtable_set_addr(at_, 2, pos_gpu);
                        mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, kc.gpu_addr);
                        mm_argtable_set_addr(at_, 5, vc.gpu_addr);
                        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                        mm_argtable_set_addr(at_, 7, s_page_table_.gpu_addr);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS + MimoConfig::KV_HEADS, hb, 1, 192, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    if (!L.is_swa) {
                        GqaPrefillParams gp{hb, h_start, (uint32_t)slot, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, cap, 0u, MimoConfig::SWA_WINDOW, 0u, sk, sv, max_pages_per_slot_, attn_scale};
                        mm_enc_set_pipeline(ctx_, p_gqa_full_bk128_r5_);
                        mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                        mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                        mm_argtable_set_addr(at_, 5, s_page_table_.gpu_addr);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (hb + 31u) >> 5, 1, 128, 1, 1);
                    } else {
                        GqaPrefillParams gp{hb, h_start, (uint32_t)slot, MimoConfig::Q_HEADS, MimoConfig::KV_HEADS, cap, 1u, MimoConfig::SWA_WINDOW, 1u, sk, sv, max_pages_per_slot_, attn_scale};
                        mm_enc_set_pipeline(ctx_, p_gqa_swa_direct_r5_);
                        mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                        mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                        mm_argtable_set_addr(at_, 3, L.attn_sink.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (hb + 31u) >> 5, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(s_attn_out_.gpu_addr, L.o_proj.gpu_addr, 0, part_gpu, hb, H, MimoConfig::O_IN_DIM, 1u);
                } else {
                    enc_vec_add_rms_norm(hid_gpu, part_gpu, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, hb, H);
                    mm_enc_barrier(ctx_);
                    if (!L.is_moe) {
                        enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.gate, 0, s_dense_g_.gpu_addr, hb, 0);
                        enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.up,   0, s_dense_u_.gpu_addr, hb, 0);
                        mm_enc_barrier(ctx_);
                        PairElemParams pp{hb * MimoConfig::DENSE_I};
                        mm_enc_set_pipeline(ctx_, p_silu_pair_);
                        mm_argtable_set_addr(at_, 0, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_dense_u_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_dense_g_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                        enc_fp8_linear(s_dense_g_.gpu_addr, L.dense_mlp.down, 0, part_gpu, hb, 0u);
                    } else {
                        enc_bf16_linear(s_norm_.gpu_addr, L.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, hb, MimoConfig::NUM_EXPERTS, H, 0u);
                        mm_enc_barrier(ctx_);
                        RouterParams rp{hb, MimoConfig::NUM_EXPERTS, H, MimoConfig::TOP_K};
                        mm_enc_set_pipeline(ctx_, p_router_topk_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, hb, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeBkt128R4Params bp{hb * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, 128u, MimoConfig::MOE_INTER >> 5, H >> 6};
                        mm_enc_set_pipeline(ctx_, p_moe_bkt128_r4_);
                        mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeSegR4Params gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H};
                        mm_enc_set_pipeline(ctx_, p_moe_up_seg128_r4_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeSegR4Params dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER};
                        mm_enc_set_pipeline(ctx_, p_moe_dn_seg128_r4_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 256, 1, 1);
                        mm_enc_barrier(ctx_);

                        MoeCombineAddParams cp{hb, H, MimoConfig::TOP_K};
                        mm_enc_set_pipeline(ctx_, p_moe_combine_partial_);
                        mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, part_gpu);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 8u, hb, 1, 256, 1, 1);
                    }
                }
                mm_enc_end(ctx_);
            };

            auto encode_lmh_half1 = [&]() {
                mm_cmd_set_bank(ctx_, 1);
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (capture_dflash_h) {
                    const uint64_t hid1 = s_hidden_.gpu_addr  + (uint64_t)B0 * H * 2;
                    const uint64_t prt1 = s_partial_.gpu_addr + (uint64_t)B0 * H * 2;
                    enc_vec_add_rms_norm(hid1, prt1, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, B1, H);
                    mm_enc_barrier(ctx_);
                    const size_t c_off = s_hidden_.offset + (size_t)(B - DFLASH_RING) * H * 2;
                    mm_enc_copy_buf(ctx_, s_hidden_.buf, c_off, s_df_cap_h_[4].buf, s_df_cap_h_[4].offset, (size_t)DFLASH_RING * H * 2);
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(s_norm_.gpu_addr + (uint64_t)(B1 - 1u) * H * 2, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, 1u, MimoConfig::VOCAB_LOCAL, H, 0u);
                } else {
                    const uint64_t h_last = s_hidden_.gpu_addr  + (uint64_t)(B - 1u) * H * 2;
                    const uint64_t d_last = s_partial_.gpu_addr + (uint64_t)(B - 1u) * H * 2;
                    enc_vec_add_rms_norm(h_last, d_last, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, 1u, H);
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, 1u, MimoConfig::VOCAB_LOCAL, H, 0u);
                }
                mm_enc_barrier(ctx_);
                enc_argmax_local(s_logits_.gpu_addr, 1u, MimoConfig::VOCAB_LOCAL);
                mm_enc_end(ctx_);
            };

            uint64_t gpu_t[281];
            uint64_t cpu_t[280];
            for (int k = 0; k < 281; ++k) gpu_t[k] = mm_alloc_gpu_ticket(ctx_);
            for (int k = 0; k < 280; ++k) cpu_t[k] = mm_alloc_cpu_ticket(ctx_);

            auto t_cur = std::chrono::steady_clock::now();
            // Strictly serialize consecutive GPU halves via wait_gpu = gpu_t[k-1] (Metal 4 queues execute CBs concurrently unless event-ordered!)
            // while overlapping CPU+TB5 RDMA(k) 100% concurrently behind GPU(k+1)!
            at_ = at_ring_[0]; encode_half_step(0, 0); mm_cmd_submit_pipelined_ex(ctx_, 0,        0, gpu_t[0]);
            at_ = at_ring_[1]; encode_half_step(0, 1); mm_cmd_submit_pipelined_ex(ctx_, gpu_t[0], 0, gpu_t[1]);

            for (int k = 0; k < 280; ++k) {
                const int s = k >> 1;
                const int h = k & 1;
                if (k + 2 < 280) {
                    at_ = at_ring_[(k + 2) % 3];
                    encode_half_step((k + 2) >> 1, (k + 2) & 1);
                    mm_cmd_submit_pipelined_ex(ctx_, gpu_t[k + 1], cpu_t[k], gpu_t[k + 2]);
                }
                mm_wait_gpu_event(ctx_, gpu_t[k]);
                auto t_g = std::chrono::steady_clock::now();
                uint16_t* pc = static_cast<uint16_t*>(s_partial_.cpu_ptr) + (size_t)half_off[h] * H;
                rdma_allreduce_sum_bf16(rdma_, pc, pc, (size_t)half_b[h] * H);
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                auto t_r = std::chrono::steady_clock::now();
                mm_signal_cpu_event(ctx_, cpu_t[k]);
                double dg = std::chrono::duration<double, std::milli>(t_g - t_cur).count();
                double dr = std::chrono::duration<double, std::milli>(t_r - t_g).count();
                if ((s & 1) == 0) { prof_attn_gpu_ += dg; prof_attn_rdma_ += dr; }
                else              { prof_moe_gpu_  += dg; prof_moe_rdma_  += dr; }
                t_cur = t_r;
            }
            at_ = at_ring_[0];
            encode_lmh_half1();
            mm_cmd_submit_pipelined_ex(ctx_, gpu_t[279], cpu_t[279], gpu_t[280]);
            mm_wait_gpu_event(ctx_, gpu_t[280]);
            prof_lmh_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cur).count();
        } else if (use_pipe_cb_) {
            // 1-Ahead GPU-Side MTLSharedEvent Pre-Submission + Zero-Barrier Ping-Pong RDMA!
            uint64_t gpu_t[141];
            uint64_t cpu_t[140];
            for (int s = 0; s < 141; ++s) gpu_t[s] = mm_alloc_gpu_ticket(ctx_);
            for (int s = 0; s < 140; ++s) cpu_t[s] = mm_alloc_cpu_ticket(ctx_);

            auto t_cur = std::chrono::steady_clock::now();
            at_ = at_ring_[0];
            encode_step(0);
            mm_cmd_submit_pipelined(ctx_, 0, gpu_t[0]);
            // Hide the SINGLE initial rdma_stream_begin barrier behind Layer 0 Attention GPU compute!
            if (use_stream_rdma) rdma_stream_begin(rdma_, act_bytes);

            for (int s = 0; s < 140; ++s) {
                // Pre-encode & pre-submit step s+1 behind waitForEvent(cpu_t[s]) WHILE step s executes on GPU!
                at_ = at_ring_[(s + 1) & 1];
                encode_step(s + 1);
                mm_cmd_submit_pipelined(ctx_, cpu_t[s], gpu_t[s + 1]);

                mm_wait_gpu_event(ctx_, gpu_t[s]);
                auto t_g = std::chrono::steady_clock::now();
                run_rdma_step(s);
                auto t_r = std::chrono::steady_clock::now();
                // Re-arm RECV[s & 1] BEFORE signalling step s+1 (prevents UC race on step s+2!)
                if (use_stream_rdma && s + 2 < 140) rdma_stream_repost_recv(rdma_, s & 1);
                mm_signal_cpu_event(ctx_, cpu_t[s]);

                double dg = std::chrono::duration<double, std::milli>(t_g - t_cur).count();
                double dr = std::chrono::duration<double, std::milli>(t_r - t_g).count();
                if ((s & 1) == 0) { prof_attn_gpu_ += dg; prof_attn_rdma_ += dr; }
                else              { prof_moe_gpu_  += dg; prof_moe_rdma_  += dr; }
                t_cur = t_r;
            }
            mm_wait_gpu_event(ctx_, gpu_t[140]);
            at_ = at_ring_[0];
            auto t_l0 = t_cur;
            auto t_l1 = std::chrono::steady_clock::now();
            prof_lmh_ += std::chrono::duration<double, std::milli>(t_l1 - t_l0).count();
        } else {
            // Synchronous fallback (MIMO_PIPE_CB=0)
            at_ = at_ring_[0];
            for (int s = 0; s < 140; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                encode_step(s);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                auto t1 = std::chrono::steady_clock::now();
                run_rdma_step(s);
                auto t2 = std::chrono::steady_clock::now();
                double dg = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double dr = std::chrono::duration<double, std::milli>(t2 - t1).count();
                if ((s & 1) == 0) { prof_attn_gpu_ += dg; prof_attn_rdma_ += dr; }
                else              { prof_moe_gpu_  += dg; prof_moe_rdma_  += dr; }
            }
            auto t_l0 = std::chrono::steady_clock::now();
            encode_step(140);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            auto t_l1 = std::chrono::steady_clock::now();
            prof_lmh_ += std::chrono::duration<double, std::milli>(t_l1 - t_l0).count();
        }

        // Distributed Argmax Merge across Rank 0 & Rank 1
        auto t_m0 = std::chrono::steady_clock::now();
        LocalArgmaxEntry local_e[MAX_VERIFY_B];
        LocalArgmaxEntry peer_e[MAX_VERIFY_B];
        const int32_t* ltok = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        const float*   lval = static_cast<const float*>(s_out_val_.cpu_ptr);
        const float*   lsum = static_cast<const float*>(s_out_sum_.cpu_ptr);
        for (uint32_t b = 0; b < logit_B; ++b) {
            local_e[b] = LocalArgmaxEntry{ltok[b] + rank_ * MimoConfig::VOCAB_LOCAL, lval[b], lsum[b], 0.0f};
        }
        if (rdma_) {
            rdma_exchange(rdma_, local_e, peer_e, logit_B * sizeof(LocalArgmaxEntry));
            float global_max[MAX_VERIFY_B];
            for (uint32_t b = 0; b < logit_B; ++b) {
                const auto& a = (rank_ == 0) ? local_e[b] : peer_e[b];
                const auto& c = (rank_ == 0) ? peer_e[b]  : local_e[b];
                if (c.val > a.val || (c.val == a.val && c.tok < a.tok)) {
                    merged_tok_[b] = c.tok;
                    global_max[b] = c.val;
                } else {
                    merged_tok_[b] = a.tok;
                    global_max[b] = a.val;
                }
            }
            target_cand_valid_.assign(logit_B, false);
            if (gather_full_logits && cand_temp > 0.0f) {
                // Distributed TP=2 GPU Batched Candidate Extractor (oMLX PR #6203 inspired):
                // Both ranks filter their 76,288-token shard on GPU using exact global_max[b],
                // exchanging <=256 pairs/row (~2 KB/row vs 305 KB/row = 150x less RDMA!).
                float* cmax = static_cast<float*>(s_cand_max_.cpu_ptr);
                uint32_t* ccnt = static_cast<uint32_t*>(s_cand_cnt_.cpu_ptr);
                for (uint32_t b = 0; b < logit_B; ++b) { cmax[b] = global_max[b]; ccnt[b] = 0u; }
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                const uint32_t VL = MimoConfig::VOCAB_LOCAL;
                const uint32_t chunks = (VL + 1023u) / 1024u;
                CandExtractParams cp{logit_B, VL, chunks, CAND_MAX, (uint32_t)(rank_ * (int)VL), 18.0f * std::max(cand_temp, 1e-5f)};
                mm_cmd_set_bank(ctx_, 1);
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_set_pipeline(ctx_, p_cand_filter_r4_);
                mm_argtable_set_addr(at_, 0, s_logits_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_cand_max_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_cand_cnt_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_cand_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_cand_vals_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, chunks, logit_B, 1, 256, 1, 1);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                struct CandRowWire {
                    uint32_t cnt;
                    int32_t ids[CAND_MAX];
                    float vals[CAND_MAX];
                };
                std::vector<CandRowWire> my_w(logit_B), peer_w(logit_B);
                const int32_t* my_ids = static_cast<const int32_t*>(s_cand_ids_.cpu_ptr);
                const float* my_vals  = static_cast<const float*>(s_cand_vals_.cpu_ptr);
                for (uint32_t b = 0; b < logit_B; ++b) {
                    uint32_t c = ccnt[b];
                    my_w[b].cnt = c;
                    uint32_t ncp = std::min(c, CAND_MAX);
                    if (ncp > 0u) {
                        std::memcpy(my_w[b].ids,  my_ids  + (size_t)b * CAND_MAX, ncp * sizeof(int32_t));
                        std::memcpy(my_w[b].vals, my_vals + (size_t)b * CAND_MAX, ncp * sizeof(float));
                    }
                }
                rdma_exchange(rdma_, my_w.data(), peer_w.data(), (size_t)logit_B * sizeof(CandRowWire));
                bool need_fallback = false;
                for (uint32_t b = 0; b < logit_B; ++b) {
                    if (my_w[b].cnt > CAND_MAX || peer_w[b].cnt > CAND_MAX) need_fallback = true;
                }
                if (!need_fallback) {
                    if (rank_ == 0) {
                        target_cand_ids_.resize(logit_B);
                        target_cand_vals_.resize(logit_B);
                        target_cand_max_.resize(logit_B);
                        for (uint32_t b = 0; b < logit_B; ++b) {
                            uint32_t c0 = my_w[b].cnt, c1 = peer_w[b].cnt;
                            target_cand_ids_[b].resize(c0 + c1);
                            target_cand_vals_[b].resize(c0 + c1);
                            if (c0 > 0u) {
                                std::memcpy(target_cand_ids_[b].data(), my_w[b].ids, c0 * sizeof(int32_t));
                                std::memcpy(target_cand_vals_[b].data(), my_w[b].vals, c0 * sizeof(float));
                            }
                            if (c1 > 0u) {
                                std::memcpy(target_cand_ids_[b].data() + c0, peer_w[b].ids, c1 * sizeof(int32_t));
                                std::memcpy(target_cand_vals_[b].data() + c0, peer_w[b].vals, c1 * sizeof(float));
                            }
                            target_cand_max_[b] = global_max[b];
                            target_cand_valid_[b] = true;
                        }
                    }
                } else {
                    // Exact lossless fallback if >256 candidates survived on either shard
                    size_t row_bytes = (size_t)MimoConfig::VOCAB_LOCAL * sizeof(float);
                    std::vector<float> peer_logits((size_t)logit_B * MimoConfig::VOCAB_LOCAL);
                    rdma_exchange(rdma_, s_logits_.cpu_ptr, peer_logits.data(), (size_t)logit_B * row_bytes);
                    if (rank_ == 0) {
                        const float* my_l = static_cast<const float*>(s_logits_.cpu_ptr);
                        for (uint32_t b = 0; b < logit_B; ++b) {
                            std::memcpy(full_logits_.data() + (size_t)b * MimoConfig::VOCAB_SIZE,
                                        my_l + (size_t)b * MimoConfig::VOCAB_LOCAL, row_bytes);
                            std::memcpy(full_logits_.data() + (size_t)b * MimoConfig::VOCAB_SIZE + MimoConfig::VOCAB_LOCAL,
                                        peer_logits.data() + (size_t)b * MimoConfig::VOCAB_LOCAL, row_bytes);
                        }
                    }
                }
            } else if (gather_full_logits) {
                size_t row_bytes = (size_t)MimoConfig::VOCAB_LOCAL * sizeof(float);
                std::vector<float> peer_logits((size_t)logit_B * MimoConfig::VOCAB_LOCAL);
                rdma_exchange(rdma_, s_logits_.cpu_ptr, peer_logits.data(), (size_t)logit_B * row_bytes);
                if (rank_ == 0) {
                    const float* my_l = static_cast<const float*>(s_logits_.cpu_ptr);
                    for (uint32_t b = 0; b < logit_B; ++b) {
                        std::memcpy(full_logits_.data() + (size_t)b * MimoConfig::VOCAB_SIZE,
                                    my_l + (size_t)b * MimoConfig::VOCAB_LOCAL, row_bytes);
                        std::memcpy(full_logits_.data() + (size_t)b * MimoConfig::VOCAB_SIZE + MimoConfig::VOCAB_LOCAL,
                                    peer_logits.data() + (size_t)b * MimoConfig::VOCAB_LOCAL, row_bytes);
                    }
                }
            }
        } else {
            for (uint32_t b = 0; b < logit_B; ++b) merged_tok_[b] = local_e[b].tok;
        }
        prof_lmh_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_m0).count();
    }

    // ========================================================================
    // Rank-0 Local DFlash Context Ingestion + Parallel Block-8 Drafting (Bank 1!)
    // ========================================================================
    void encode_dflash_ingest(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;
        {
            DFlashConcatParams cp{count, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr + (uint64_t)row_off * H * 2);
            mm_argtable_set_addr(at_, 5, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        if (count <= 8u) enc_q8_linear(s_df_concat_.gpu_addr, DF.fc_q8, 0, s_df_ctx_proj_.gpu_addr, count, 1u);
        else enc_bf16_linear(s_df_concat_.gpu_addr, DF.fc.gpu_addr, 0, s_df_ctx_proj_.gpu_addr, count, H, 5u * H, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, count, H);
        mm_enc_barrier(ctx_);

        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            uint64_t k_ring_slot = df_k_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring_slot = df_v_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashHeadPrepParams kp{count, MimoConfig::DFLASH_KV_HEADS, start_pos, 1u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_ring_slot);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashHeadPrepParams vp{count, MimoConfig::DFLASH_KV_HEADS, start_pos, 1u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, v_ring_slot);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void encode_dflash_ingest_batch_r6(const int32_t* slot_ids, uint32_t B_streams) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;
        uint32_t* src_rows  = static_cast<uint32_t*>(s_df_ing_src_.cpu_ptr);
        uint32_t* dst_slots = static_cast<uint32_t*>(s_df_ing_slot_.cpu_ptr);
        uint32_t* dst_pos   = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        uint32_t B_tot = 0u;
        uint32_t n_active_slots = 0u;
        int sole_slot = -1;
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t cnt = pending_df_cnt_[s];
            if (cnt == 0u) continue;
            if (B_tot + cnt > DFLASH_RING) {
                encode_dflash_ingest(s, pending_df_row_off_[s], cnt, pending_df_pos_[s]);
                pending_df_cnt_[s] = 0u;
                continue;
            }
            ++n_active_slots;
            sole_slot = s;
            uint32_t ro = pending_df_row_off_[s];
            uint32_t p0 = pending_df_pos_[s];
            for (uint32_t j = 0; j < cnt; ++j) {
                src_rows[B_tot]  = ro + j;
                dst_slots[B_tot] = (uint32_t)s;
                dst_pos[B_tot]   = p0 + j;
                ++B_tot;
            }
            pending_df_cnt_[s] = 0u;
        }
        if (B_tot == 0u) return;
        if (n_active_slots == 1u && sole_slot >= 0) {
            encode_dflash_ingest(sole_slot, src_rows[0], B_tot, dst_pos[0]);
            return;
        }
        {
            DFlashConcatBatchR6Params cp{B_tot, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_batch_r6_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_ing_src_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        if (B_tot <= 32u) enc_q8_linear(s_df_concat_.gpu_addr, DF.fc_q8, 0, s_df_ctx_proj_.gpu_addr, B_tot, 1u);
        else enc_bf16_linear(s_df_concat_.gpu_addr, DF.fc.gpu_addr, 0, s_df_ctx_proj_.gpu_addr, B_tot, H, 5u * H, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, B_tot, H);
        mm_enc_barrier(ctx_);

        DFlashIngestBatchR6Params ip{
            B_tot, MimoConfig::DFLASH_KV_HEADS, DFLASH_RING, df_kv_stride_,
            MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE
        };
        uint64_t ip_addr = mm_push_constants(ctx_, &ip, sizeof(ip));
        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                mm_enc_set_pipeline(ctx_, p_df_qk_ingest_batch_r6_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_slot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 4, df_k_ring_[i].gpu_addr);
                mm_argtable_set_addr(at_, 5, ip_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                mm_enc_set_pipeline(ctx_, p_df_v_ingest_batch_r6_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_ing_slot_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, df_v_ring_[i].gpu_addr);
                mm_argtable_set_addr(at_, 4, ip_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void flush_all_pending_dflash_ingests() {
        if (!weights_.dflash.loaded || rank_ != 0) return;
        int32_t pending_slots[MAX_SLOTS];
        uint32_t np = 0u;
        for (uint32_t s = 0; s < num_slots_; ++s) if (pending_df_cnt_[s] > 0) pending_slots[np++] = (int32_t)s;
        if (np == 0u) return;
        mm_cmd_set_bank(ctx_, 1);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (use_batch_df_ingest_r6_ && np >= 2u) {
            encode_dflash_ingest_batch_r6(pending_slots, np);
        } else {
            for (uint32_t i = 0; i < np; ++i) {
                int s = pending_slots[i];
                encode_dflash_ingest(s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                pending_df_cnt_[s] = 0;
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash_ingest_captured(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (!weights_.dflash.loaded || rank_ != 0 || count == 0) return;
        mm_cmd_set_bank(ctx_, 1);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, row_off, count, start_pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos, float cand_temp = 0.0f) {
        constexpr uint32_t BS = MimoConfig::DFLASH_BLOCK; // 8
        constexpr uint32_t K = BS - 1u;                   // 7
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;

        uint8_t* dst = static_cast<uint8_t*>(s_df_h_.cpu_ptr);
        const uint8_t* emb = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_tok * H * 2;
        const uint8_t* msk = static_cast<const uint8_t*>(DF.mask_embedding.cpu_ptr);
        std::memcpy(dst, emb, H * 2);
        for (uint32_t i = 1; i < BS; ++i) std::memcpy(dst + (size_t)i * H * 2, msk, H * 2);

        mm_cmd_set_bank(ctx_, 1);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (pending_df_cnt_[slot] > 0) {
            encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]);
            pending_df_cnt_[slot] = 0;
        }
        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            uint64_t k_ring_slot = df_k_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring_slot = df_v_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            enc_rms_norm(s_df_h_.gpu_addr, DL.attn_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
            mm_enc_barrier(ctx_);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, BS, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, BS, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashHeadPrepParams qp{BS, MimoConfig::DFLASH_Q_HEADS, start_pos, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_Q_HEADS, BS, 1, 128, 1, 1);

                DFlashHeadPrepParams kp{BS, MimoConfig::DFLASH_KV_HEADS, start_pos, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, BS, 1, 128, 1, 1);

                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlashAttnParams ap{BS, start_pos, MimoConfig::DFLASH_WINDOW, DFLASH_RING, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, k_ring_slot);
                mm_argtable_set_addr(at_, 2, v_ring_slot);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 5, DL.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_Q_HEADS, BS, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_aout_.gpu_addr, DL.o_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, BS, 3u);
            mm_enc_barrier(ctx_);
            enc_rms_norm(s_df_h_.gpu_addr, DL.ffn_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
            mm_enc_barrier(ctx_);
            enc_q8_gu_silu(s_df_norm_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, BS);
            mm_enc_barrier(ctx_);
            enc_q8_linear(s_df_mlp_.gpu_addr, DL.down_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, BS, 3u);
            mm_enc_barrier(ctx_);
        }
        enc_rms_norm(s_df_h_.gpu_addr + (uint64_t)H * 2, DF.norm.gpu_addr, s_df_norm_.gpu_addr, K, H);
        mm_enc_barrier(ctx_);
        enc_q8_linear(s_df_norm_.gpu_addr, DF.lm_head_q8, 0, s_df_logits_.gpu_addr, K, 0u);
        mm_enc_barrier(ctx_);
        enc_argmax_top2(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr,
                        s_df_out_tok2_.gpu_addr, s_df_prob2_.gpu_addr, K, MimoConfig::VOCAB_SIZE);
        df_cand_ready_ = false;
        if (cand_temp > 0.0f) {
            mm_enc_barrier(ctx_);
            enc_cand_extract_full(s_df_logits_.gpu_addr, K, cand_temp);
            df_cand_ready_ = true;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ========================================================================
    // Prefix Cache Save / Restore (Parallel Local per Rank, 0 RDMA KV Traffic!)
    // Capped at <= MAX_PREFIX_SNAP_TOKENS (64K) per entry and <= 128K total
    // tokens across all entries (<= 3.125 GiB host RAM per Mac even at 1M ctx!).
    // ========================================================================
    uint32_t prefix_cache_total_tokens() const {
        uint32_t tot = 0;
        for (const auto& s : prefix_cache_) tot += s.len;
        return tot;
    }

    void save_prefix_snapshot_local(int slot) {
        uint32_t len = slot_seq_len_[slot];
        if (len < 256u || len > MAX_PREFIX_SNAP_TOKENS || len > max_ctx_) return;
        uint32_t n_pages = pages_for_tokens(len);
        if (slot_pages_[slot].size() < n_pages) return;
        while (!prefix_cache_.empty() &&
               (prefix_cache_.size() >= 4 || prefix_cache_total_tokens() + len > MAX_PREFIX_CACHE_TOTAL_TOKENS)) {
            prefix_cache_.erase(prefix_cache_.begin());
        }

        PrefixSnapshot snap;
        if (rank_ == 0) snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.full_k.resize(MimoConfig::NUM_FULL_LAYERS);
        snap.full_v.resize(MimoConfig::NUM_FULL_LAYERS);
        size_t fk_head = (size_t)len * MimoConfig::HEAD_DIM;
        size_t fv_head = (size_t)len * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < MimoConfig::NUM_FULL_LAYERS; ++i) {
            snap.full_k[i].resize(fk_head * MimoConfig::KV_HEADS);
            snap.full_v[i].resize(fv_head * MimoConfig::KV_HEADS);
            const uint16_t* kpool = static_cast<const uint16_t*>(kv_full_k_[i].cpu_ptr);
            const uint16_t* vpool = static_cast<const uint16_t*>(kv_full_v_[i].cpu_ptr);
            for (uint32_t pg = 0; pg < n_pages; ++pg) {
                uint32_t phys_pg = slot_pages_[slot][pg];
                uint32_t pg_toks = std::min<uint32_t>(KV_PAGE_SIZE, len - pg * KV_PAGE_SIZE);
                for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                    size_t pool_el = ((size_t)phys_pg * MimoConfig::KV_HEADS + h) * KV_PAGE_SIZE;
                    std::memcpy(
                        snap.full_k[i].data() + (size_t)h * fk_head + (size_t)pg * KV_PAGE_SIZE * MimoConfig::HEAD_DIM,
                        kpool + pool_el * MimoConfig::HEAD_DIM,
                        (size_t)pg_toks * MimoConfig::HEAD_DIM * 2ull
                    );
                    std::memcpy(
                        snap.full_v[i].data() + (size_t)h * fv_head + (size_t)pg * KV_PAGE_SIZE * MimoConfig::V_HEAD_DIM,
                        vpool + pool_el * MimoConfig::V_HEAD_DIM,
                        (size_t)pg_toks * MimoConfig::V_HEAD_DIM * 2ull
                    );
                }
            }
        }
        snap.swa_len = std::min(len, 256u);
        snap.swa_k.resize(MimoConfig::NUM_SWA_LAYERS);
        snap.swa_v.resize(MimoConfig::NUM_SWA_LAYERS);
        // Head-major SWA KV layout: [slot, kv_heads, SWA_RING, dim]
        for (int i = 0; i < MimoConfig::NUM_SWA_LAYERS; ++i) {
            snap.swa_k[i].resize((size_t)MimoConfig::KV_HEADS * snap.swa_len * MimoConfig::HEAD_DIM);
            snap.swa_v[i].resize((size_t)MimoConfig::KV_HEADS * snap.swa_len * MimoConfig::V_HEAD_DIM);
            const uint16_t* ks = static_cast<const uint16_t*>(kv_swa_k_[i].cpu_ptr) + (size_t)slot * swa_k_stride_;
            const uint16_t* vs = static_cast<const uint16_t*>(kv_swa_v_[i].cpu_ptr) + (size_t)slot * swa_v_stride_;
            for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                const uint16_t* kh = ks + (size_t)h * SWA_RING * MimoConfig::HEAD_DIM;
                const uint16_t* vh = vs + (size_t)h * SWA_RING * MimoConfig::V_HEAD_DIM;
                uint16_t* dkh = snap.swa_k[i].data() + (size_t)h * snap.swa_len * MimoConfig::HEAD_DIM;
                uint16_t* dvh = snap.swa_v[i].data() + (size_t)h * snap.swa_len * MimoConfig::V_HEAD_DIM;
                for (uint32_t j = 0; j < snap.swa_len; ++j) {
                    uint32_t pos = len - snap.swa_len + j;
                    uint32_t rp = pos & (SWA_RING - 1u);
                    std::memcpy(dkh + (size_t)j * MimoConfig::HEAD_DIM,   kh + (size_t)rp * MimoConfig::HEAD_DIM,   MimoConfig::HEAD_DIM * 2);
                    std::memcpy(dvh + (size_t)j * MimoConfig::V_HEAD_DIM, vh + (size_t)rp * MimoConfig::V_HEAD_DIM, MimoConfig::V_HEAD_DIM * 2);
                }
            }
        }
        if (weights_.dflash.loaded && rank_ == 0 && slot_df_len_[slot] == len) {
            snap.df_len = std::min(len, DFLASH_RING);
            snap.df_k.resize(MimoConfig::DFLASH_LAYERS);
            snap.df_v.resize(MimoConfig::DFLASH_LAYERS);
            size_t dr = MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                snap.df_k[i].resize((size_t)snap.df_len * dr);
                snap.df_v[i].resize((size_t)snap.df_len * dr);
                const uint16_t* ks = static_cast<const uint16_t*>(df_k_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                const uint16_t* vs = static_cast<const uint16_t*>(df_v_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                for (uint32_t j = 0; j < snap.df_len; ++j) {
                    uint32_t pos = len - snap.df_len + j;
                    uint32_t rp = pos & (DFLASH_RING - 1u);
                    std::memcpy(snap.df_k[i].data() + (size_t)j * dr, ks + (size_t)rp * dr, dr * 2);
                    std::memcpy(snap.df_v[i].data() + (size_t)j * dr, vs + (size_t)rp * dr, dr * 2);
                }
            }
        }
        prefix_cache_.push_back(std::move(snap));
    }

    void restore_prefix_snapshot_local(int slot, const PrefixSnapshot& snap, uint32_t restore_len) {
        uint32_t n_pages = pages_for_tokens(restore_len);
        if (slot_pages_[slot].size() < n_pages) return;
        size_t fk_src_h = (size_t)snap.len * MimoConfig::HEAD_DIM;
        size_t fv_src_h = (size_t)snap.len * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < MimoConfig::NUM_FULL_LAYERS; ++i) {
            uint16_t* kpool = static_cast<uint16_t*>(kv_full_k_[i].cpu_ptr);
            uint16_t* vpool = static_cast<uint16_t*>(kv_full_v_[i].cpu_ptr);
            for (uint32_t pg = 0; pg < n_pages; ++pg) {
                uint32_t phys_pg = slot_pages_[slot][pg];
                uint32_t pg_toks = std::min<uint32_t>(KV_PAGE_SIZE, restore_len - pg * KV_PAGE_SIZE);
                for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                    size_t pool_el = ((size_t)phys_pg * MimoConfig::KV_HEADS + h) * KV_PAGE_SIZE;
                    std::memcpy(
                        kpool + pool_el * MimoConfig::HEAD_DIM,
                        snap.full_k[i].data() + (size_t)h * fk_src_h + (size_t)pg * KV_PAGE_SIZE * MimoConfig::HEAD_DIM,
                        (size_t)pg_toks * MimoConfig::HEAD_DIM * 2ull
                    );
                    std::memcpy(
                        vpool + pool_el * MimoConfig::V_HEAD_DIM,
                        snap.full_v[i].data() + (size_t)h * fv_src_h + (size_t)pg * KV_PAGE_SIZE * MimoConfig::V_HEAD_DIM,
                        (size_t)pg_toks * MimoConfig::V_HEAD_DIM * 2ull
                    );
                }
            }
        }
        uint32_t swa_base = snap.len - snap.swa_len;
        for (int i = 0; i < MimoConfig::NUM_SWA_LAYERS; ++i) {
            uint16_t* kd = static_cast<uint16_t*>(kv_swa_k_[i].cpu_ptr) + (size_t)slot * swa_k_stride_;
            uint16_t* vd = static_cast<uint16_t*>(kv_swa_v_[i].cpu_ptr) + (size_t)slot * swa_v_stride_;
            for (uint32_t h = 0; h < MimoConfig::KV_HEADS; ++h) {
                uint16_t* kh = kd + (size_t)h * SWA_RING * MimoConfig::HEAD_DIM;
                uint16_t* vh = vd + (size_t)h * SWA_RING * MimoConfig::V_HEAD_DIM;
                const uint16_t* skh = snap.swa_k[i].data() + (size_t)h * snap.swa_len * MimoConfig::HEAD_DIM;
                const uint16_t* svh = snap.swa_v[i].data() + (size_t)h * snap.swa_len * MimoConfig::V_HEAD_DIM;
                for (uint32_t j = 0; j < snap.swa_len; ++j) {
                    uint32_t pos = swa_base + j;
                    if (pos >= restore_len) break;
                    uint32_t rp = pos & (SWA_RING - 1u);
                    std::memcpy(kh + (size_t)rp * MimoConfig::HEAD_DIM,   skh + (size_t)j * MimoConfig::HEAD_DIM,   MimoConfig::HEAD_DIM * 2);
                    std::memcpy(vh + (size_t)rp * MimoConfig::V_HEAD_DIM, svh + (size_t)j * MimoConfig::V_HEAD_DIM, MimoConfig::V_HEAD_DIM * 2);
                }
            }
        }
        if (weights_.dflash.loaded && rank_ == 0 && snap.df_len > 0) {
            size_t dr = MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            uint32_t df_base = snap.len - snap.df_len;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                uint16_t* kd = static_cast<uint16_t*>(df_k_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                uint16_t* vd = static_cast<uint16_t*>(df_v_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                for (uint32_t j = 0; j < snap.df_len; ++j) {
                    uint32_t pos = df_base + j;
                    if (pos >= restore_len) break;
                    uint32_t rp = pos & (DFLASH_RING - 1u);
                    std::memcpy(kd + (size_t)rp * dr, snap.df_k[i].data() + (size_t)j * dr, dr * 2);
                    std::memcpy(vd + (size_t)rp * dr, snap.df_v[i].data() + (size_t)j * dr, dr * 2);
                }
            }
        }
    }

    void prof_reset() { prof_attn_gpu_ = prof_attn_rdma_ = prof_moe_gpu_ = prof_moe_rdma_ = prof_lmh_ = 0.0; }

    void init_pruner_state() {
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 7; ++i) { cal_num_[m][i] = 3.6f; cal_den_[m][i] = 4.0f; }
            cal_tree_num_[m] = 3.2f; cal_tree_den_[m] = 4.0f;
        }
        ema_prop_c1_ms_ = 4.5;
        // Measured Dual-Mac TP=2 M5 Ultra verify latency curve (B=1..8): flat slope (+2.5 ms/tok)!
        const double seed_c1[9] = {0.0, 58.0, 62.0, 65.0, 68.0, 70.5, 73.0, 75.0, 77.0};
        for (int b = 0; b <= 8; ++b) ema_ver_c1_ms_[b] = seed_c1[b];
        for (int s = 0; s <= (int)MAX_SLOTS; ++s) {
            ema_prop_batch_ms_[s] = 5.5 + 0.5 * s;
            for (int m = 0; m <= (int)MAX_VERIFY_B; ++m) {
                // Count-Split nax16_db lowers the slope at M>=16 from ~4.4 ms/tok to ~2.8 ms/tok
                ema_ver_batch_ms_[s][m] = (m < 16) ? (55.0 + 4.0 * m) : (85.0 + 2.6 * m);
            }
        }
    }

    void update_ver_c1_ema(uint32_t B, double ms) {
        if (B < 1u || B > 8u) return;
        ms = std::clamp(ms, 20.0, 250.0);
        double old = ema_ver_c1_ms_[B];
        // Clamp single-cycle outlier impact (+-12 ms) and propagate common shift across 1..8 so transient jitter
        // can NEVER create a fake cliff that collapses eff_K to 0!
        double clamped = std::clamp(ms, old - 12.0, old + 12.0);
        double nw = 0.85 * old + 0.15 * clamped;
        double delta = nw - old;
        ema_ver_c1_ms_[B] = nw;
        for (uint32_t b = 1u; b <= 8u; ++b) {
            if (b != B) ema_ver_c1_ms_[b] = std::clamp(ema_ver_c1_ms_[b] + 0.65 * delta, 20.0, 250.0);
        }
        for (uint32_t b = B + 1u; b <= 8u; ++b)
            if (ema_ver_c1_ms_[b] < ema_ver_c1_ms_[b - 1u] + 0.5) ema_ver_c1_ms_[b] = ema_ver_c1_ms_[b - 1u] + 0.5;
        for (uint32_t b = B; b > 1u; --b)
            if (ema_ver_c1_ms_[b - 1u] > ema_ver_c1_ms_[b] - 0.5) ema_ver_c1_ms_[b - 1u] = ema_ver_c1_ms_[b] - 0.5;
    }

    void update_ver_batch_ema(uint32_t B_streams, uint32_t M, double ms) {
        if (B_streams < 2u || B_streams > MAX_SLOTS || M < B_streams || M > MAX_VERIFY_B) return;
        ms = std::clamp(ms, 20.0, 350.0);
        double old = ema_ver_batch_ms_[B_streams][M];
        double clamped = std::clamp(ms, old - 18.0, old + 18.0);
        double nw  = 0.85 * old + 0.15 * clamped;
        double delta = nw - old;
        ema_ver_batch_ms_[B_streams][M] = nw;
        for (uint32_t m = B_streams; m <= MAX_VERIFY_B; ++m)
            if (m != M) ema_ver_batch_ms_[B_streams][m] = std::clamp(ema_ver_batch_ms_[B_streams][m] + 0.50 * delta, 20.0, 350.0);
        for (uint32_t m = M + 1u; m <= MAX_VERIFY_B; ++m)
            if (ema_ver_batch_ms_[B_streams][m] < ema_ver_batch_ms_[B_streams][m - 1u] + 0.5)
                ema_ver_batch_ms_[B_streams][m] = ema_ver_batch_ms_[B_streams][m - 1u] + 0.5;
        for (uint32_t m = M; m > B_streams; --m)
            if (ema_ver_batch_ms_[B_streams][m - 1u] > ema_ver_batch_ms_[B_streams][m] - 0.5)
                ema_ver_batch_ms_[B_streams][m - 1u] = ema_ver_batch_ms_[B_streams][m] - 0.5;
    }

    int rank_ = 0;
    int world_size_ = 2;
    RdmaContext* rdma_ = nullptr;
    bool owns_rdma_ = false;
    bool shutdown_sent_ = false;
    MMBuffer* rdma_send_mm_[2] = {};
    uint64_t rdma_send_gpu_[2] = {};

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MMArgTable* at_ring_[3] = {};
    bool use_pipe_cb_ = true;
    bool use_rdma_stream_ = true;
    bool cpu_norm_enabled_ = true;
    bool db_prefill_enabled_ = true;
    uint32_t r1_keepalive_ = 24u;
    uint32_t sk_min_b_ = 9u;
    bool trace_spec_ = false;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    MimoWeights weights_;

    uint32_t max_ctx_ = 1048576;
    uint32_t kv_pool_tokens_ = 1048576;
    uint32_t num_pool_pages_ = 1024;
    uint32_t max_pages_per_slot_ = 1024;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t full_k_stride_ = 0, full_v_stride_ = 0;
    uint32_t swa_k_stride_ = 0, swa_v_stride_ = 0;
    uint32_t df_kv_stride_ = 0;
    int full_idx_[MimoConfig::NUM_LAYERS] = {};
    int swa_idx_[MimoConfig::NUM_LAYERS] = {};
    std::vector<uint32_t> free_pages_;
    std::vector<uint32_t> slot_pages_[MAX_SLOTS];

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    uint32_t slot_prompt_len_[MAX_SLOTS] = {};
    uint32_t pld_cooldown_[MAX_SLOTS] = {};
    uint32_t pld_streak_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    std::vector<PrefixSnapshot> prefix_cache_;

    int32_t merged_tok_[MAX_VERIFY_B] = {};
    std::vector<float> full_logits_;
    std::vector<bool> target_cand_valid_;
    std::vector<std::vector<int32_t>> target_cand_ids_;
    std::vector<std::vector<float>> target_cand_vals_;
    std::vector<float> target_cand_max_;
    bool df_cand_ready_ = false;

    bool dflash_enabled_ = true;
    bool bayes_pruner_ = true;
    bool df_use_nax_c1_ = false;
    uint32_t tree_br_ = 2u;
    bool pld_enabled_ = true;
    float dflash_tau_ = 0.65f;
    uint32_t batch_k_ = 0u;
    uint32_t batch_max_m_ = 28u;
    bool batch_max_m_fixed_ = false;
    uint32_t moe_split_thresh_ = 1u;
    bool use_batch_df_ingest_r6_ = true;
    DFlashStats df_stats_;
    float cal_num_[2][7] = {};
    float cal_den_[2][7] = {};
    float cal_tree_num_[2] = {};
    float cal_tree_den_[2] = {};
    double ema_prop_c1_ms_ = 3.2;
    double ema_ver_c1_ms_[9] = {};
    double ema_prop_batch_ms_[MAX_SLOTS + 1] = {};
    double ema_ver_batch_ms_[MAX_SLOTS + 1][MAX_VERIFY_B + 1] = {};

    double prof_attn_gpu_ = 0, prof_attn_rdma_ = 0, prof_moe_gpu_ = 0, prof_moe_rdma_ = 0, prof_lmh_ = 0;
    bool prof_trace_ = false;

    // Pipelines
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_vec_add_ = nullptr;
    MMPipeline* p_vec_add_rms_norm_ = nullptr;
    MMPipeline* p_fp8_b1_ = nullptr;
    MMPipeline* p_fp8_gu_b1_ = nullptr;
    MMPipeline* p_fp8_mb_ = nullptr;
    MMPipeline* p_fp8_mb_hi_ = nullptr;
    MMPipeline* p_fp8_gu_mb_ = nullptr;
    MMPipeline* p_bf16_b1_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_mb_hi_ = nullptr;
    MMPipeline* p_bf16_gu_mb_ = nullptr;
    MMPipeline* p_q8_nax_ = nullptr;
    MMPipeline* p_q8_gu_nax_ = nullptr;
    MMPipeline* p_q8_nax_gemm_ = nullptr;
    MMPipeline* p_q8_gu_nax_gemm_ = nullptr;
    MMPipeline* p_q4_mb_ = nullptr;
    MMPipeline* p_q4_mb_2r_ = nullptr;
    MMPipeline* p_q4_gu_mb_ = nullptr;
    MMPipeline* p_q4_nax_gemm_ = nullptr;
    MMPipeline* p_q4_gu_nax_gemm_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_argmax2_local_ = nullptr;
    MMPipeline* p_router_topk_ = nullptr;
    MMPipeline* p_router_topk_buckets_ = nullptr;
    MMPipeline* p_moe_gu_mb_ = nullptr;
    MMPipeline* p_moe_down_mb_ = nullptr;
    MMPipeline* p_moe_combine_add_ = nullptr;
    MMPipeline* p_moe_combine_partial_ = nullptr;
    MMPipeline* p_qkv_prep_ = nullptr;
    MMPipeline* p_gqa_decode_ = nullptr;
    MMPipeline* p_fp8_nax_ = nullptr;
    MMPipeline* p_bf16_nax_ = nullptr;
    MMPipeline* p_silu_pair_ = nullptr;
    MMPipeline* p_moe_buckets_ = nullptr;
    MMPipeline* p_moe_bkt_gu_ = nullptr;
    MMPipeline* p_moe_bkt_down_ = nullptr;
    MMPipeline* p_moe_ver_gu_ = nullptr;
    MMPipeline* p_moe_ver_down_ = nullptr;
    MMPipeline* p_gqa_prefill_ = nullptr;
    MMPipeline* p_gqa_prefill_full_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_v_prep_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_gather_draft_ = nullptr;
    MMPipeline* p_moe_bkt128_r4_ = nullptr;
    MMPipeline* p_moe_up_seg128_r4_ = nullptr;
    MMPipeline* p_moe_dn_seg128_r4_ = nullptr;
    MMPipeline* p_fp8_seg128_r4_ = nullptr;
    MMPipeline* p_fp8_sk_m16_r4_ = nullptr;
    MMPipeline* p_fp8_sk_m32_r4_ = nullptr;
    MMPipeline* p_fp8_sk_m64_r4_ = nullptr;
    MMPipeline* p_bf16_sk_m16_r4_ = nullptr;
    MMPipeline* p_bf16_sk_m32_r4_ = nullptr;
    MMPipeline* p_bf16_sk_m64_r4_ = nullptr;
    MMPipeline* p_sk_reduce_r4_ = nullptr;
    MMPipeline* p_moe_ver_gu_r4_ = nullptr;
    MMPipeline* p_moe_ver_dn_r4_ = nullptr;
    MMPipeline* p_gqa_prefill_full_r4_ = nullptr;
    MMPipeline* p_cand_max_r4_ = nullptr;
    MMPipeline* p_cand_filter_r4_ = nullptr;
    MMPipeline* p_bf16_swiz_64x128_r4_ = nullptr;
    MMPipeline* p_argmax_top2_1_ = nullptr;
    MMPipeline* p_argmax_top2_2_ = nullptr;
    MMPipeline* p_gqa_full_bk128_r5_ = nullptr;
    MMPipeline* p_gqa_full_skv_bk128_r5_ = nullptr;
    MMPipeline* p_gqa_full_skv_red_r5_ = nullptr;
    MMPipeline* p_gqa_swa_direct_r5_ = nullptr;
    MMPipeline* p_gather_rows_r5_ = nullptr;
    MMPipeline* p_router_bkt_split_r6_ = nullptr;
    MMPipeline* p_moe_nax16_db_gu_r6_ = nullptr;
    MMPipeline* p_moe_nax16_db_dn_r6_ = nullptr;
    MMPipeline* p_df_concat5_batch_r6_ = nullptr;
    MMPipeline* p_df_qk_ingest_batch_r6_ = nullptr;
    MMPipeline* p_df_v_ingest_batch_r6_ = nullptr;
    MMPipeline* p_q4_nax_bm64_r6_ = nullptr;
    MMPipeline* p_q4_gu_nax_bm64_r6_ = nullptr;
    MMPipeline* p_q8_nax_bm64_r6_ = nullptr;

    // KV caches & scratch slices
    Slice kv_full_k_[MimoConfig::NUM_FULL_LAYERS], kv_full_v_[MimoConfig::NUM_FULL_LAYERS];
    Slice kv_swa_k_[MimoConfig::NUM_SWA_LAYERS], kv_swa_v_[MimoConfig::NUM_SWA_LAYERS];
    Slice df_k_ring_[MimoConfig::DFLASH_LAYERS], df_v_ring_[MimoConfig::DFLASH_LAYERS];

    Slice s_page_table_;
    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_, s_gather_idx_;
    Slice s_hidden_, s_norm_, s_partial_, s_pool_a_, s_qkv_, s_q_rot_, s_attn_out_, s_sk_partial_, s_skv_scratch_;
    Slice s_dense_g_, s_dense_u_;
    Slice s_router_logits_, s_exp_ids_, s_exp_weights_, s_moe_mid_, s_moe_out_;
    Slice s_bkt_offsets_, s_bkt_sorted_, s_bkt_tiles_, s_ind_gu_, s_ind_down_, s_ind_hi_gu_, s_ind_hi_dn_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_part_idx2_, s_part_sum_, s_out_tok_, s_out_val_, s_out_sum_;
    Slice s_cand_max_, s_cand_cnt_, s_cand_ids_, s_cand_vals_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_h_, s_df_norm_, s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_v_sc_;
    Slice s_df_aout_, s_df_mlp_, s_df_logits_, s_df_out_tok_, s_df_margin_, s_df_out_tok2_, s_df_prob2_;
    Slice s_df_b_slots_, s_df_b_ctxs_, s_df_b_qpos_;
    Slice s_df_ing_src_, s_df_ing_slot_, s_df_ing_pos_;
};

} // namespace mimo
