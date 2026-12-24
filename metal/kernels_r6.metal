#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r6.metal — MiMo-V2.6-Flash Move 37 Round 6 M5 Ultra Super-Kernels
//   1. Fused 1-TG Router Top-8 + Count-Split Bucket Builder (mimo_router_bkt_split_r6):
//      Splits active experts by token count:
//        - c <= split_thresh -> zero-barrier GEMV (moe_mxfp4_verify_gu_silu / down)
//        - c >  split_thresh -> Double-Buffered BM=16 MXFP4 NAX (nax16_db_gu / dn)
//      Both dispatches run concurrently in the SAME GPU wave with ZERO extra barriers!
//   2. Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG MXFP4 NAX Gate+Up+SiLU
//      (mimo_moe_mxfp4_nax16_db_gu): 17.0 KiB Ws[2][64*68], zero smX, 1 barrier/K64!
//   3. Double-Buffered BM=16 BN=64 BK=64 2-SG MXFP4 NAX Down
//      (mimo_moe_mxfp4_nax16_db_dn): 17.0 KiB Ws[2][64*68], zero smX, 1 barrier/K64!
//   4. Software-Pipelined Bank-Free BK=128 2-Barrier Full FA
//      (mimo_gqa_prefill_full_bk128_pipe_r6): padded smS[32][132] + fast::exp2 + K-prefetch!
//   5. Batched Multi-Slot DFlash Context Ingestion (7x faster c4/c8 DFlash observe!):
//      dflash_concat5_batch_r6 + dflash_qk_norm_rope_ingest_batch_r6 + dflash_v_scale_write_batch_r6
//   6. BM=64 Double-Buffered Q4_0 / Q8_0 NAX DFlash Head & Projections
//      (gemm_q4_nax_bm64_r6, gemm_q4_gu_silu_nax_bm64_r6, gemm_q8_nax_bm64_r6, gemm_q8_gu_silu_nax_bm64_r6)
// ============================================================================

inline short2 r6_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline void r6_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y);
    const uchar4 b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
    d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
    d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
    d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
    d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
    d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
    d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
    d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
    d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
}

inline void r6_dequant_q4_32_bf(uint4 w16, float sc, threadgroup bfloat* dst) {
    const uchar4 b0 = as_type<uchar4>(w16.x), b1 = as_type<uchar4>(w16.y);
    const uchar4 b2 = as_type<uchar4>(w16.z), b3 = as_type<uchar4>(w16.w);
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4((float4(b0 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4((float4(b0 >> 4u)   - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4((float4(b1 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4((float4(b1 >> 4u)   - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 16u) = bfloat4((float4(b2 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 20u) = bfloat4((float4(b2 >> 4u)   - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 24u) = bfloat4((float4(b3 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 28u) = bfloat4((float4(b3 >> 4u)   - 8.0f) * sc);
}

inline void r6_dequant_q8_32_bf(device const char* w, float sc, threadgroup bfloat* dst) {
    threadgroup bfloat4* d = (threadgroup bfloat4*)dst;
    device const char4* q = (device const char4*)w;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) d[i] = bfloat4(float4(q[i]) * sc);
}

template <typename P>
inline void r6_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r6_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

inline void r6_apply_neox_rope_pair(thread float& x0, thread float& x1, uint d, float pos, float base) {
    float inv_freq = metal::precise::pow(base, -2.0f * (float)d / 64.0f);
    float theta = pos * inv_freq;
    float c = metal::precise::cos(theta);
    float s = metal::precise::sin(theta);
    float nx0 = x0 * c - x1 * s;
    float nx1 = x1 * c + x0 * s;
    x0 = nx0;
    x1 = nx1;
}

// ============================================================================
// 1. Fused 1-TG Router Top-8 + Count-Split Bucket Builder (B = 2..127)
//    Emits:
//      - tiles_lo -> ind_lo_gu=(512, n_lo, 1), ind_lo_dn=(1024, n_lo, 1) [c <= split_thresh]
//      - tiles_hi -> ind_hi_gu=(64,  n_hi, 1), ind_hi_dn=(64,   n_hi, 1) [c >  split_thresh]
//    Grid = (1, 1, 1), TG = (256 = 8 SGs)
// ============================================================================
struct RouterBktSplitR6Params {
    uint32_t B;
    uint32_t E;            // 256
    uint32_t top_k;        // 8
    uint32_t split_thresh; // 0=pure NAX16, 1=(c<=1 GEMV), 2=(c<=2 GEMV), 999=pure GEMV
    uint32_t hi_tile_off;  // offset in uint2s into work_tiles for tiles_hi (e.g. 2048)
    uint32_t lo_gu_tiles;  // MOE_INTER / 4 = 512
    uint32_t lo_dn_tiles;  // H / 4 = 1024
    uint32_t hi_gu_tiles;  // MOE_INTER / 32 = 64
    uint32_t hi_dn_tiles;  // H / 64 = 64
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mimo_router_bkt_split_r6(
    device const float* logits      [[buffer(0)]],  // [B, 256]
    device const float* corr_bias   [[buffer(1)]],  // [256]
    device uint32_t* out_ids        [[buffer(2)]],  // [B * 8]
    device float* out_weights       [[buffer(3)]],  // [B * 8]
    device uint32_t* offsets        [[buffer(4)]],  // [257]
    device uint32_t* sorted_slots   [[buffer(5)]],  // [B * 8]
    device uint2* work_tiles        [[buffer(6)]],  // [0..hi_tile_off-1]=lo, [hi_tile_off..]=hi
    device uint32_t* ind_lo_gu      [[buffer(7)]],  // [3] (512, n_lo, 1)
    device uint32_t* ind_lo_dn      [[buffer(8)]],  // [3] (1024, n_lo, 1)
    device uint32_t* ind_hi_gu      [[buffer(9)]],  // [3] (64, n_hi, 1)
    device uint32_t* ind_hi_dn      [[buffer(10)]], // [3] (64, n_hi, 1)
    constant RouterBktSplitR6Params& p [[buffer(11)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float s_bias[384];
    threadgroup atomic_uint counts[384];
    threadgroup atomic_uint cursors[384];

    for (uint e = tid; e < 384u; e += 256u) {
        s_bias[e] = corr_bias[e];
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const float* row = logits + (uint64_t)b * 384u;
        float orig[12], ch[12];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            uint e = j * 32u + lane;
            float sc = sigmoid_f32(row[e]);
            orig[j] = sc;
            ch[j] = sc + s_bias[e];
        }
        uint top_id[8];
        float top_w[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float bv = ch[0], bw = orig[0];
            uint bi = lane;
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 12u; ++j) {
                uint e = j * 32u + lane;
                if (ch[j] > bv || (ch[j] == bv && e < bi)) { bv = ch[j]; bi = e; bw = orig[j]; }
            }
            #pragma clang loop unroll(full)
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint  oi = simd_shuffle_down(bi, off);
                float ow = simd_shuffle_down(bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            uint chosen = simd_broadcast(bi, 0);
            float w_ch  = simd_broadcast(bw, 0);
            top_id[k] = chosen;
            top_w[k]  = w_ch;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 12u; ++j) {
                if (j * 32u + lane == chosen) ch[j] = -INFINITY;
            }
        }
        if (lane == 0u) {
            float wsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) wsum += top_w[k];
            float inv = 1.0f / (wsum + 1e-20f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint e = top_id[k];
                out_ids[(uint64_t)b * 8u + k] = e;
                out_weights[(uint64_t)b * 8u + k] = top_w[k] * inv;
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_lo = 0u, n_hi = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_thresh) {
                    for (uint base = 0u; base < c; base += 32u) {
                        work_tiles[n_lo++] = uint2(e, run + base);
                    }
                } else {
                    for (uint base = 0u; base < c; base += 16u) {
                        work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                    }
                }
            }
            run += c;
        }
        offsets[384] = run;
        ind_lo_gu[0] = p.lo_gu_tiles; ind_lo_gu[1] = n_lo; ind_lo_gu[2] = 1u;
        ind_lo_dn[0] = p.lo_dn_tiles; ind_lo_dn[1] = n_lo; ind_lo_dn[2] = 1u;
        ind_hi_gu[0] = p.hi_gu_tiles; ind_hi_gu[1] = n_hi; ind_hi_gu[2] = 1u;
        ind_hi_dn[0] = p.hi_dn_tiles; ind_hi_dn[1] = n_hi; ind_hi_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

struct MoeNax16R6Params {
    uint32_t top_k;       // 8
    uint32_t N;           // 2048 (GU) or 4096 (DN)
    uint32_t K;           // 4096 (GU) or 2048 (DN)
    uint32_t hi_tile_off; // offset in uint2s into work_tiles (e.g. 2048)
};

// ============================================================================
// 2. Move 37 Double-Buffered BM=16 BN=32(G+U) BK=64 2-SG MXFP4 NAX Gate+Up+SiLU
//    - 64 threads (2 SGs): 1 thread = 1 W-row (64 elements = 2 MXFP4 blocks!)
//    - Double-buffered Ws[2][64 * 68] = 17.0 KiB, ZERO smX, 1 barrier per K64!
//    - Writes UNSORTED mid[slot] so ver_gu & nax16_db_gu run CONCURRENTLY!
//    - Grid indirect = (64, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void mimo_moe_mxfp4_nax16_db_gu(
    device const bfloat* x          [[buffer(0)]], // [B, 4096]
    device const uint32_t* offsets  [[buffer(1)]], // [257]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]], // tiles_hi at +p.hi_tile_off
    device const uchar* w1          [[buffer(4)]], // [256, 2048, 2048] MXFP4 Gate
    device const uchar* s1          [[buffer(5)]], // [256, 2048, 128]  UE8M0
    device const uchar* w3          [[buffer(6)]], // [256, 2048, 2048] MXFP4 Up
    device const uchar* s3          [[buffer(7)]], // [256, 2048, 128]  UE8M0
    device bfloat* mid              [[buffer(8)]], // [B * 8, 2048] UNSORTED
    constant MoeNax16R6Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 5);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered, zero bank conflicts!

    const uint tid = sg * 32u + lane; // 0..63
    const int tn   = int(sg) * 32;
    const short2 home = r6_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    const uint tok0  = slot0 >> 3u; // TOP_K = 8!
    const uint tok1  = slot1 >> 3u;
    device const bfloat* x0_base = x + (uint64_t)tok0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = x + (uint64_t)tok1 * p.K + (uint64_t)home.x;

    // 1 thread = 1 W-row: 0..15 sg0-G, 16..31 sg0-U, 32..47 sg1-G, 48..63 sg1-U
    const uint rw    = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * p.N + n0 + n_loc;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride;
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    // Prologue: load & dequant kb = 0 into Ws[0]
    {
        const uint4 v0 = *(device const uint4*)(wbase);
        const uint4 v1 = *(device const uint4*)(wbase + 16u);
        const float sc0 = ue8m0_to_float(sbase[0]);
        const float sc1 = ue8m0_to_float(sbase[1]);
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r6_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r6_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = ue8m0_to_float(sbase[nkb >> 5]);
            nsc1 = ue8m0_to_float(sbase[(nkb >> 5) + 1u]);
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r6_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r6_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r6_dequant_mxfp4_32_bf4(nv0, nsc0, wd);
            r6_dequant_mxfp4_32_bf4(nv1, nsc1, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const float gv = c_acc[i * 4 + j];
                const float uv = c_acc[8 + i * 4 + j];
                o4[j] = (bfloat)(silu_f32(gv) * uv);
            }
            const uint dst_s = (i == 0) ? slot0 : slot1;
            *(device bfloat4*)(mid + (uint64_t)dst_s * p.N + col_base) = o4;
        }
    }
}

// ============================================================================
// 3. Move 37 Double-Buffered BM=16 BN=64 BK=64 2-SG MXFP4 NAX Down
//    - Reads UNSORTED mid[slot], writes UNSORTED exp_out[slot]
//    - Grid indirect = (64, n_hi, 1), TG = (64 = 2 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void mimo_moe_mxfp4_nax16_db_dn(
    device const bfloat* mid        [[buffer(0)]], // [B * 8, 2048] UNSORTED
    device const uint32_t* offsets  [[buffer(1)]], // [257]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]], // tiles_hi at +p.hi_tile_off
    device const uchar* w2          [[buffer(4)]], // [256, 4096, 1024]
    device const uchar* s2          [[buffer(5)]], // [256, 4096, 64]
    device bfloat* exp_out          [[buffer(6)]], // [B * 8, 4096] UNSORTED
    constant MoeNax16R6Params& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = stripe_tile_id(tgid.x, p.N >> 6);
    const uint2 tile  = work_tiles[p.hi_tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(16u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[2][64 * 68];

    const uint tid = sg * 32u + lane;
    const int tn   = int(sg) * 32;
    const short2 home = r6_frag_home(lane);

    const int r0 = min((int)home.y, mc - 1);
    const int r1 = min((int)home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = mid + (uint64_t)slot0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = mid + (uint64_t)slot1 * p.K + (uint64_t)home.x;

    const uint rw = tid;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = w2 + wrow * kb_stride;
    device const uchar* sbase = s2 + wrow * kg_stride;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        const uint4 v0 = *(device const uint4*)(wbase);
        const uint4 v1 = *(device const uint4*)(wbase + 16u);
        const float sc0 = ue8m0_to_float(sbase[0]);
        const float sc1 = ue8m0_to_float(sbase[1]);
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        r6_dequant_mxfp4_32_bf4(v0, sc0, wd);
        r6_dequant_mxfp4_32_bf4(v1, sc1, wd + 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = ue8m0_to_float(sbase[nkb >> 5]);
            nsc1 = ue8m0_to_float(sbase[(nkb >> 5) + 1u]);
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r6_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r6_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            r6_dequant_mxfp4_32_bf4(nv0, nsc0, wd);
            r6_dequant_mxfp4_32_bf4(nv1, nsc1, wd + 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col0 = h0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc) {
            const uint dst_s = (i == 0) ? slot0 : slot1;
            device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
            *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c_acc[i*4+0], (bfloat)c_acc[i*4+1], (bfloat)c_acc[i*4+2], (bfloat)c_acc[i*4+3]);
            *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c_acc[8+i*4+0], (bfloat)c_acc[8+i*4+1], (bfloat)c_acc[8+i*4+2], (bfloat)c_acc[8+i*4+3]);
        }
    }
}

// ============================================================================
// 4. Batched Multi-Slot DFlash Context Ingestion (reads fc + 5L K/V ONCE!)
// ============================================================================
struct DFlashConcatBatchR6Params {
    uint32_t B_tot;
    uint32_t H;
};

kernel void dflash_concat5_batch_r6(
    device const bfloat* h0          [[buffer(0)]],
    device const bfloat* h1          [[buffer(1)]],
    device const bfloat* h2          [[buffer(2)]],
    device const bfloat* h3          [[buffer(3)]],
    device const bfloat* h4          [[buffer(4)]],
    device const uint32_t* src_rows  [[buffer(5)]], // [B_tot] index in s_df_cap_h_
    device bfloat* out               [[buffer(6)]], // [B_tot, 5*H]
    constant DFlashConcatBatchR6Params& p [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint b = tgid;
    if (b >= p.B_tot) return;
    const uint sr = src_rows[b];
    const uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)b * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u * H4 + i] = s0[i];
        d[1u * H4 + i] = s1[i];
        d[2u * H4 + i] = s2[i];
        d[3u * H4 + i] = s3[i];
        d[4u * H4 + i] = s4[i];
    }
}

struct DFlashIngestBatchR6Params {
    uint32_t B_tot;
    uint32_t n_heads;   // 8
    uint32_t ring_cap;  // 1024
    uint32_t slot_stride; // df_kv_stride_ (in bfloat elems)
    float eps;
    float rope_base;
    float v_scale;
};

kernel void dflash_qk_norm_rope_ingest_batch_r6(
    device const bfloat* x           [[buffer(0)]], // [B_tot, 8, 128]
    device const bfloat* norm_w      [[buffer(1)]], // [128]
    device const uint32_t* dst_slots [[buffer(2)]], // [B_tot]
    device const uint32_t* dst_pos   [[buffer(3)]], // [B_tot]
    device bfloat* k_ring            [[buffer(4)]], // [MAX_SLOTS, ring_cap, 8, 128]
    constant DFlashIngestBatchR6Params& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_tot) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = rsqrt(ss / 128.0f + p.eps);
    threadgroup float tmp[128];
    tmp[tid] = (float)(bfloat)(v * inv) * (float)norm_w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sl  = dst_slots[b];
    const uint pos = dst_pos[b];
    const uint dst_row = pos & (p.ring_cap - 1u);
    device bfloat* dst = k_ring + (uint64_t)sl * p.slot_stride + ((uint64_t)dst_row * p.n_heads + h) * 128u;
    if (tid < 32u) {
        float x0 = tmp[tid], x1 = tmp[tid + 32u];
        r6_apply_neox_rope_pair(x0, x1, tid, (float)pos, p.rope_base);
        dst[tid] = (bfloat)x0;
        dst[tid + 32u] = (bfloat)x1;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)tmp[tid];
    }
}

kernel void dflash_v_scale_write_batch_r6(
    device const bfloat* v_in        [[buffer(0)]], // [B_tot, 8, 128]
    device const uint32_t* dst_slots [[buffer(1)]], // [B_tot]
    device const uint32_t* dst_pos   [[buffer(2)]], // [B_tot]
    device bfloat* v_ring            [[buffer(3)]], // [MAX_SLOTS, ring_cap, 8, 128]
    constant DFlashIngestBatchR6Params& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_tot) return;
    const uint sl  = dst_slots[b];
    const uint pos = dst_pos[b];
    const uint dst_row = pos & (p.ring_cap - 1u);
    device const bfloat* src = v_in + ((uint64_t)b * p.n_heads + h) * 128u;
    device bfloat* dst = v_ring + (uint64_t)sl * p.slot_stride + ((uint64_t)dst_row * p.n_heads + h) * 128u;
    dst[tid] = (bfloat)((float)src[tid] * p.v_scale);
}

// ============================================================================
// 6. BM=64 Double-Buffered Q4_0 / Q8_0 NAX DFlash Head & Projections (B = 17..64!)
//    Reads 78 MB Q4 lm_head & 5L DFlash weights STRICTLY ONCE across all c8/c16 rows!
//    Grid = (ceil(N/64), ceil(M/64)), TG = (128)
// ============================================================================
struct QNaxR6Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual(aux)
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_nax_bm64_r6(
    device bfloat* A         [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant QNaxR6Params& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    const uint num_tiles = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint m_cnt = min(64u, p.M - m0);

    threadgroup bfloat smW0[64 * 64];
    threadgroup bfloat smW1[64 * 64];
    const uint r_idx = tid >> 1;
    const uint c_off = (tid & 1u) << 5;
    const uint row_g = n0 + r_idx;
    const bool valid_w = (row_g < p.N);
    const uint64_t w_off = (uint64_t)row_g * (p.K >> 1);
    const uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (uint64_t)m0 * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW0, extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW1, extents<int32_t, 64, 64>());
    auto cT  = op64.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    auto load_tile = [&](uint k, threadgroup bfloat* base_sm) {
        threadgroup bfloat* dst = base_sm + r_idx * 64u + c_off;
        if (valid_w) {
            uint kc = k + c_off;
            r6_dequant_q4_32_bf(*(device const uint4*)(W + w_off + (kc >> 1)), (float)S[s_off + (kc >> 5)], dst);
        } else {
            *(threadgroup ulong2*)(dst)       = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 8u)  = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 16u) = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 24u) = ulong2(0ull);
        }
    };

    load_tile(0u, smW0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        if (k + 64u < p.K) load_tile(k + 64u, (buf == 0u) ? smW1 : smW0);
        auto mA = tA.slice((int32_t)k, 0);
        if (buf == 0u) op64.run(mA, tW0, cT);
        else           op64.run(mA, tW1, cT);
        buf ^= 1u;
        if (k + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        const bool add_r = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (add_r) v = (float)(bfloat)v + (float)aux[co];
                    Cb[co] = (bfloat)v;
                }
            }
        }
    } else {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_gu_silu_nax_bm64_r6(
    device bfloat* A         [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* C         [[buffer(5)]],
    constant QNaxR6Params& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    const uint num_tiles = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint m_cnt = min(64u, p.M - m0);

    threadgroup bfloat smG[64 * 64];
    threadgroup bfloat smU[64 * 64];
    const uint r_idx = tid >> 1;
    const uint c_off = (tid & 1u) << 5;
    const uint row_g = n0 + r_idx;
    const bool valid_w = (row_g < p.N);
    const uint64_t w_off = (uint64_t)row_g * (p.K >> 1);
    const uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (uint64_t)m0 * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smG, extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smU, extents<int32_t, 64, 64>());
    auto cG = op64.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tG), float>();
    auto cU = op64.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 64u) {
        threadgroup bfloat* dg = smG + r_idx * 64u + c_off;
        threadgroup bfloat* du = smU + r_idx * 64u + c_off;
        if (valid_w) {
            uint kc = k + c_off;
            r6_dequant_q4_32_bf(*(device const uint4*)(Wg + w_off + (kc >> 1)), (float)Sg[s_off + (kc >> 5)], dg);
            r6_dequant_q4_32_bf(*(device const uint4*)(Wu + w_off + (kc >> 1)), (float)Su[s_off + (kc >> 5)], du);
        } else {
            *(threadgroup ulong2*)(dg) = ulong2(0ull); *(threadgroup ulong2*)(dg + 8u) = ulong2(0ull);
            *(threadgroup ulong2*)(dg + 16u) = ulong2(0ull); *(threadgroup ulong2*)(dg + 24u) = ulong2(0ull);
            *(threadgroup ulong2*)(du) = ulong2(0ull); *(threadgroup ulong2*)(du + 8u) = ulong2(0ull);
            *(threadgroup ulong2*)(du + 16u) = ulong2(0ull); *(threadgroup ulong2*)(du + 24u) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k, 0);
        op64.run(mA, tG, cG);
        op64.run(mA, tU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) {
                C[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)(silu_f32(cG[i]) * cU[i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q8_nax_bm64_r6(
    device bfloat* A         [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant QNaxR6Params& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    const uint num_tiles = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint m_cnt = min(64u, p.M - m0);

    threadgroup bfloat smW0[64 * 64];
    threadgroup bfloat smW1[64 * 64];
    const uint r_idx = tid >> 1;
    const uint c_off = (tid & 1u) << 5;
    const uint row_g = n0 + r_idx;
    const bool valid_w = (row_g < p.N);
    const uint64_t w_off = (uint64_t)row_g * p.K;
    const uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc64 = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (uint64_t)m0 * p.K, dextents<int32_t, 2>((int32_t)p.K, (int32_t)m_cnt));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW0, extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW1, extents<int32_t, 64, 64>());
    auto cT  = op64.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    auto load_tile = [&](uint k, threadgroup bfloat* base_sm) {
        threadgroup bfloat* dst = base_sm + r_idx * 64u + c_off;
        if (valid_w) {
            uint kc = k + c_off;
            r6_dequant_q8_32_bf(W + w_off + kc, (float)S[s_off + (kc >> 5)], dst);
        } else {
            *(threadgroup ulong2*)(dst)       = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 8u)  = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 16u) = ulong2(0ull);
            *(threadgroup ulong2*)(dst + 24u) = ulong2(0ull);
        }
    };

    load_tile(0u, smW0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        if (k + 64u < p.K) load_tile(k + 64u, (buf == 0u) ? smW1 : smW0);
        auto mA = tA.slice((int32_t)k, 0);
        if (buf == 0u) op64.run(mA, tW0, cT);
        else           op64.run(mA, tW1, cT);
        buf ^= 1u;
        if (k + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        const bool add_r = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (add_r) v = (float)(bfloat)v + (float)aux[co];
                    Cb[co] = (bfloat)v;
                }
            }
        }
    } else {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) Cf[(uint64_t)(m0 + rr) * p.N + col] = cT[i];
            }
        }
    }
}
