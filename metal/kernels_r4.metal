#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r4.metal — MiMo-V2.6-Pro-MOPD Move 37 Round 2 M5 Ultra Super-Kernels
// Adapted for TP=2 Dual-Mac dimensions: E=384, H=6144, MOE_INTER=1024,
// QKV_DIM=13568, O_IN_DIM=8192, Q_HEADS=64, KV_HEADS=4, V_LOCAL=76288.
// Credits:
//   - BM=128 BK=128 padded Ws[64*136] 8-SG NAX & direct-gather MoE architecture
//     adapted from @LazyLocalLLM (opt-v8b, https://github.com/LazyLocalLLM/glm53-m5-ultra)
//     building on @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
//   - GPU batched candidate filtering inspired by oMLX PR #6203.
// ============================================================================

inline uint r4_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r4_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline float4 r4_fp8_lut4(uint w32) {
    const uchar4 b = as_type<uchar4>(w32);
    return float4(half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]));
}

inline void r4_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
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

template <typename P>
inline void r4_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r4_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. 2D Indirect Bucket Builder for BM=128 MXFP4 MoE Prefill (384 experts, top_k=8)
//    ind_gu = (MOE_INTER/32 = 32, n_tiles, 1), ind_dn = (H/64 = 96, n_tiles, 1)
// ============================================================================
struct MoeBkt128R4Params {
    uint32_t total_slots; // B * 8
    uint32_t num_experts; // 384
    uint32_t tile_m;      // 128
    uint32_t n_tiles_gu;  // 32 (MOE_INTER / 32)
    uint32_t n_tiles_dn;  // 96 (H / 64)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_buckets_128_r4(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]], // [385]
    device uint32_t* sorted_slots   [[buffer(2)]], // [B * 8]
    device uint2* work_tiles        [[buffer(3)]], // [384 + B*8]
    device uint32_t* ind_gu         [[buffer(4)]], // [3] (n_tiles_gu, n_tiles, 1)
    device uint32_t* ind_dn         [[buffer(5)]], // [3] (n_tiles_dn, n_tiles, 1)
    constant MoeBkt128R4Params& p   [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < p.num_experts; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += p.tile_m) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offsets[p.num_experts] = run;
        ind_gu[0] = p.n_tiles_gu; ind_gu[1] = n_tiles; ind_gu[2] = 1u;
        ind_dn[0] = p.n_tiles_dn; ind_dn[1] = n_tiles; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct MoeSegR4Params {
    uint32_t top_k; // 8
    uint32_t N;     // 1024 (gu) or 6144 (dn)
    uint32_t K;     // 6144 (gu) or 1024 (dn)
};

// ============================================================================
// 2. Direct-Gather BM=128 BN=64(32G+32U) BK=128 Ws[64*136] 8-SG MXFP4 MoE Gate+Up+SiLU
//    - Eliminates silu_pair_bf16 completely (-69 dispatches)!
//    - Grid indirect = (N/32 = 32, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg128_r4(
    device const bfloat* x          [[buffer(0)]], // [B, 6144]
    device const uint32_t* offsets  [[buffer(1)]], // [385]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w1          [[buffer(4)]], // [384, 1024, 3072] MXFP4 Gate
    device const uchar* s1          [[buffer(5)]], // [384, 1024, 192]  UE8M0
    device const uchar* w3          [[buffer(6)]], // [384, 1024, 3072] MXFP4 Up
    device const uchar* s3          [[buffer(7)]], // [384, 1024, 192]  UE8M0
    device bfloat* mid_sorted       [[buffer(8)]], // [B * 8, 1024]
    constant MoeSegR4Params& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, p.N >> 5);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint n0     = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint tok = sorted_s[m0 + (uint)r] >> 3; // top_k = 8
            a_off[m][i] = (uint64_t)tok * p.K + (uint64_t)home.x;
        }
    }

    const uint rw    = tid >> 2;          // 0..63
    const uint ch    = tid & 3u;          // 0..3 (32-elem MXFP4 block)
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
    const uint64_t wrow = (uint64_t)e * p.N + n0 + n_loc;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = x + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    const float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)(silu_f32(gv) * uv);
                }
                *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r0)) * p.N + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const float gv = (float)(bfloat)c1_acc[i * 4 + j];
                        const float uv = (float)(bfloat)c1_acc[8 + i * 4 + j];
                        o4[j] = (bfloat)(silu_f32(gv) * uv);
                    }
                    *(device bfloat4*)(mid_sorted + (uint64_t)(m0 + (uint)(tm + r1)) * p.N + col_base) = o4;
                }
            }
        }
    }
}

// ============================================================================
// 3. BM=128 BN=64 BK=128 Ws[64*136] 8-SG MXFP4 MoE Down (direct scatter!)
//    Grid indirect = (N/64 = 96, n_tiles, 1), TG = (256 = 8 SGs)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg128_r4(
    device const bfloat* mid_sorted [[buffer(0)]], // [B * 8, 1024]
    device const uint32_t* offsets  [[buffer(1)]], // [385]
    device const uint32_t* sorted_s [[buffer(2)]], // [B * 8]
    device const uint2* work_tiles  [[buffer(3)]], // (e, base)
    device const uchar* w2          [[buffer(4)]], // [384, 6144, 512]
    device const uchar* s2          [[buffer(5)]], // [384, 6144, 32]
    device bfloat* exp_out          [[buffer(6)]], // [B * 8, 6144]
    constant MoeSegR4Params& p      [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r4_stripe_bijection(tgid.x, p.N >> 6);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint h0     = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * p.K + home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * p.K + home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * p.K + home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = w2 + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = s2 + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = ue8m0_to_float(sbase[kb >> 5]);
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r4_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_s = sorted_s[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 4. 8-SG BM=128 BN=64 BK=128 Ws[64*136] L0-LUT FP8 Dense NAX (scale_shift = 6 or 7!)
//    Grid = (ceil(N/64), ceil(B/128), 1), TG = (256 = 8 SGs)
// ============================================================================
struct Fp8SegR4Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;           // multiple of 128
    uint32_t n_kb;        // K >> 7
    uint32_t scale_shift; // 6 (QKV 64-row) or 7 (Dense MLP 128-row)
    uint32_t flags;       // bit1: add(aux)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_fp8_seg128_r4(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device const float* S         [[buffer(2)]],
    device const bfloat* aux      [[buffer(3)]],
    device bfloat* Y              [[buffer(4)]],
    constant Fp8SegR4Params& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (m0 >= p.B || n0 >= p.N) return;
    const int mc = (int)min(128u, p.B - m0);

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r4_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    // n0 is always a multiple of 64, so all 64 rows share n_blk for BOTH scale_shift=6 and 7!
    const uint n_blk = n0 >> p.scale_shift;
    device const uchar* w_row = W + (uint64_t)row_g * p.K + ch * 32u;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_w) {
            const float sc = s_row[kb >> 7];
            const uint4 v0 = *(device const uint4*)(w_row + kb);
            const uint4 v1 = *(device const uint4*)(w_row + kb + 16u);
            wdst[0] = bfloat4(r4_fp8_lut4(v0.x) * sc);
            wdst[1] = bfloat4(r4_fp8_lut4(v0.y) * sc);
            wdst[2] = bfloat4(r4_fp8_lut4(v0.z) * sc);
            wdst[3] = bfloat4(r4_fp8_lut4(v0.w) * sc);
            wdst[4] = bfloat4(r4_fp8_lut4(v1.x) * sc);
            wdst[5] = bfloat4(r4_fp8_lut4(v1.y) * sc);
            wdst[6] = bfloat4(r4_fp8_lut4(v1.z) * sc);
            wdst[7] = bfloat4(r4_fp8_lut4(v1.w) * sc);
        } else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r4_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r4_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r4_load_a_dev(pa, ar2 + kb + koff, ar3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        auto write_vec4 = [&](uint64_t out_off, float a, float b, float c, float d) {
            if (p.flags & 2u) {
                const float4 g = float4(*(device const bfloat4*)(aux + out_off));
                *(device bfloat4*)(Y + out_off) = bfloat4(
                    (bfloat)((float)(bfloat)a + g.x),
                    (bfloat)((float)(bfloat)b + g.y),
                    (bfloat)((float)(bfloat)c + g.z),
                    (bfloat)((float)(bfloat)d + g.w)
                );
            } else {
                *(device bfloat4*)(Y + out_off) = bfloat4((bfloat)a, (bfloat)b, (bfloat)c, (bfloat)d);
            }
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                if (col0 + 3u < p.N) write_vec4(row_off + col0, c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                if (col1 + 3u < p.N) write_vec4(row_off + col1, c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint64_t row_off = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) write_vec4(row_off + col0, c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) write_vec4(row_off + col1, c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 5. 8 KB Narrow BN=32 Double-Buffered Split-K FP8 NAX (B=9..32, c4/c8 turbo!)
//    Grid = (ceil(N/32), sk, 1), TG = (128 = 4 SGs)
// ============================================================================
struct Fp8SkBn32R4Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;
    uint32_t scale_shift; // 6 or 7
    uint32_t sk;
    uint32_t flags;
};

template <int BM>
inline void r4_fp8_sk_bn32_impl(
    device bfloat* A, device const uchar* W, device const float* S,
    device float* partial, constant Fp8SkBn32R4Params& p,
    uint2 tgid, uint tid, threadgroup bfloat (*smW)[32 * 64]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r4_stripe_bijection(tgid.x, num_n) * 32u;
    const uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    const uint k_blocks = p.K >> 6;
    const uint kb_per = (k_blocks + p.sk - 1u) / p.sk;
    const uint st_start = sk_id * kb_per;
    const uint st_end   = min(k_blocks, st_start + kb_per);
    const uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.B * p.N;

    if (st_start >= st_end) {
        for (uint r = 0u; r < p.B; ++r) {
            for (uint c = tid; c < 32u; c += 128u) {
                if (n0 + c < p.N) partial[base_sk + (uint64_t)r * p.N + n0 + c] = 0.0f;
            }
        }
        return;
    }

    const uint n_blk = n0 >> p.scale_shift;
    const uint r_loc = tid >> 2;          // 0..31
    const uint c_loc = (tid & 3u) << 4;   // 0, 16, 32, 48
    const uint g_row = min(n0 + r_loc, p.N - 1u);
    device const uchar* w_row = W + (uint64_t)g_row * p.K;
    device const float* s_row = S + (uint64_t)n_blk * p.n_kb;

    auto stage_w = [&](uint kb, uint buf) {
        const float sc = s_row[kb >> 7];
        const uint4 v0 = *(device const uint4*)(w_row + kb + c_loc);
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&smW[buf][r_loc * 64u + c_loc]);
        dst[0] = bfloat4(r4_fp8_lut4(v0.x) * sc);
        dst[1] = bfloat4(r4_fp8_lut4(v0.y) * sc);
        dst[2] = bfloat4(r4_fp8_lut4(v0.z) * sc);
        dst[3] = bfloat4(r4_fp8_lut4(v0.w) * sc);
    };

    constexpr auto desc = matmul2d_descriptor(
        BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.B));
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 32>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smW[1][0], extents<int32_t, 64, 32>());

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    stage_w(st_start << 6, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint st = st_start; st < st_end; ++st) {
        const uint buf = (st - st_start) & 1u;
        if (st + 1u < st_end) stage_w((st + 1u) << 6, buf ^ 1u);
        auto mA = tA.slice((int32_t)(st << 6), 0);
        if (buf == 0u) op.run(mA, tB0, cT);
        else           op.run(mA, tB1, cT);
        if (st + 1u < st_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < p.B && col < p.N) partial[base_sk + (uint64_t)row * p.N + col] = cT[i];
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m16_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<16>(A, W, S, partial, p, tgid, tid, smW); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m32_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<32>(A, W, S, partial, p, tgid, tid, smW); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_fp8_nax_sk_bn32_m64_r4(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const float* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Fp8SkBn32R4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[2][32 * 64]; r4_fp8_sk_bn32_impl<64>(A, W, S, partial, p, tgid, tid, smW); }

// ============================================================================
// 6. Split-K Direct-Device BF16 NAX (B=9..32 o_proj [6144, 8192]: 96 -> 384 TGs!)
//    Grid = (ceil(N/64), sk, 1), TG = (128 = 4 SGs)
// ============================================================================
struct Bf16SkR4Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t sk;
};

template <int BM>
inline void r4_bf16_sk_impl(
    device bfloat* A, device bfloat* B, device float* partial,
    constant Bf16SkR4Params& p, uint2 tgid
) {
    const uint num_n = (uint)((p.N + 63) >> 6);
    const int32_t n0 = (int32_t)(r4_stripe_bijection(tgid.x, num_n) * 64u);
    const uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    const int32_t k_per = ((p.K / (int32_t)p.sk) + 63) & ~63;
    const int32_t k0 = (int32_t)sk_id * k_per;
    const int32_t k1 = min(p.K, k0 + k_per);
    const uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.M * (uint64_t)p.N;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, n0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (int32_t k = k0; k < k1; k += 64) {
        auto mA = tA.slice(k, 0);
        auto mB = tB.slice(k, n0);
        op.run(mA, mB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int32_t col = n0 + (int32_t)idx[0], row = (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                partial[base_sk + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_sk_m16_r4(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* partial [[buffer(2)]], constant Bf16SkR4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { r4_bf16_sk_impl<16>(A, B, partial, p, tgid); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_sk_m32_r4(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* partial [[buffer(2)]], constant Bf16SkR4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { r4_bf16_sk_impl<32>(A, B, partial, p, tgid); }

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_sk_m64_r4(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* partial [[buffer(2)]], constant Bf16SkR4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { r4_bf16_sk_impl<64>(A, B, partial, p, tgid); }

struct SplitKReduceR4Params {
    uint32_t B;
    uint32_t N;
    uint32_t sk;
    uint32_t flags; // bit1: add residual aux
};

// Grid = (ceil(B*N/4), 1, 1) threads
kernel void splitk_reduce_f32_to_bf16_r4(
    device const float* partial    [[buffer(0)]],
    device const bfloat* aux       [[buffer(1)]],
    device bfloat* Y               [[buffer(2)]],
    constant SplitKReduceR4Params& p [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const uint64_t total = (uint64_t)p.B * p.N;
    const uint64_t idx = (uint64_t)gid * 4ull;
    if (idx + 3ull < total) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < p.sk; ++s) {
            acc += *(device const float4*)(partial + (uint64_t)s * total + idx);
        }
        if (p.flags & 2u) {
            const float4 r = float4(*(device const bfloat4*)(aux + idx));
            *(device bfloat4*)(Y + idx) = bfloat4(
                (bfloat)((float)(bfloat)acc.x + r.x),
                (bfloat)((float)(bfloat)acc.y + r.y),
                (bfloat)((float)(bfloat)acc.z + r.z),
                (bfloat)((float)(bfloat)acc.w + r.w)
            );
        } else {
            *(device bfloat4*)(Y + idx) = bfloat4(acc);
        }
    } else if (idx < total) {
        for (uint64_t k = idx; k < total; ++k) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.sk; ++s) acc += partial[(uint64_t)s * total + k];
            if (p.flags & 2u) acc = (float)(bfloat)acc + (float)aux[k];
            Y[k] = (bfloat)acc;
        }
    }
}

// ============================================================================
// 7. Unpack-Once Hoisted Bucketed MXFP4 Verify Kernels (B=2..32, 100% bit-exact!)
//    Hoists FP4_PAIR_H LUT unpack OUTSIDE the NB loop (up to 8x less ALU!)
//    and handles up to NB=8 in a single pass (zero redundant DRAM weight reads!)
// ============================================================================
struct MoeVerifyR4Params {
    uint32_t top_k;  // 8
    uint32_t N;      // 1024 (gu) or 6144 (dn)
    uint32_t K;      // 6144 (gu) or 1024 (dn)
    uint32_t tile_m; // 32
};

template <uint NB>
inline void r4_moe_verify_gu_hoisted(
    device const bfloat* x, device const uint32_t* sorted_s,
    device const uchar* gw, device const uchar* gs,
    device const uchar* uw, device const uchar* us,
    device bfloat* mid, uint base, uint r,
    constant MoeVerifyR4Params& p, uint lane
) {
    float ag[NB], au[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        ag[i] = 0.0f; au[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vgw = *(device const uint4*)(gw + off);
        const uint4 vuw = *(device const uint4*)(uw + off);
        const float sgv = ue8m0_to_float(gs[g]);
        const float suv = ue8m0_to_float(us[g]);
        const uint cg[4] = {vgw.x, vgw.y, vgw.z, vgw.w};
        const uint cu[4] = {vuw.x, vuw.y, vuw.z, vuw.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 bg = as_type<uchar4>(cg[c]);
            const float4 wg0 = float4(half4(FP4_PAIR_H[bg.x], FP4_PAIR_H[bg.y])) * sgv;
            const float4 wg1 = float4(half4(FP4_PAIR_H[bg.z], FP4_PAIR_H[bg.w])) * sgv;
            const uchar4 bu = as_type<uchar4>(cu[c]);
            const float4 wu0 = float4(half4(FP4_PAIR_H[bu.x], FP4_PAIR_H[bu.y])) * suv;
            const float4 wu1 = float4(half4(FP4_PAIR_H[bu.z], FP4_PAIR_H[bu.w])) * suv;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(x + (uint64_t)(slots[i] >> 3) * p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                ag[i] += dot(wg0, x0) + dot(wg1, x1);
                au[i] += dot(wu0, x0) + dot(wu1, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float og = (float)(bfloat)simd_sum(ag[i]);
        const float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) mid[(uint64_t)slots[i] * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

template <uint NB>
inline void r4_moe_verify_gu_2r_hoisted(
    device const bfloat* x, device const uint32_t* sorted_s,
    device const uchar* gw0, device const uchar* gs0,
    device const uchar* gw1, device const uchar* gs1,
    device const uchar* uw0, device const uchar* us0,
    device const uchar* uw1, device const uchar* us1,
    device bfloat* mid, uint base, uint rb,
    constant MoeVerifyR4Params& p, uint lane
) {
    float ag0[NB], ag1[NB], au0[NB], au1[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        ag0[i] = 0.0f; ag1[i] = 0.0f; au0[i] = 0.0f; au1[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vgw0 = *(device const uint4*)(gw0 + off), vgw1 = *(device const uint4*)(gw1 + off);
        const uint4 vuw0 = *(device const uint4*)(uw0 + off), vuw1 = *(device const uint4*)(uw1 + off);
        const float sg0 = ue8m0_to_float(gs0[g]), sg1 = ue8m0_to_float(gs1[g]);
        const float su0 = ue8m0_to_float(us0[g]), su1 = ue8m0_to_float(us1[g]);
        const uint cg0[4] = {vgw0.x, vgw0.y, vgw0.z, vgw0.w};
        const uint cg1[4] = {vgw1.x, vgw1.y, vgw1.z, vgw1.w};
        const uint cu0[4] = {vuw0.x, vuw0.y, vuw0.z, vuw0.w};
        const uint cu1[4] = {vuw1.x, vuw1.y, vuw1.z, vuw1.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 bg0 = as_type<uchar4>(cg0[c]), bg1 = as_type<uchar4>(cg1[c]);
            const uchar4 bu0 = as_type<uchar4>(cu0[c]), bu1 = as_type<uchar4>(cu1[c]);
            const float4 wg0a = float4(half4(FP4_PAIR_H[bg0.x], FP4_PAIR_H[bg0.y])) * sg0;
            const float4 wg0b = float4(half4(FP4_PAIR_H[bg0.z], FP4_PAIR_H[bg0.w])) * sg0;
            const float4 wg1a = float4(half4(FP4_PAIR_H[bg1.x], FP4_PAIR_H[bg1.y])) * sg1;
            const float4 wg1b = float4(half4(FP4_PAIR_H[bg1.z], FP4_PAIR_H[bg1.w])) * sg1;
            const float4 wu0a = float4(half4(FP4_PAIR_H[bu0.x], FP4_PAIR_H[bu0.y])) * su0;
            const float4 wu0b = float4(half4(FP4_PAIR_H[bu0.z], FP4_PAIR_H[bu0.w])) * su0;
            const float4 wu1a = float4(half4(FP4_PAIR_H[bu1.x], FP4_PAIR_H[bu1.y])) * su1;
            const float4 wu1b = float4(half4(FP4_PAIR_H[bu1.z], FP4_PAIR_H[bu1.w])) * su1;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(x + (uint64_t)(slots[i] >> 3) * p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                ag0[i] += dot(wg0a, x0) + dot(wg0b, x1);
                ag1[i] += dot(wg1a, x0) + dot(wg1b, x1);
                au0[i] += dot(wu0a, x0) + dot(wu0b, x1);
                au1[i] += dot(wu1a, x0) + dot(wu1b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float og0 = (float)(bfloat)simd_sum(ag0[i]), ou0 = (float)(bfloat)simd_sum(au0[i]);
        const float og1 = (float)(bfloat)simd_sum(ag1[i]), ou1 = (float)(bfloat)simd_sum(au1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[rb]      = (bfloat)(silu_f32(og0) * ou0);
            dst[rb + 1u] = (bfloat)(silu_f32(og1) * ou1);
        }
    }
}

template <uint NB>
inline void r4_moe_verify_down_hoisted(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw, device const uchar* ds,
    device bfloat* out, uint base, uint r,
    constant MoeVerifyR4Params& p, uint lane
) {
    float a[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        a[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vdw = *(device const uint4*)(dw + off);
        const float sc = ue8m0_to_float(ds[g]);
        const uint cd[4] = {vdw.x, vdw.y, vdw.z, vdw.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 bd = as_type<uchar4>(cd[c]);
            const float4 wd0 = float4(half4(FP4_PAIR_H[bd.x], FP4_PAIR_H[bd.y])) * sc;
            const float4 wd1 = float4(half4(FP4_PAIR_H[bd.z], FP4_PAIR_H[bd.w])) * sc;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(mid + (uint64_t)slots[i] * p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                a[i] += dot(wd0, x0) + dot(wd1, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float o = simd_sum(a[i]);
        if (lane == 0u) out[(uint64_t)slots[i] * p.N + r] = (bfloat)o;
    }
}

template <uint NB>
inline void r4_moe_verify_down_2r_hoisted(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw0, device const uchar* ds0,
    device const uchar* dw1, device const uchar* ds1,
    device bfloat* out, uint base, uint rb,
    constant MoeVerifyR4Params& p, uint lane
) {
    float a0[NB], a1[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; slots[i] = sorted_s[base + i]; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vw0 = *(device const uint4*)(dw0 + off), vw1 = *(device const uint4*)(dw1 + off);
        const float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);
        const uint c0[4] = {vw0.x, vw0.y, vw0.z, vw0.w};
        const uint c1[4] = {vw1.x, vw1.y, vw1.z, vw1.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 b0 = as_type<uchar4>(c0[c]), b1 = as_type<uchar4>(c1[c]);
            const float4 w0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc0;
            const float4 w0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc0;
            const float4 w1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc1;
            const float4 w1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc1;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(mid + (uint64_t)slots[i] * p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        const float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[rb]      = (bfloat)o0;
            dst[rb + 1u] = (bfloat)o1;
        }
    }
}

kernel void moe_mxfp4_verify_gu_silu_r4(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeVerifyR4Params& p   [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(p.tile_m, end - base);
    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r4_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t base_r0 = (uint64_t)e * p.N + rb;
    const uint64_t base_r1 = base_r0 + 1ull;
    device const uchar* gw0 = w1 + base_r0 * kb, *gs0 = s1 + base_r0 * kg;
    device const uchar* gw1 = w1 + base_r1 * kb, *gs1 = s1 + base_r1 * kg;
    device const uchar* uw0 = w3 + base_r0 * kb, *us0 = s3 + base_r0 * kg;
    device const uchar* uw1 = w3 + base_r1 * kb, *us1 = s3 + base_r1 * kg;

    if (cnt <= 4u) {
        if (cnt == 1u)      r4_moe_verify_gu_2r_hoisted<1u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base, rb, p, lane);
        else if (cnt == 2u) r4_moe_verify_gu_2r_hoisted<2u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base, rb, p, lane);
        else if (cnt == 3u) r4_moe_verify_gu_2r_hoisted<3u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base, rb, p, lane);
        else                r4_moe_verify_gu_2r_hoisted<4u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base, rb, p, lane);
        return;
    }

    for (uint b_off = 0u; b_off < cnt; ) {
        const uint rem = cnt - b_off;
        if (rem >= 8u)      { r4_moe_verify_gu_hoisted<8u>(x, sorted_s, gw0, gs0, uw0, us0, mid, base + b_off, rb, p, lane); r4_moe_verify_gu_hoisted<8u>(x, sorted_s, gw1, gs1, uw1, us1, mid, base + b_off, rb + 1u, p, lane); b_off += 8u; }
        else if (rem == 7u) { r4_moe_verify_gu_hoisted<7u>(x, sorted_s, gw0, gs0, uw0, us0, mid, base + b_off, rb, p, lane); r4_moe_verify_gu_hoisted<7u>(x, sorted_s, gw1, gs1, uw1, us1, mid, base + b_off, rb + 1u, p, lane); b_off += 7u; }
        else if (rem == 6u) { r4_moe_verify_gu_hoisted<6u>(x, sorted_s, gw0, gs0, uw0, us0, mid, base + b_off, rb, p, lane); r4_moe_verify_gu_hoisted<6u>(x, sorted_s, gw1, gs1, uw1, us1, mid, base + b_off, rb + 1u, p, lane); b_off += 6u; }
        else if (rem == 5u) { r4_moe_verify_gu_hoisted<5u>(x, sorted_s, gw0, gs0, uw0, us0, mid, base + b_off, rb, p, lane); r4_moe_verify_gu_hoisted<5u>(x, sorted_s, gw1, gs1, uw1, us1, mid, base + b_off, rb + 1u, p, lane); b_off += 5u; }
        else if (rem == 4u) { r4_moe_verify_gu_2r_hoisted<4u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, p, lane); b_off += 4u; }
        else if (rem == 3u) { r4_moe_verify_gu_2r_hoisted<3u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, p, lane); b_off += 3u; }
        else if (rem == 2u) { r4_moe_verify_gu_2r_hoisted<2u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, p, lane); b_off += 2u; }
        else                { r4_moe_verify_gu_2r_hoisted<1u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, p, lane); b_off += 1u; }
    }
}

kernel void moe_mxfp4_verify_down_r4(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeVerifyR4Params& p   [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, base = tile.y;
    const uint end = offsets[e + 1u];
    if (base >= end) return;
    const uint cnt = min(p.tile_m, end - base);
    const uint num_tiles = (p.N + 7u) >> 3;
    const uint rb = r4_stripe_bijection(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;

    const uint64_t kb = p.K >> 1, kg = p.K >> 5;
    const uint64_t base_r0 = (uint64_t)e * p.N + rb;
    const uint64_t base_r1 = base_r0 + 1ull;
    device const uchar* dw0 = w2 + base_r0 * kb, *ds0 = s2 + base_r0 * kg;
    device const uchar* dw1 = w2 + base_r1 * kb, *ds1 = s2 + base_r1 * kg;

    if (cnt <= 4u) {
        if (cnt == 1u)      r4_moe_verify_down_2r_hoisted<1u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base, rb, p, lane);
        else if (cnt == 2u) r4_moe_verify_down_2r_hoisted<2u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base, rb, p, lane);
        else if (cnt == 3u) r4_moe_verify_down_2r_hoisted<3u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base, rb, p, lane);
        else                r4_moe_verify_down_2r_hoisted<4u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base, rb, p, lane);
        return;
    }

    for (uint b_off = 0u; b_off < cnt; ) {
        const uint rem = cnt - b_off;
        if (rem >= 8u)      { r4_moe_verify_down_hoisted<8u>(mid, sorted_s, dw0, ds0, out, base + b_off, rb, p, lane); r4_moe_verify_down_hoisted<8u>(mid, sorted_s, dw1, ds1, out, base + b_off, rb + 1u, p, lane); b_off += 8u; }
        else if (rem == 7u) { r4_moe_verify_down_hoisted<7u>(mid, sorted_s, dw0, ds0, out, base + b_off, rb, p, lane); r4_moe_verify_down_hoisted<7u>(mid, sorted_s, dw1, ds1, out, base + b_off, rb + 1u, p, lane); b_off += 7u; }
        else if (rem == 6u) { r4_moe_verify_down_hoisted<6u>(mid, sorted_s, dw0, ds0, out, base + b_off, rb, p, lane); r4_moe_verify_down_hoisted<6u>(mid, sorted_s, dw1, ds1, out, base + b_off, rb + 1u, p, lane); b_off += 6u; }
        else if (rem == 5u) { r4_moe_verify_down_hoisted<5u>(mid, sorted_s, dw0, ds0, out, base + b_off, rb, p, lane); r4_moe_verify_down_hoisted<5u>(mid, sorted_s, dw1, ds1, out, base + b_off, rb + 1u, p, lane); b_off += 5u; }
        else if (rem == 4u) { r4_moe_verify_down_2r_hoisted<4u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, p, lane); b_off += 4u; }
        else if (rem == 3u) { r4_moe_verify_down_2r_hoisted<3u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, p, lane); b_off += 3u; }
        else if (rem == 2u) { r4_moe_verify_down_2r_hoisted<2u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, p, lane); b_off += 2u; }
        else                { r4_moe_verify_down_2r_hoisted<1u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, p, lane); b_off += 1u; }
    }
}

// ============================================================================
// 8. 8-SG BQ=64 BK=64 In-Place-Aliased NAX FlashAttention-2 for Full Layers
//    2x Q arithmetic intensity & HALF KV cache reads vs BQ=32 (16.8 KB TG mem!)
//    Grid = (64, ceil(B / 64)), TG = (256 = 8 SGs)
// ============================================================================
struct GqaPrefillFullR4Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t slot;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4
    uint32_t cache_cap; // max_ctx
    uint32_t is_swa;
    uint32_t window;
    uint32_t has_sink;
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    float scale;        // 1 / sqrt(192)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mimo_gqa_prefill_full_nax_r4(
    device bfloat* q_hm                  [[buffer(0)]], // [64, B, 192]
    device bfloat* k_cache               [[buffer(1)]], // [MAX_SLOTS, 4, max_ctx, 192]
    device bfloat* v_cache               [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 128]
    device bfloat* out                   [[buffer(3)]], // [B, 64, 128]
    constant GqaPrefillFullR4Params& p   [[buffer(4)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint qb0 = tgid.y * 64u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    const uint q_cnt = min(64u, p.B - qb0);
    const uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[64][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]);
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    if (tid < 64u) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    const uint q_pos_min = p.start_pos + qb0;
    const uint kv_end = q_pos_min + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 192u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride_k + (uint64_t)kvh * p.cache_cap * 192u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride_v + (uint64_t)kvh * p.cache_cap * 128u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(192, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(192, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 192, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint k0 = 0u;
    for (; k0 + 64u <= q_pos_min; k0 += 64u) {
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc2;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat rp0[8], rp1[8];
        uint local_changed = 0u;
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint rr = sg + ri * 8u;
            const float s0 = smS[rr][lane];
            const float s1 = smS[rr][lane + 32u];
            const float row_max = simd_max(max(s0, s1));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
            if (alpha != 1.0f) local_changed = 1u;
            const float p0 = exp2(s0 - m_new);
            const float p1 = exp2(s1 - m_new);
            const float p_sum = simd_sum(p0 + p1);
            rp0[ri] = (bfloat)p0;
            rp1[ri] = (bfloat)p1;
            if (lane == 0u) {
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + p_sum;
                sm_m[rr] = m_new;
            }
        }
        if (lane == 0u && local_changed) sm_any_rescale = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint rr = sg + ri * 8u;
            smP_base[rr * 64u + lane]       = rp0[ri];
            smP_base[rr * 64u + lane + 32u] = rp1[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        auto mV = tV.slice(0, (int32_t)k0);
        opPV.run(tP, mV, cO);
    }

    for (; k0 < kv_end; k0 += 64u) {
        const uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat rp0[8], rp1[8];
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint rr = sg + ri * 8u;
            const uint qpos = p.start_pos + qb0 + rr;
            const uint c0 = lane, c1 = lane + 32u;
            const bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            const bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            const float s0 = v0 ? smS[rr][c0] : -INFINITY;
            const float s1 = v1 ? smS[rr][c1] : -INFINITY;
            const float row_max = simd_max(max(s0, s1));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float p_sum = simd_sum(p0 + p1);
            rp0[ri] = (bfloat)p0;
            rp1[ri] = (bfloat)p1;
            if (lane == 0u) {
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + p_sum;
                sm_m[rr] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint rr = sg + ri * 8u;
            smP_base[rr * 64u + lane]       = rp0[ri];
            smP_base[rr * 64u + lane + 32u] = rp1[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        auto mV = tV.slice(0, (int32_t)k0);
        opPV.run(tP, mV, cO);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                const float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                out[((uint64_t)(qb0 + rr) * p.q_heads + h) * 128u + col] = (bfloat)(cO[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 9. Exact GPU Batched Candidate Extractor for T>0 (oMLX PR #6203 inspired, 0 extra RAM!)
//    Works on BOTH full vocab (DFlash on Rank 0) AND TP=2 vocab-sharded logits (each rank
//    uses global row_max[b] to filter its 76,288-token shard -> 150x less RDMA traffic!)
// ============================================================================
struct CandExtractParams {
    uint32_t B;
    uint32_t V;
    uint32_t chunks;
    uint32_t max_cands; // 256 per row
    uint32_t id_offset; // 0 for rank 0 / DFlash, VOCAB_LOCAL (76288) for rank 1
    float delta;        // 18.0f * temp
};

kernel void topk_cands_stage1_max(
    device const float* part_val  [[buffer(0)]], // [B, chunks]
    device float* row_max_out     [[buffer(1)]], // [B]
    device atomic_uint* counts    [[buffer(2)]], // [B]
    constant CandExtractParams& p [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    float mx = (tid < p.chunks) ? pv[tid] : -INFINITY;
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bm = (lane < 8u) ? sm[lane] : -INFINITY;
        bm = simd_max(bm);
        if (lane == 0u) {
            row_max_out[b] = bm;
            atomic_store_explicit(&counts[b], 0u, memory_order_relaxed);
        }
    }
}

kernel void topk_cands_stage2_filter(
    device const float* logits    [[buffer(0)]],
    device const float* row_max   [[buffer(1)]], // [B]
    device atomic_uint* counts    [[buffer(2)]], // [B]
    device int32_t* out_ids       [[buffer(3)]], // [B, max_cands]
    device float* out_vals        [[buffer(4)]], // [B, max_cands]
    constant CandExtractParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    const uint start = chunk * 1024u;
    const uint end = min(start + 1024u, p.V);
    const float thresh = row_max[b] - p.delta;
    device const float* row = logits + (uint64_t)b * p.V;

    threadgroup atomic_uint loc_cnt;
    threadgroup int32_t loc_ids[64];
    threadgroup float   loc_vals[64];
    threadgroup uint    g_base;
    if (tid == 0u) atomic_store_explicit(&loc_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v >= thresh) {
            const uint lp = atomic_fetch_add_explicit(&loc_cnt, 1u, memory_order_relaxed);
            if (lp < 64u) {
                loc_ids[lp] = (int32_t)(i + p.id_offset);
                loc_vals[lp] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = atomic_load_explicit(&loc_cnt, memory_order_relaxed);
    if (n == 0u) return;
    if (tid == 0u) {
        g_base = atomic_fetch_add_explicit(&counts[b], (n > 64u) ? (p.max_cands + 1u) : n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_copy = min(n, 64u);
    if (tid < n_copy) {
        const uint gp = g_base + tid;
        if (gp < p.max_cands) {
            const uint64_t base_out = (uint64_t)b * p.max_cands;
            out_ids[base_out + gp] = loc_ids[tid];
            out_vals[base_out + gp] = loc_vals[tid];
        }
    }
}

// ============================================================================
// 10. N-Outer, M-Inner Swizzled 64x128 4-SG BF16 NAX Prefill (o_proj turbo!)
//     Shares weight tiles across all M-tiles in SLC/L2 (up to 110 TFLOPS on M5 Ultra!)
//     Grid = (ceil(M/64), ceil(N/128), 1), TG = (128 = 4 SGs)
// ============================================================================
struct Bf16SwizR4Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual(aux)
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_swiz_64x128_r4(
    device bfloat* A              [[buffer(0)]],
    device bfloat* B              [[buffer(1)]],
    device const bfloat* aux      [[buffer(2)]],
    device void* C                [[buffer(3)]],
    constant Bf16SwizR4Params& p  [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint num_nx = (uint)((p.N + 127) >> 7);
    const int32_t m0 = (int32_t)tgid.x * 64;
    const int32_t n0 = (int32_t)r4_stripe_bijection(tgid.y, num_nx) * 128;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);

    const bool is_bf = (p.flags & 1u) != 0u;
    const bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                const uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (is_bf) {
                    if (add_r) v = (float)(bfloat)v + (float)aux[off];
                    ((device bfloat*)C)[off] = (bfloat)v;
                } else {
                    ((device float*)C)[off] = v;
                }
            }
        }
    }
}

// ============================================================================
// 11. Exact Softmax Top-2 Extraction (for Rank-0 DFlash 2-Branch Speculative Tree!)
// ============================================================================
struct ArgmaxTop2Params {
    uint32_t B;
    uint32_t V;
    uint32_t chunks;
};

inline void r4_update_top2(thread float& v1, thread int32_t& i1, thread float& v2, thread int32_t& i2,
                           float v, int32_t i) {
    if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = i; }
    else if (v > v2 && i != i1) { v2 = v; i2 = i; }
}

inline void r4_merge_softmax_top2(
    thread float& v1, thread int32_t& i1, thread float& v2, thread int32_t& i2, thread float& s1,
    float ov1, int32_t oi1, float ov2, int32_t oi2, float os1
) {
    if (ov1 > -INFINITY) {
        if (v1 == -INFINITY) {
            v1 = ov1; i1 = oi1; v2 = ov2; i2 = oi2; s1 = os1;
            return;
        }
        if (ov1 > v1) {
            s1 = os1 + s1 * exp2((v1 - ov1) * 1.44269504f);
        } else {
            s1 += os1 * exp2((ov1 - v1) * 1.44269504f);
        }
        r4_update_top2(v1, i1, v2, i2, ov1, oi1);
        if (ov2 > -INFINITY) r4_update_top2(v1, i1, v2, i2, ov2, oi2);
    }
}

kernel void argmax_top2_stage1_r4(
    device const float* logits   [[buffer(0)]],
    device float* part_val       [[buffer(1)]],
    device int32_t* part_idx     [[buffer(2)]],
    device float* part_val2      [[buffer(3)]],
    device int32_t* part_idx2    [[buffer(4)]],
    device float* part_sum       [[buffer(5)]],
    constant ArgmaxTop2Params& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u;
    uint end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, best_v2 = -INFINITY, sum_e = 0.0f;
    int32_t best_i = -1, best_i2 = -1;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        int32_t ii = (int32_t)i;
        if (v > best_v) {
            sum_e = (best_v == -INFINITY) ? 1.0f : (sum_e * exp2((best_v - v) * 1.44269504f) + 1.0f);
            best_v2 = best_v; best_i2 = best_i;
            best_v = v; best_i = ii;
        } else {
            sum_e += exp2((v - best_v) * 1.44269504f);
            if (v > best_v2) { best_v2 = v; best_i2 = ii; }
        }
    }
    threadgroup float sv[8], sv2[8], ss[8];
    threadgroup int32_t si[8], si2[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off), ov2 = simd_shuffle_down(best_v2, off);
        int32_t oi = simd_shuffle_down(best_i, off), oi2 = simd_shuffle_down(best_i2, off);
        float os = simd_shuffle_down(sum_e, off);
        r4_merge_softmax_top2(best_v, best_i, best_v2, best_i2, sum_e, ov, oi, ov2, oi2, os);
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = best_v2; si2[sg] = best_i2; ss[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v  = (lane < 8u) ? sv[lane]  : -INFINITY;
        best_i  = (lane < 8u) ? si[lane]  : -1;
        best_v2 = (lane < 8u) ? sv2[lane] : -INFINITY;
        best_i2 = (lane < 8u) ? si2[lane] : -1;
        sum_e   = (lane < 8u) ? ss[lane]  : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off), ov2 = simd_shuffle_down(best_v2, off);
            int32_t oi = simd_shuffle_down(best_i, off), oi2 = simd_shuffle_down(best_i2, off);
            float os = simd_shuffle_down(sum_e, off);
            r4_merge_softmax_top2(best_v, best_i, best_v2, best_i2, sum_e, ov, oi, ov2, oi2, os);
        }
        if (lane == 0u) {
            uint64_t idx = (uint64_t)b * p.chunks + chunk;
            part_val[idx]  = best_v;  part_idx[idx]  = best_i;
            part_val2[idx] = best_v2; part_idx2[idx] = best_i2;
            part_sum[idx]  = sum_e;
        }
    }
}

kernel void argmax_top2_stage2_r4(
    device const float* part_val    [[buffer(0)]],
    device const int32_t* part_idx  [[buffer(1)]],
    device const float* part_val2   [[buffer(2)]],
    device const int32_t* part_idx2 [[buffer(3)]],
    device const float* part_sum    [[buffer(4)]],
    device int32_t* out_tok         [[buffer(5)]],
    device float* out_prob          [[buffer(6)]],
    device int32_t* out_tok2        [[buffer(7)]],
    device float* out_prob2         [[buffer(8)]],
    constant ArgmaxTop2Params& p    [[buffer(9)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv  = part_val  + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* pv2 = part_val2 + (uint64_t)b * p.chunks;
    device const int32_t* pi2 = part_idx2 + (uint64_t)b * p.chunks;
    device const float* ps  = part_sum  + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, best_v2 = -INFINITY, sum_e = 0.0f;
    int32_t best_i = -1, best_i2 = -1;
    for (uint i = tid; i < p.chunks; i += 256u) {
        r4_merge_softmax_top2(best_v, best_i, best_v2, best_i2, sum_e, pv[i], pi[i], pv2[i], pi2[i], ps[i]);
    }
    threadgroup float sv[8], sv2[8], ss[8];
    threadgroup int32_t si[8], si2[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off), ov2 = simd_shuffle_down(best_v2, off);
        int32_t oi = simd_shuffle_down(best_i, off), oi2 = simd_shuffle_down(best_i2, off);
        float os = simd_shuffle_down(sum_e, off);
        r4_merge_softmax_top2(best_v, best_i, best_v2, best_i2, sum_e, ov, oi, ov2, oi2, os);
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = best_v2; si2[sg] = best_i2; ss[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v  = (lane < 8u) ? sv[lane]  : -INFINITY;
        best_i  = (lane < 8u) ? si[lane]  : -1;
        best_v2 = (lane < 8u) ? sv2[lane] : -INFINITY;
        best_i2 = (lane < 8u) ? si2[lane] : -1;
        sum_e   = (lane < 8u) ? ss[lane]  : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off), ov2 = simd_shuffle_down(best_v2, off);
            int32_t oi = simd_shuffle_down(best_i, off), oi2 = simd_shuffle_down(best_i2, off);
            float os = simd_shuffle_down(sum_e, off);
            r4_merge_softmax_top2(best_v, best_i, best_v2, best_i2, sum_e, ov, oi, ov2, oi2, os);
        }
        if (lane == 0u) {
            out_tok[b]   = (best_i >= 0) ? best_i : 0;
            out_prob[b]  = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            out_tok2[b]  = (best_i2 >= 0) ? best_i2 : 0;
            out_prob2[b] = (sum_e > 0.0f && best_v2 > -INFINITY) ? (exp2((best_v2 - best_v) * 1.44269504f) / sum_e) : 0.0f;
        }
    }
}
