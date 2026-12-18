#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX FP8/BF16/MXFP4 Prefill, Verify & FlashAttn
// ============================================================================

inline void dequant_mxfp4_16_to_bf16(uint2 w8, uchar scale_u8, threadgroup bfloat* dst) {
    float sc = ue8m0_to_float(scale_u8);
    uchar4 b0 = as_type<uchar4>(w8.x);
    uchar4 b1 = as_type<uchar4>(w8.y);
    float4 f0 = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc;
    float4 f1 = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc;
    float4 f2 = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc;
    float4 f3 = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc;
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(f0);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(f1);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(f2);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(f3);
}

inline void dequant_q4_16_to_bf16(uint2 w8, float sc, threadgroup bfloat* dst) {
    uchar4 b0 = as_type<uchar4>(w8.x);
    uchar4 b1 = as_type<uchar4>(w8.y);
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4((float4(b0 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4((float4(b0 >> 4u)   - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4((float4(b1 & 0x0Fu) - 8.0f) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4((float4(b1 >> 4u)   - 8.0f) * sc);
}

inline void dequant_fp8_16_to_bf16(uint4 w16, float sc, threadgroup bfloat* dst) {
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(fp8_unpack4(w16.x) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(fp8_unpack4(w16.y) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(fp8_unpack4(w16.z) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(fp8_unpack4(w16.w) * sc);
}

// --- 1. NAX Blockwise FP8 GEMM (64x64x32 = 8 KB TG for max M5 occupancy, scale_shift = 6 or 7!) ---
// Grid = (ceil(N/64), ceil(M/64), 1), TG = (128)
struct Fp8NaxParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;        // (K + 127) >> 7
    uint32_t scale_shift; // 7 (128-row) or 6 (64-row Full QKV)
    uint32_t flags;       // bit1: add(aux)
};

kernel void gemm_fp8_nax(
    device const bfloat* A   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* C         [[buffer(4)]],
    constant Fp8NaxParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(64u, p.M - m0);

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];

    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint s_row_off = (row_g >> p.scale_shift) * p.n_kb;
    uint64_t w_row_off = (uint64_t)row_g * p.K;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (m_cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cT = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < m_cnt) {
                    uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                dequant_fp8_16_to_bf16(*(device const uint4*)(W + w_row_off + k + c_off), S[s_row_off + (k >> 7)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    } else if (m_cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < m_cnt) {
                    uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) {
                dequant_fp8_16_to_bf16(*(device const uint4*)(W + w_row_off + k + c_off), S[s_row_off + (k >> 7)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) {
                dequant_fp8_16_to_bf16(*(device const uint4*)(W + w_row_off + k + c_off), S[s_row_off + (k >> 7)], &smW[r_idx][c_off]);
            } else {
                *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < m_cnt && col < p.N) {
                    uint64_t co = (uint64_t)(m0 + rr) * p.N + col;
                    float v = cT[i];
                    if (p.flags & 2u) v = (float)(bfloat)v + (float)aux[co];
                    C[co] = (bfloat)v;
                }
            }
        }
    }
}

// --- 2. NAX BF16 GEMM (adaptive 16x64 / 32x64 / 64x64) -> BF16 (optional residual add) or F32 ---
struct Bf16NaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: out_bf16, bit1: add_residual(aux)
};

template <int BM>
inline void gemm_bf16_nax_tile(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device uchar* C_raw,
    int32_t m0, int32_t n0, constant Bf16NaxParams& p
) {
    constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool add_r = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    uint64_t co = (uint64_t)row * p.N + col;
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
                int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) Cf[(uint64_t)row * p.N + col] = cT[i];
            }
        }
    }
}

kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device const bfloat* aux  [[buffer(2)]],
    device uchar* C_raw       [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    int32_t m_cnt = min(64, p.M - m0);
    if (m_cnt <= 16)      gemm_bf16_nax_tile<16>(A, B, aux, C_raw, m0, n0, p);
    else if (m_cnt <= 32) gemm_bf16_nax_tile<32>(A, B, aux, C_raw, m0, n0, p);
    else                  gemm_bf16_nax_tile<64>(A, B, aux, C_raw, m0, n0, p);
}

struct PairElemParams { uint32_t n; };

kernel void silu_pair_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 3u < p.n) {
        float4 g = float4(*(device const bfloat4*)(gate + i));
        float4 u = float4(*(device const bfloat4*)(up + i));
        *(device bfloat4*)(out + i) = bfloat4(float4(
            silu_f32(g.x) * u.x, silu_f32(g.y) * u.y, silu_f32(g.z) * u.z, silu_f32(g.w) * u.w
        ));
    } else if (i < p.n) {
        for (uint k = i; k < p.n; ++k) out[k] = (bfloat)(silu_f32((float)gate[k]) * (float)up[k]);
    }
}

// --- 3. GPU Bucketed MXFP4 MoE (256 experts, builds BOTH gu and down indirect args!) ---
struct MoeBucketBuildParams {
    uint32_t total_slots;   // B * 8
    uint32_t num_experts;   // 256
    uint32_t n_tiles_gu;    // 2048/64 = 32 (NAX) or 2048/8 = 256 (verify)
    uint32_t n_tiles_down;  // 4096/64 = 64 (NAX) or 4096/8 = 512 (verify)
    uint32_t tile_m;        // 64 (NAX) or 16 (verify)
};

kernel void moe_build_buckets(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]], // [257]
    device uint32_t* sorted_slots   [[buffer(2)]], // [B * 8]
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* indirect_gu    [[buffer(4)]], // [3]
    device uint32_t* indirect_down  [[buffer(5)]], // [3]
    constant MoeBucketBuildParams& p [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];

    for (uint e = tid; e < p.num_experts; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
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
        indirect_gu[0] = p.n_tiles_gu;     indirect_gu[1] = n_tiles;   indirect_gu[2] = 1u;
        indirect_down[0] = p.n_tiles_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        uint e = exp_ids[s];
        if (e < p.num_experts) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

// --- 3b. Fused Router TopK + Bucket Build (1 TG, B=2..16 -> kills 69 dispatches + 69 device barriers!) ---
struct RouterBucketsParams {
    uint32_t B;
    uint32_t E;
    uint32_t top_k;
    uint32_t n_tiles_gu;
    uint32_t n_tiles_down;
    uint32_t tile_m;
};

kernel void mimo_router_topk_and_buckets(
    device const float* logits        [[buffer(0)]],
    device const float* corr_bias     [[buffer(1)]],
    device uint32_t* out_ids          [[buffer(2)]],
    device float* out_weights         [[buffer(3)]],
    device uint32_t* offsets          [[buffer(4)]],
    device uint32_t* sorted_slots     [[buffer(5)]],
    device uint2* work_tiles          [[buffer(6)]],
    device uint32_t* indirect_gu      [[buffer(7)]],
    device uint32_t* indirect_down    [[buffer(8)]],
    constant RouterBucketsParams& p   [[buffer(9)]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    threadgroup float s_orig[512];
    threadgroup float s_bias[512];
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint top_id[8];
    threadgroup float top_w[8];

    uint e0 = tid;
    uint e1 = tid + 256u;
    if (e0 < p.E) { s_bias[e0] = corr_bias[e0]; atomic_store_explicit(&counts[e0], 0u, memory_order_relaxed); }
    if (e1 < p.E) { s_bias[e1] = corr_bias[e1]; atomic_store_explicit(&counts[e1], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < p.B; ++b) {
        float c0 = -INFINITY, c1 = -INFINITY;
        if (e0 < p.E) {
            float sc = sigmoid_f32(logits[(uint64_t)b * p.E + e0]);
            s_orig[e0] = sc;
            c0 = sc + s_bias[e0];
        }
        if (e1 < p.E) {
            float sc = sigmoid_f32(logits[(uint64_t)b * p.E + e1]);
            s_orig[e1] = sc;
            c1 = sc + s_bias[e1];
        }
        for (uint k = 0u; k < p.top_k; ++k) {
            float v = c0;
            uint id = e0;
            if (c1 > v || (c1 == v && e1 < id)) { v = c1; id = e1; }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0u) { sg_v[sg] = v; sg_i[sg] = id; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = sg_v[0]; uint bi = sg_i[0];
                for (uint s = 1u; s < 8u; ++s) {
                    if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) { bv = sg_v[s]; bi = sg_i[s]; }
                }
                top_id[k] = bi;
                top_w[k] = s_orig[bi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint chosen = top_id[k];
            if (e0 == chosen) c0 = -INFINITY;
            if (e1 == chosen) c1 = -INFINITY;
        }
        if (tid == 0u) {
            float wsum = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) wsum += top_w[k];
            float inv = 1.0f / (wsum + 1e-20f);
            for (uint k = 0u; k < p.top_k; ++k) {
                uint e = top_id[k];
                out_ids[(uint64_t)b * p.top_k + k] = e;
                out_weights[(uint64_t)b * p.top_k + k] = top_w[k] * inv;
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint run = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                for (uint base = 0u; base < c; base += p.tile_m) {
                    work_tiles[n_tiles++] = uint2(e, run + base);
                }
            }
            run += c;
        }
        offsets[p.E] = run;
        indirect_gu[0] = p.n_tiles_gu;     indirect_gu[1] = n_tiles;   indirect_gu[2] = 1u;
        indirect_down[0] = p.n_tiles_down; indirect_down[1] = n_tiles; indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        uint e = out_ids[s];
        if (e < p.E) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct MoeBucketNaxParams {
    uint32_t top_k;  // 8
    uint32_t N;      // 2048 (gu) or 4096 (down)
    uint32_t K;      // 4096 (gu) or 2048 (down)
    uint32_t tile_m; // 32 (gu/down prefill) or 16 (verify)
};

// Zero-spill compile-time unrolled fallback for small expert buckets (CNT = 1..3)
template <uint CNT, bool DIV_TOPK>
inline void moe_bucket_small_unrolled(
    device const bfloat* x, threadgroup const uint* sm_slot,
    device const uchar* w, device const uchar* s, device bfloat* out,
    uint64_t ew_base, uint64_t es_base, uint64_t kb, uint64_t kg,
    uint n0, constant MoeBucketNaxParams& p, uint sg, uint lane
) {
    uint row_start = n0 + sg * 16u;
    uint row_end = min(row_start + 16u, p.N);
    uint x_idx[CNT], out_slot[CNT];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < CNT; ++i) {
        out_slot[i] = sm_slot[i];
        x_idx[i] = DIV_TOPK ? (out_slot[i] / p.top_k) : out_slot[i];
    }
    for (uint r = row_start; r < row_end; ++r) {
        device const uchar* dw = w + ew_base + (uint64_t)r * kb;
        device const uchar* ds = s + es_base + (uint64_t)r * kg;
        float acc[CNT];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) acc[i] = 0.0f;
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint off = k >> 1, g = k >> 5;
            uint4 vdw = *(device const uint4*)(dw + off);
            float sc = ue8m0_to_float(ds[g]);
            uint ch[4] = {vdw.x, vdw.y, vdw.z, vdw.w};
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                uchar4 b = as_type<uchar4>(ch[c]);
                float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y])) * sc;
                float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w])) * sc;
                uint kc = k + c * 8u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < CNT; ++i) {
                    ulong2 xr = *(device const ulong2*)(x + (uint64_t)x_idx[i] * p.K + kc);
                    acc[i] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < CNT; ++i) {
            float o = simd_sum(acc[i]);
            if (lane == 0u) out[(uint64_t)out_slot[i] * p.N + r] = (bfloat)o;
        }
    }
}

// Split Gate/Up MXFP4 Bucketed NAX GEMM (K=64 tile = 16 KB TG, 1 uint4 = 1 MXFP4 block/thread, ZERO spill!)
// Grid.x = 2 * (N/64): first half writes w1->mid, second half writes w3->up_out; followed by silu_pair_bf16!
kernel void moe_mxfp4_bucket_gu_silu(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    device bfloat* up_out           [[buffer(9)]],
    constant MoeBucketNaxParams& p  [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(p.tile_m, end - base);
    uint half_tiles = (p.N + 63u) >> 6;
    bool is_up = (tgid.x >= half_tiles);
    uint n0 = (is_up ? (tgid.x - half_tiles) : tgid.x) * 64u;
    if (n0 >= p.N) return;

    device const uchar* w = is_up ? w3 : w1;
    device const uchar* s = is_up ? s3 : s1;
    device bfloat* out    = is_up ? up_out : mid;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 3u) {
        if (cnt == 1u)      moe_bucket_small_unrolled<1u, true>(x, sm_slot, w, s, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        else if (cnt == 2u) moe_bucket_small_unrolled<2u, true>(x, sm_slot, w, s, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        else                moe_bucket_small_unrolled<3u, true>(x, sm_slot, w, s, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        return;
    }

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1, c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = es_base + (uint64_t)row_g * kg;
    uint a_tok = (r_idx < cnt) ? (sm_slot[r_idx] / p.top_k) : 0u;
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cT = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(x + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(x + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w + row_w_off + ((k + c_off) >> 1)), s[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(x + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(x + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w + row_w_off + ((k + c_off) >> 1)), s[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < cnt) {
                uint64_t ao = (uint64_t)a_tok * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(x + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(x + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w + row_w_off + ((k + c_off) >> 1)), s[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

kernel void moe_mxfp4_bucket_down(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketNaxParams& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(p.tile_m, end - base);
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup uint sm_slot[64];
    if (tid < cnt) sm_slot[tid] = sorted_s[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t ew_base = (uint64_t)e * p.N * kb;
    uint64_t es_base = (uint64_t)e * p.N * kg;

    if (cnt <= 3u) {
        if (cnt == 1u)      moe_bucket_small_unrolled<1u, false>(mid, sm_slot, w2, s2, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        else if (cnt == 2u) moe_bucket_small_unrolled<2u, false>(mid, sm_slot, w2, s2, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        else                moe_bucket_small_unrolled<3u, false>(mid, sm_slot, w2, s2, out, ew_base, es_base, kb, kg, n0, p, sg, lane);
        return;
    }

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1, c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = ew_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = es_base + (uint64_t)row_g * kg;
    uint a_slot = (r_idx < cnt) ? sm_slot[r_idx] : 0u;
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (cnt <= 16u) {
        constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc16, execution_simdgroups<4>> op16;
        auto tA16 = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
        auto cT = op16.get_destination_cooperative_tensor<decltype(tA16), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 16u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op16.run(tA16, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < 32u) {
                if (r_idx < cnt) {
                    uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                    *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
                }
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (r_idx < cnt) {
                uint64_t ao = (uint64_t)a_slot * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(mid + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(mid + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off] = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
            if (valid_w) dequant_mxfp4_16_to_bf16(*(device const uint2*)(w2 + row_w_off + ((k + c_off) >> 1)), s2[row_s_off + (k >> 5)], &smW[r_idx][c_off]);
            else { *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull); *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
                if (rr < cnt && col < p.N) out[(uint64_t)sm_slot[rr] * p.N + col] = (bfloat)cT[i];
            }
        }
    }
}

// --- 4. Ultra-Low-Register 2-Row Bucketed MXFP4 Verify Kernels (B=2..8, zero spilling, 2x act reuse!) ---
template <uint NB>
inline void moe_verify_gu_2r(
    device const bfloat* x, device const uint32_t* sorted_s,
    device const uchar* gw0, device const uchar* gs0,
    device const uchar* gw1, device const uchar* gs1,
    device const uchar* uw0, device const uchar* us0,
    device const uchar* uw1, device const uchar* us1,
    device bfloat* mid, uint base, uint rb, bool has_r1,
    constant MoeBucketNaxParams& p, uint lane
) {
    float ag0[NB], ag1[NB], au0[NB], au1[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        ag0[i] = 0.0f; ag1[i] = 0.0f; au0[i] = 0.0f; au1[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vgw0 = *(device const uint4*)(gw0 + off), vgw1 = *(device const uint4*)(gw1 + off);
        uint4 vuw0 = *(device const uint4*)(uw0 + off), vuw1 = *(device const uint4*)(uw1 + off);
        float sg0 = ue8m0_to_float(gs0[g]), sg1 = ue8m0_to_float(gs1[g]);
        float su0 = ue8m0_to_float(us0[g]), su1 = ue8m0_to_float(us1[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = x + (uint64_t)(slots[i] / p.top_k) * p.K + k;
            float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.x,x0,x1); tg1+=fp4_dot8_f4(vgw1.x,x0,x1); tu0+=fp4_dot8_f4(vuw0.x,x0,x1); tu1+=fp4_dot8_f4(vuw1.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.y,x0,x1); tg1+=fp4_dot8_f4(vgw1.y,x0,x1); tu0+=fp4_dot8_f4(vuw0.y,x0,x1); tu1+=fp4_dot8_f4(vuw1.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.z,x0,x1); tg1+=fp4_dot8_f4(vgw1.z,x0,x1); tu0+=fp4_dot8_f4(vuw0.z,x0,x1); tu1+=fp4_dot8_f4(vuw1.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.w,x0,x1); tg1+=fp4_dot8_f4(vgw1.w,x0,x1); tu0+=fp4_dot8_f4(vuw0.w,x0,x1); tu1+=fp4_dot8_f4(vuw1.w,x0,x1); }
            ag0[i] = fma(tg0, sg0, ag0[i]); ag1[i] = fma(tg1, sg1, ag1[i]);
            au0[i] = fma(tu0, su0, au0[i]); au1[i] = fma(tu1, su1, au1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0 = (float)(bfloat)simd_sum(ag0[i]), ou0 = (float)(bfloat)simd_sum(au0[i]);
        float og1 = (float)(bfloat)simd_sum(ag1[i]), ou1 = (float)(bfloat)simd_sum(au1[i]);
        if (lane == 0u) {
            device bfloat* dst = mid + (uint64_t)slots[i] * p.N;
            dst[rb] = (bfloat)(silu_f32(og0) * ou0);
            if (has_r1) dst[rb + 1u] = (bfloat)(silu_f32(og1) * ou1);
        }
    }
}

template <uint NB>
inline void moe_verify_down_2r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw0, device const uchar* ds0,
    device const uchar* dw1, device const uchar* ds1,
    device bfloat* out, uint base, uint rb, bool has_r1,
    constant MoeBucketNaxParams& p, uint lane
) {
    float a0[NB], a1[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; slots[i] = sorted_s[base + i]; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(dw0 + off), vw1 = *(device const uint4*)(dw1 + off);
        float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid + (uint64_t)slots[i] * p.K + k;
            float t0 = 0.0f, t1 = 0.0f;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.x,x0,x1); t1+=fp4_dot8_f4(vw1.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.y,x0,x1); t1+=fp4_dot8_f4(vw1.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.z,x0,x1); t1+=fp4_dot8_f4(vw1.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.w,x0,x1); t1+=fp4_dot8_f4(vw1.w,x0,x1); }
            a0[i] = fma(t0, sc0, a0[i]);
            a1[i] = fma(t1, sc1, a1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[rb] = (bfloat)o0;
            if (has_r1) dst[rb + 1u] = (bfloat)o1;
        }
    }
}

template <uint NB>
inline void moe_verify_down_4r(
    device const bfloat* mid, device const uint32_t* sorted_s,
    device const uchar* dw0, device const uchar* ds0,
    device const uchar* dw1, device const uchar* ds1,
    device const uchar* dw2, device const uchar* ds2,
    device const uchar* dw3, device const uchar* ds3,
    device bfloat* out, uint base, uint rb,
    constant MoeBucketNaxParams& p, uint lane
) {
    float a0[NB], a1[NB], a2[NB], a3[NB];
    uint slots[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
        slots[i] = sorted_s[base + i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(dw0 + off), vw1 = *(device const uint4*)(dw1 + off);
        uint4 vw2 = *(device const uint4*)(dw2 + off), vw3 = *(device const uint4*)(dw3 + off);
        float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);
        float sc2 = ue8m0_to_float(ds2[g]), sc3 = ue8m0_to_float(ds3[g]);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = mid + (uint64_t)slots[i] * p.K + k;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            { ulong2 xr=*(device const ulong2*)(xp);     float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.x,x0,x1); t1+=fp4_dot8_f4(vw1.x,x0,x1); t2+=fp4_dot8_f4(vw2.x,x0,x1); t3+=fp4_dot8_f4(vw3.x,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.y,x0,x1); t1+=fp4_dot8_f4(vw1.y,x0,x1); t2+=fp4_dot8_f4(vw2.y,x0,x1); t3+=fp4_dot8_f4(vw3.y,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.z,x0,x1); t1+=fp4_dot8_f4(vw1.z,x0,x1); t2+=fp4_dot8_f4(vw2.z,x0,x1); t3+=fp4_dot8_f4(vw3.z,x0,x1); }
            { ulong2 xr=*(device const ulong2*)(xp+24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.w,x0,x1); t1+=fp4_dot8_f4(vw1.w,x0,x1); t2+=fp4_dot8_f4(vw2.w,x0,x1); t3+=fp4_dot8_f4(vw3.w,x0,x1); }
            a0[i] = fma(t0, sc0, a0[i]);
            a1[i] = fma(t1, sc1, a1[i]);
            a2[i] = fma(t2, sc2, a2[i]);
            a3[i] = fma(t3, sc3, a3[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]), o2 = simd_sum(a2[i]), o3 = simd_sum(a3[i]);
        if (lane == 0u) {
            device bfloat* dst = out + (uint64_t)slots[i] * p.N;
            dst[rb] = (bfloat)o0;
            if (rb + 1u < p.N) dst[rb + 1u] = (bfloat)o1;
            if (rb + 2u < p.N) dst[rb + 2u] = (bfloat)o2;
            if (rb + 3u < p.N) dst[rb + 3u] = (bfloat)o3;
        }
    }
}

kernel void moe_mxfp4_verify_gu_silu(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant MoeBucketNaxParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    bool has_r1 = (rb + 1u < p.N);
    uint r0 = rb, r1 = has_r1 ? (rb + 1u) : rb;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t base_r0 = ((uint64_t)e * p.N + r0), base_r1 = ((uint64_t)e * p.N + r1);
    device const uchar* gw0 = w1 + base_r0 * kb, *gw1 = w1 + base_r1 * kb;
    device const uchar* gs0 = s1 + base_r0 * kg, *gs1 = s1 + base_r1 * kg;
    device const uchar* uw0 = w3 + base_r0 * kb, *uw1 = w3 + base_r1 * kb;
    device const uchar* us0 = s3 + base_r0 * kg, *us1 = s3 + base_r1 * kg;

    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 2u) {
            moe_verify_gu_2r<2u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, has_r1, p, lane);
            b_off += 2u;
        } else {
            moe_verify_gu_2r<1u>(x, sorted_s, gw0, gs0, gw1, gs1, uw0, us0, uw1, us1, mid, base + b_off, rb, has_r1, p, lane);
            b_off += 1u;
        }
    }
}

kernel void moe_mxfp4_verify_down(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w2          [[buffer(4)]],
    device const uchar* s2          [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant MoeBucketNaxParams& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x, base = tile.y;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(16u, end - base);
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    bool has_r1 = (rb + 1u < p.N);
    uint r0 = rb, r1 = has_r1 ? (rb + 1u) : rb;

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* dw0 = w2 + ((uint64_t)e * p.N + r0) * kb, *dw1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* ds0 = s2 + ((uint64_t)e * p.N + r0) * kg, *ds1 = s2 + ((uint64_t)e * p.N + r1) * kg;

    for (uint b_off = 0u; b_off < cnt; ) {
        uint rem = cnt - b_off;
        if (rem >= 4u)      { moe_verify_down_2r<4u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, has_r1, p, lane); b_off += 4u; }
        else if (rem == 3u) { moe_verify_down_2r<3u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, has_r1, p, lane); b_off += 3u; }
        else if (rem == 2u) { moe_verify_down_2r<2u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, has_r1, p, lane); b_off += 2u; }
        else                { moe_verify_down_2r<1u>(mid, sorted_s, dw0, ds0, dw1, ds1, out, base + b_off, rb, has_r1, p, lane); b_off += 1u; }
    }
}

// --- 6. Metal 4 NAX Q8_0 GEMM & Fused Gate+Up+SiLU (for zero-loss ~2.2ms DFlash 5L + lm_head!) ---
// Q8_0 layout: W = [N, K] int8_t, S = [N, K/32] half (per-32 scale, <0.05% RMSE vs BF16!)
struct Q8NaxParams {
    uint32_t M;     // 1..16 (B=1..8)
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual(aux)
};

inline void dequant_q8_16_to_bf16(char4 q0, char4 q1, char4 q2, char4 q3, float sc, threadgroup bfloat* dst) {
    *(threadgroup bfloat4*)(dst + 0u)  = bfloat4(float4(q0) * sc);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4(float4(q1) * sc);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4(float4(q2) * sc);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4(float4(q3) * sc);
}

// Grid = (ceil(N/64), ceil(M/16)), TG = (128) (4 SGs, Metal 4 NAX 16x64x32!)
kernel void gemm_q8_nax(
    device const bfloat* A   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant Q8NaxParams& p  [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_tiles = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);

    threadgroup bfloat smA[16][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t w_off = (uint64_t)row_g * p.K;
    uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());
    auto cT = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 32u) {
        if (r_idx < 16u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
        }
        if (valid_w) {
            device const char* wp = W + w_off + k + c_off;
            float sc = (float)S[s_off + (k >> 5)];
            char4 q0 = *(device const char4*)(wp);
            char4 q1 = *(device const char4*)(wp + 4u);
            char4 q2 = *(device const char4*)(wp + 8u);
            char4 q3 = *(device const char4*)(wp + 12u);
            dequant_q8_16_to_bf16(q0, q1, q2, q3, sc, &smW[r_idx][c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool add_r = (p.flags & 2u) != 0u;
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

// Fused Q8_0 NAX Gate + Up + SiLU (shares smA across Wg & Wu in 1 pass!)
// Grid = (ceil(N/64), ceil(M/16)), TG = (128)
kernel void gemm_q8_gu_silu_nax(
    device const bfloat* A   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* C         [[buffer(5)]],
    constant Q8NaxParams& p  [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_tiles = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);

    threadgroup bfloat smA[16][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t w_off = (uint64_t)row_g * p.K;
    uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());
    auto cG = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    auto cU = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 32u) {
        if (r_idx < 16u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
        }
        if (valid_w) {
            device const char* wp = Wg + w_off + k + c_off;
            float sc = (float)Sg[s_off + (k >> 5)];
            dequant_q8_16_to_bf16(*(device const char4*)(wp), *(device const char4*)(wp + 4u),
                                  *(device const char4*)(wp + 8u), *(device const char4*)(wp + 12u), sc, &smW[r_idx][c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_idx][c_off] = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_w) {
            device const char* wp = Wu + w_off + k + c_off;
            float sc = (float)Su[s_off + (k >> 5)];
            dequant_q8_16_to_bf16(*(device const char4*)(wp), *(device const char4*)(wp + 4u),
                                  *(device const char4*)(wp + 8u), *(device const char4*)(wp + 12u), sc, &smW[r_idx][c_off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) {
                C[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)(silu_f32((float)(bfloat)cG[i]) * (float)(bfloat)cU[i]);
            }
        }
    }
}

// --- 6b. Metal 4 NAX Q4_0 GEMM & Fused Gate+Up+SiLU (16x64x32 = 5 KB TG for max M5 occupancy!) ---
// Grid = (ceil(N/64), ceil(M/16)), TG = (128)
kernel void gemm_q4_nax(
    device const bfloat* A   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]], // [N, K/2]
    device const half* S     [[buffer(2)]], // [N, K/32]
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant Q8NaxParams& p  [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_tiles = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);

    threadgroup bfloat smA[16][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t w_off = (uint64_t)row_g * (p.K >> 1);
    uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());
    auto cT = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < p.K; k += 32u) {
        if (r_idx < 16u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
        }
        if (valid_w) {
            dequant_q4_16_to_bf16(*(device const uint2*)(W + w_off + ((k + c_off) >> 1)), (float)S[s_off + (k >> 5)], &smW[r_idx][c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        bool add_r = (p.flags & 2u) != 0u;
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

kernel void gemm_q4_gu_silu_nax(
    device const bfloat* A   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* C         [[buffer(5)]],
    constant Q8NaxParams& p  [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_tiles = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_tiles) * 64u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint m_cnt = min(16u, p.M - m0);

    threadgroup bfloat smA[16][32];
    threadgroup bfloat smW[64][32];
    uint r_idx = tid >> 1;
    uint c_off = (tid & 1u) << 4;
    uint row_g = n0 + r_idx;
    bool valid_w = (row_g < p.N);
    uint64_t w_off = (uint64_t)row_g * (p.K >> 1);
    uint64_t s_off = (uint64_t)row_g * (p.K >> 5);

    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 16>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());
    auto cG = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    auto cU = op16.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    for (uint k = 0u; k < p.K; k += 32u) {
        if (r_idx < 16u) {
            if (r_idx < m_cnt) {
                uint64_t ao = (uint64_t)(m0 + r_idx) * p.K + k + c_off;
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = *(device const ulong2*)(A + ao);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = *(device const ulong2*)(A + ao + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r_idx][c_off]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r_idx][c_off + 8u] = ulong2(0ull);
            }
        }
        if (valid_w) {
            dequant_q4_16_to_bf16(*(device const uint2*)(Wg + w_off + ((k + c_off) >> 1)), (float)Sg[s_off + (k >> 5)], &smW[r_idx][c_off]);
        } else {
            *(threadgroup ulong2*)&smW[r_idx][c_off]      = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_idx][c_off + 8u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_w) {
            dequant_q4_16_to_bf16(*(device const uint2*)(Wu + w_off + ((k + c_off) >> 1)), (float)Su[s_off + (k >> 5)], &smW[r_idx][c_off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op16.run(tA, tW, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], rr = (uint)idx[1];
            if (rr < m_cnt && col < p.N) {
                C[(uint64_t)(m0 + rr) * p.N + col] = (bfloat)(silu_f32((float)(bfloat)cG[i]) * (float)(bfloat)cU[i]);
            }
        }
    }
}

// --- 7. Direct-Device-Tensor NAX FlashAttention-2 for Full Layers (BQ=32, BK=64, 12.4 KB TG mem, 0 spilling!) ---
// Q is head-major [64, B, 192]; K is head-major [slot, 4, max_ctx, 192]; V is [slot, 4, max_ctx, 128]
// Grid = (64, ceil(B / 32)), TG = (128) (4 simdgroups)
struct GqaPrefillParams {
    uint32_t B;
    uint32_t start_pos;
    uint32_t slot;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4 or 8
    uint32_t cache_cap; // max_ctx or 4096
    uint32_t is_swa;    // 0 or 1
    uint32_t window;    // 128
    uint32_t has_sink;  // 1 or 0
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    float scale;        // 1 / sqrt(192)
};

kernel void mimo_gqa_prefill_full_nax(
    device bfloat* q_hm            [[buffer(0)]], // [64, B, 192]
    device bfloat* k_cache         [[buffer(1)]], // [MAX_SLOTS, 4, max_ctx, 192]
    device bfloat* v_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 128]
    device bfloat* out             [[buffer(3)]], // [B, 64, 128]
    constant GqaPrefillParams& p   [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB  -> total 12.4 KB (< 16 KB: 2x occupancy + ZERO cO register spill!)
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    float sc2 = p.scale * LOG2E;

    uint q_pos_min = p.start_pos + qb0;
    uint kv_end = q_pos_min + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 192u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride_k + (uint64_t)kvh * p.cache_cap * 192u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride_v + (uint64_t)kvh * p.cache_cap * 128u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(192, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(192, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 192, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint k0 = 0u;
    // Fast unmasked interior loop: all 64 keys strictly causal, ONLY 2 barriers/iter (smS & smP disjoint!)
    for (; k0 + 64u <= q_pos_min; k0 += 64u) {
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc2;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_changed = 0u;
        for (uint rr = sg; rr < 32u; rr += 4u) {
            float s0 = smS[rr][lane];
            float s1 = smS[rr][lane + 32u];
            float row_max = simd_max(max(s0, s1));
            float m_old = sm_m[rr];
            float m_new = max(m_old, row_max);
            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
            if (alpha != 1.0f) local_changed = 1u;
            float p0 = exp2(s0 - m_new);
            float p1 = exp2(s1 - m_new);
            float p_sum = simd_sum(p0 + p1);
            smP[rr][lane]       = (bfloat)p0;
            smP[rr][lane + 32u] = (bfloat)p1;
            if (lane == 0u) {
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + p_sum;
                sm_m[rr] = m_new;
            }
        }
        if (lane == 0u && local_changed) sm_any_rescale = 1u;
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

    // Causal boundary tiles
    for (; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float row_max = simd_max(max(s0, s1));
            float m_old = sm_m[rr];
            float m_new = max(m_old, row_max);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            float p_sum = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0;
            smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) {
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + p_sum;
                sm_m[rr] = m_new;
            }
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
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                out[((uint64_t)(qb0 + rr) * p.q_heads + h) * 128u + col] = (bfloat)(cO[i] * inv_l);
            }
        }
    }
}

// --- 5. Register-Resident NAX FlashAttention-2 GQA Prefill (BQ=32, BK=32, HD=192, VD=128) ---
// Grid = (q_heads, ceil(B / 32)), TG = (128) (4 simdgroups)
kernel void mimo_gqa_prefill_nax(
    device const bfloat* q_in      [[buffer(0)]], // [B, 64, 192]
    device const bfloat* k_cache   [[buffer(1)]],
    device const bfloat* v_cache   [[buffer(2)]],
    device const float* sink_bias  [[buffer(3)]], // [64]
    device bfloat* out             [[buffer(4)]], // [B, 64, 128]
    constant GqaPrefillParams& p   [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup bfloat smQ[32][192]; // 12 KB
    threadgroup bfloat smKV[32][128]; // 8 KB (used as smK[32][64] = 4 KB, then smV[32][128] = 8 KB!)
    threadgroup float  smS[32][32];  // 4 KB
    threadgroup bfloat smP[32][32];  // 2 KB
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];

    constexpr float LOG2E = 1.4426950408889634f;
    float sc2 = p.scale * LOG2E;
    // Cooperative load Q[q_cnt, 192] * scale * LOG2E into smQ (32 * 192 = 6144 elems)
    for (uint idx = tid * 4u; idx < 32u * 192u; idx += 512u) {
        uint r = idx / 192u;
        uint c = idx - r * 192u;
        if (r < q_cnt) {
            float4 qv = float4(*(device const bfloat4*)(q_in + ((uint64_t)(qb0 + r) * p.q_heads + h) * 192u + c)) * sc2;
            *(threadgroup bfloat4*)(&smQ[r][c]) = bfloat4(qv);
        } else {
            *(threadgroup bfloat4*)(&smQ[r][c]) = bfloat4(float4(0.0f));
        }
    }
    if (tid < 32u) {
        sm_m[tid] = p.has_sink ? (sink_bias[h] * LOG2E) : -INFINITY;
        sm_l[tid] = p.has_sink ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_pos_min = p.start_pos + qb0;
    uint q_pos_max = p.start_pos + qb0 + q_cnt - 1u;
    uint kv_end = q_pos_max + 1u;
    uint kv_start = (p.is_swa && q_pos_min + 1u > p.window) ? (q_pos_min + 1u - p.window) : 0u;

    device const bfloat* kb = k_cache + (uint64_t)p.slot * p.slot_stride_k + (uint64_t)kvh * 192u;
    device const bfloat* vb = v_cache + (uint64_t)p.slot * p.slot_stride_v + (uint64_t)kvh * 128u;
    uint64_t k_step = (uint64_t)p.kv_heads * 192u;
    uint64_t v_step = (uint64_t)p.kv_heads * 128u;
    uint cap_mask = p.cache_cap - 1u;

    constexpr auto descQK = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto tQ_full = tensor<threadgroup bfloat, extents<int32_t, 192, 32>, tensor_inline>(&smQ[0][0], extents<int32_t, 192, 32>());
    threadgroup bfloat* smK_ptr = &smKV[0][0];
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smK_ptr, extents<int32_t, 64, 32>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());

    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint k0 = kv_start; k0 < kv_end; k0 += 32u) {
        uint k_cnt = min(32u, kv_end - k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ_full.slice(0, 0)), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        // 3 chunks of 64 dims along head_dim=192
        for (uint d0 = 0u; d0 < 192u; d0 += 64u) {
            for (uint idx = tid * 4u; idx < 32u * 64u; idx += 512u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                if (r < k_cnt) {
                    uint pos = k0 + r;
                    uint cpos = p.is_swa ? (pos & cap_mask) : pos;
                    *(threadgroup bfloat4*)(smK_ptr + r * 64u + c) = *(device const bfloat4*)(kb + (uint64_t)cpos * k_step + d0 + c);
                } else {
                    *(threadgroup bfloat4*)(smK_ptr + r * 64u + c) = bfloat4(float4(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQ_slice = tQ_full.slice((int32_t)d0, 0);
            opQK.run(tQ_slice, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 32 rows (4 SGs x 8 rows each, 32 lanes = 32 K cols!)
        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint kpos = k0 + lane;
            bool valid = (rr < q_cnt) && (lane < k_cnt) && (kpos <= qpos)
                      && (!p.is_swa || (kpos + p.window > qpos));
            float s = valid ? smS[rr][lane] : -INFINITY;
            float row_max = simd_max(s);
            float m_old = sm_m[rr];
            float m_new = max(m_old, row_max);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float p_val = valid ? exp2(s - m_new) : 0.0f;
            float p_sum = simd_sum(p_val);
            smP[rr][lane] = (bfloat)p_val;
            if (lane == 0u) {
                sm_alpha[rr] = alpha;
                sm_l[rr] = sm_l[rr] * alpha + p_sum;
                sm_m[rr] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[32, 128] into smKV
        for (uint idx = tid * 4u; idx < 32u * 128u; idx += 512u) {
            uint r = idx >> 7;
            uint c = idx & 127u;
            if (r < k_cnt) {
                uint pos = k0 + r;
                uint cpos = p.is_swa ? (pos & cap_mask) : pos;
                *(threadgroup bfloat4*)(&smKV[r][c]) = *(device const bfloat4*)(vb + (uint64_t)cpos * v_step + c);
            } else {
                *(threadgroup bfloat4*)(&smKV[r][c]) = bfloat4(float4(0.0f));
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                out[((uint64_t)(qb0 + rr) * p.q_heads + h) * 128u + col] = (bfloat)(cO[i] * inv_l);
            }
        }
    }
}
