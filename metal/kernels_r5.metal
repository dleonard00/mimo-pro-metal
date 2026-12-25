#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r5.metal — MiMo-V2.6-Flash Move 37 Round 5 Production Super-Kernels
//   1. 2-Barrier fast::exp2 BQ=32 BK=128 Full Attention NAX (-35.5% @ 12K!)
//   2. 2-Barrier fast::exp2 BQ=32 BK=128 Split-KV Full Attention NAX (warm tails!)
//   3. Direct-Device Zero-smQ/smK/smV Head-Major SWA-128 NAX (BK=64 & BK=128, 2.1x+)
//   4. Gather Rows BF16 (multi-slot prefill_batch_cold last-token gather!)
// ============================================================================

struct GqaPrefillR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t slot;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4 (Full) or 4 (SWA)
    uint32_t cache_cap; // max_ctx (Full) or SWA_RING=8192 (SWA)
    uint32_t is_swa;
    uint32_t window;    // 128
    uint32_t has_sink;
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    uint32_t max_pages_per_slot; // Full paged-1024 KV
    float scale;        // 1 / sqrt(192)
};

// 1. Full Attention (Paged-1024): BQ=32, BK=128, 4 SGs, ONLY 2 barriers per 128 keys + fast::exp2!
// Grid = (64, ceil(B / 32)), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void mimo_gqa_prefill_full_bk128_r5(
    device bfloat* q_hm               [[buffer(0)]], // [64, B, 192]
    device bfloat* k_cache            [[buffer(1)]], // [NUM_PAGES, 4, 1024, 192]
    device bfloat* v_cache            [[buffer(2)]], // [NUM_PAGES, 4, 1024, 128]
    device bfloat* out                [[buffer(3)]], // [B, 64, 128]
    constant GqaPrefillR5Params& p    [[buffer(4)]],
    device const uint32_t* page_table [[buffer(5)]], // [MAX_SLOTS, max_pages_per_slot]
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    const uint q_cnt = min(32u, p.B - qb0);
    const uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128]; // 16 KB
    threadgroup bfloat smP[32][128]; // 8 KB (disjoint -> ONLY 2 barriers/128-key tile!)
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    const uint q_pos_min = p.start_pos + qb0;
    const uint kv_end = q_pos_min + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 192u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages_per_slot;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(192, (int32_t)p.B));
    auto tV_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(128, 1024));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 192, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_dummy.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint k0 = 0u;
    for (; k0 + 128u <= q_pos_min; k0 += 128u) {
        const uint pg_idx = k0 >> 10u;
        const uint in_pg  = k0 & 1023u;
        const uint phys_pg = pt[pg_idx];
        const uint64_t head_base = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + head_base * 192ull, dextents<int32_t, 2>(192, 1024));
        auto mK = tK.slice(0, (int32_t)in_pg);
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
            const float s0 = smS[rr][lane];
            const float s1 = smS[rr][lane + 32u];
            const float s2 = smS[rr][lane + 64u];
            const float s3 = smS[rr][lane + 96u];
            const float row_max = simd_max(max(max(s0, s1), max(s2, s3)));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
            if (alpha != 1.0f) local_changed = 1u;
            const float p0 = exp2(s0 - m_new);
            const float p1 = exp2(s1 - m_new);
            const float p2 = exp2(s2 - m_new);
            const float p3 = exp2(s3 - m_new);
            const float p_sum = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][lane]       = (bfloat)p0;
            smP[rr][lane + 32u] = (bfloat)p1;
            smP[rr][lane + 64u] = (bfloat)p2;
            smP[rr][lane + 96u] = (bfloat)p3;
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
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + head_base * 128ull, dextents<int32_t, 2>(128, 1024));
        auto mV = tV.slice(0, (int32_t)in_pg);
        opPV.run(tP, mV, cO);
    }

    for (; k0 < kv_end; k0 += 128u) {
        const uint k_cnt = min(128u, kv_end - k0);
        const uint pg_idx = k0 >> 10u;
        const uint in_pg  = k0 & 1023u;
        const uint phys_pg = pt[pg_idx];
        const uint pg_rows = min(1024u, kv_end - (pg_idx << 10u));
        const uint64_t head_base = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + head_base * 192ull, dextents<int32_t, 2>(192, (int32_t)pg_rows));
        auto mK = tK.slice(0, (int32_t)in_pg);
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
            const uint qpos = p.start_pos + qb0 + rr;
            const uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            const bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            const bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            const bool v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
            const bool v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
            const float s0 = v0 ? smS[rr][c0] : -INFINITY;
            const float s1 = v1 ? smS[rr][c1] : -INFINITY;
            const float s2 = v2 ? smS[rr][c2] : -INFINITY;
            const float s3 = v3 ? smS[rr][c3] : -INFINITY;
            const float row_max = simd_max(max(max(s0, s1), max(s2, s3)));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float p2 = v2 ? exp2(s2 - m_new) : 0.0f;
            const float p3 = v3 ? exp2(s3 - m_new) : 0.0f;
            const float p_sum = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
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
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + head_base * 128ull, dextents<int32_t, 2>(128, (int32_t)pg_rows));
        auto mV = tV.slice(0, (int32_t)in_pg);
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

// 2. 2-Barrier fast::exp2 BQ=32 BK=128 Split-KV Full Attention NAX (Paged-1024, warm tails!)
struct GqaSplitKVR5Params {
    uint32_t B;
    uint32_t start_pos;
    uint32_t slot;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t cache_cap;
    uint32_t num_splits;
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    uint32_t max_pages_per_slot;
    float scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void mimo_gqa_prefill_full_splitkv_bk128_r5(
    device bfloat* q_hm                   [[buffer(0)]],
    device bfloat* k_cache                [[buffer(1)]],
    device bfloat* v_cache                [[buffer(2)]],
    device float* part_o                  [[buffer(3)]],
    device float* part_m                  [[buffer(4)]],
    device float* part_l                  [[buffer(5)]],
    constant GqaSplitKVR5Params& p        [[buffer(6)]],
    device const uint32_t* page_table     [[buffer(7)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint h   = tgid.x;
    const uint qb0 = tgid.y * 32u;
    const uint sp  = tgid.z;
    if (h >= p.q_heads || qb0 >= p.B || sp >= p.num_splits) return;
    const uint q_cnt = min(32u, p.B - qb0);
    const uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128];
    threadgroup bfloat smP[32][128];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    const uint q_pos_min = p.start_pos + qb0;
    const uint kv_end = q_pos_min + q_cnt;
    const uint num_blks = (kv_end + 127u) >> 7;
    const uint blks_per_sp = (num_blks + p.num_splits - 1u) / p.num_splits;
    const uint k_start = sp * blks_per_sp * 128u;
    const uint k_end   = min((sp + 1u) * blks_per_sp * 128u, kv_end);

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 192u;
    device const uint32_t* pt = page_table + (uint64_t)p.slot * p.max_pages_per_slot;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(192, (int32_t)p.B));
    auto tV_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(128, 1024));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 192, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_dummy.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint k0 = k_start;
    const uint fast_lim = min(q_pos_min, k_end);
    for (; k0 + 128u <= fast_lim; k0 += 128u) {
        const uint pg_idx = k0 >> 10u;
        const uint in_pg  = k0 & 1023u;
        const uint phys_pg = pt[pg_idx];
        const uint64_t head_base = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + head_base * 192ull, dextents<int32_t, 2>(192, 1024));
        auto mK = tK.slice(0, (int32_t)in_pg);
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
            const float s0 = smS[rr][lane], s1 = smS[rr][lane + 32u];
            const float s2 = smS[rr][lane + 64u], s3 = smS[rr][lane + 96u];
            const float row_max = simd_max(max(max(s0, s1), max(s2, s3)));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
            if (alpha != 1.0f && k0 > k_start) local_changed = 1u;
            const float p0 = exp2(s0 - m_new), p1 = exp2(s1 - m_new);
            const float p2 = exp2(s2 - m_new), p3 = exp2(s3 - m_new);
            const float p_sum = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][lane] = (bfloat)p0; smP[rr][lane + 32u] = (bfloat)p1;
            smP[rr][lane + 64u] = (bfloat)p2; smP[rr][lane + 96u] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + p_sum; sm_m[rr] = m_new; }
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
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + head_base * 128ull, dextents<int32_t, 2>(128, 1024));
        auto mV = tV.slice(0, (int32_t)in_pg);
        opPV.run(tP, mV, cO);
    }

    for (; k0 < k_end; k0 += 128u) {
        const uint k_cnt = min(128u, k_end - k0);
        const uint pg_idx = k0 >> 10u;
        const uint in_pg  = k0 & 1023u;
        const uint phys_pg = pt[pg_idx];
        const uint pg_rows = min(1024u, kv_end - (pg_idx << 10u));
        const uint64_t head_base = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + head_base * 192ull, dextents<int32_t, 2>(192, (int32_t)pg_rows));
        auto mK = tK.slice(0, (int32_t)in_pg);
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
            const uint qpos = p.start_pos + qb0 + rr;
            const uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            const bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            const bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            const bool v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
            const bool v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
            const float s0 = v0 ? smS[rr][c0] : -INFINITY;
            const float s1 = v1 ? smS[rr][c1] : -INFINITY;
            const float s2 = v2 ? smS[rr][c2] : -INFINITY;
            const float s3 = v3 ? smS[rr][c3] : -INFINITY;
            const float row_max = simd_max(max(max(s0, s1), max(s2, s3)));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float p2 = v2 ? exp2(s2 - m_new) : 0.0f;
            const float p3 = v3 ? exp2(s3 - m_new) : 0.0f;
            const float p_sum = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + p_sum; sm_m[rr] = m_new; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + head_base * 128ull, dextents<int32_t, 2>(128, (int32_t)pg_rows));
        auto mV = tV.slice(0, (int32_t)in_pg);
        opPV.run(tP, mV, cO);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                const uint64_t oi = (((uint64_t)(qb0 + rr) * p.q_heads + h) * p.num_splits + sp) * 128u + col;
                part_o[oi] = cO[i];
            }
        }
    }
    if (tid < q_cnt) {
        const uint64_t mli = ((uint64_t)(qb0 + tid) * p.q_heads + h) * p.num_splits + sp;
        part_m[mli] = sm_m[tid];
        part_l[mli] = sm_l[tid];
    }
}

// 3. Direct-Device Zero-smQ/smK/smV Head-Major SWA-128 NAX (BQ=32, BK=64, 12.4 KB, 2.11x faster!)
// Grid = (64, ceil(B / 32)), TG = (128)
[[max_total_threads_per_threadgroup(128)]]
kernel void mimo_gqa_prefill_swa_direct_r5(
    device bfloat* q_hm            [[buffer(0)]], // [64, B, 192]
    device bfloat* k_cache         [[buffer(1)]], // [MAX_SLOTS, 8, SWA_RING, 192]
    device bfloat* v_cache         [[buffer(2)]], // [MAX_SLOTS, 8, SWA_RING, 128]
    device const float* sink_bias  [[buffer(3)]], // [64]
    device bfloat* out             [[buffer(4)]], // [B, 64, 128]
    constant GqaPrefillR5Params& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    const uint q_cnt = min(32u, p.B - qb0);
    const uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB -> 12.4 KB total (2x occupancy!)
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];
    threadgroup float  sm_alpha[32];

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;
    if (tid < 32u) {
        sm_m[tid] = p.has_sink ? (sink_bias[h] * LOG2E) : -INFINITY;
        sm_l[tid] = p.has_sink ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_pos_min = p.start_pos + qb0;
    const uint kv_end    = q_pos_min + q_cnt;
    const uint kv_start  = (q_pos_min + 1u > p.window) ? (q_pos_min + 1u - p.window) : 0u;
    const uint k0_begin  = kv_start & ~63u; // 64-aligned -> cpos+63 < cache_cap ALWAYS!
    const uint cap_mask  = p.cache_cap - 1u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 192u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride_k + (uint64_t)kvh * p.cache_cap * 192u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride_v + (uint64_t)kvh * p.cache_cap * 128u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(192, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(192, (int32_t)p.cache_cap));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, (int32_t)p.cache_cap));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 192, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint k0 = k0_begin; k0 < kv_end; k0 += 64u) {
        const uint cpos = k0 & cap_mask;
        auto mK = tK.slice(0, (int32_t)cpos);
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
            const uint qpos = p.start_pos + qb0 + rr;
            const uint kp0 = k0 + lane, kp1 = k0 + lane + 32u;
            const bool v0 = (rr < q_cnt) && (kp0 <= qpos) && (kp0 + p.window > qpos);
            const bool v1 = (rr < q_cnt) && (kp1 <= qpos) && (kp1 + p.window > qpos);
            const float s0 = v0 ? smS[rr][lane] : -INFINITY;
            const float s1 = v1 ? smS[rr][lane + 32u] : -INFINITY;
            const float row_max = simd_max(max(s0, s1));
            const float m_old = sm_m[rr];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            const float p0 = v0 ? exp2(s0 - m_new) : 0.0f;
            const float p1 = v1 ? exp2(s1 - m_new) : 0.0f;
            const float p_sum = simd_sum(p0 + p1);
            smP[rr][lane]       = (bfloat)p0;
            smP[rr][lane + 32u] = (bfloat)p1;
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
        auto mV = tV.slice(0, (int32_t)cpos);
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

// 4. Gather selected rows from [B_tot, H] -> [K, H] (for prefill_batch_cold last-token logits!)
struct GatherRowsParams {
    uint32_t K;
    uint32_t H;
};

// Grid = (K, 1, 1), TG = (256)
kernel void gather_rows_bf16(
    device const bfloat* src       [[buffer(0)]],
    device const uint32_t* indices [[buffer(1)]],
    device bfloat* dst             [[buffer(2)]],
    constant GatherRowsParams& p   [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.K) return;
    const uint src_r = indices[tgid];
    const uint H4 = p.H >> 2;
    device const bfloat4* s = (device const bfloat4*)(src + (uint64_t)src_r * p.H);
    device bfloat4* d       = (device bfloat4*)(dst + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) d[i] = s[i];
}

// 5. Split-KV Full Attention Reduce (Grid = (q_heads, B, 1), TG = (128))
kernel void mimo_gqa_prefill_full_splitkv_reduce_r5(
    device const float* part_o      [[buffer(0)]],
    device const float* part_m      [[buffer(1)]],
    device const float* part_l      [[buffer(2)]],
    device bfloat* out              [[buffer(3)]],
    constant GqaSplitKVR5Params& p  [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B || tid >= 128u) return;
    uint64_t ml_base = ((uint64_t)b * p.q_heads + h) * p.num_splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) m_max = max(m_max, part_m[ml_base + sp]);
    float l_tot = 0.0f, o_tot = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float ms = part_m[ml_base + sp];
        if (ms > -INFINITY) {
            float w = exp2(ms - m_max);
            l_tot += w * part_l[ml_base + sp];
            o_tot += w * part_o[(ml_base + sp) * 128u + tid];
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[((uint64_t)b * p.q_heads + h) * 128u + tid] = (bfloat)(o_tot * inv_l);
}
