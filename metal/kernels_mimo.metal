#include "common.metal"

// ============================================================================
// 1. Utility & Normalization Kernels
// ============================================================================

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void first_touch_stripe(
    device ulong* buf              [[buffer(0)]],
    constant FirstTouchParams& p   [[buffer(1)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint stg = stripe_tile_id(tgid, p.num_tgs);
    uint page = stg * 256u + tid;
    if (page >= p.num_pages) return;
    uint64_t idx = (uint64_t)page * 2048ull;
    if (idx < p.num_u64) buf[idx] = 0ull;
}

struct EmbedParams {
    uint32_t B;
    uint32_t H;
};

// Gather embeddings [B, H] from embed_tokens [V, H]
// Grid = (B), TG = (256)
kernel void embed_gather_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint tok = (uint)tok_ids[b];
    device const bfloat4* src = (device const bfloat4*)(table + (uint64_t)tok * p.H);
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)b * p.H);
    uint H4 = p.H >> 2;
    for (uint i = tid; i < H4; i += 256u) dst[i] = src[i];
}

struct RmsNormParams {
    uint32_t B;
    uint32_t D;
    float eps;
};

// RMSNorm [B, D] BF16 -> BF16 (matches MiMoV2RMSNorm: weight * bf16(x * rsqrt(mean(x^2)+eps)))
// Grid = (B), TG = (256)
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const bfloat4* xb = (device const bfloat4*)(x + (uint64_t)b * p.D);
    device const bfloat4* wb = (device const bfloat4*)w;
    device bfloat4* yb = (device bfloat4*)(y + (uint64_t)b * p.D);
    uint D4 = p.D >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xb[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        bfloat4 n = bfloat4(float4(xb[i]) * inv);
        yb[i] = bfloat4(float4(n) * float4(wb[i]));
    }
}

struct VecAddParams {
    uint32_t count;
};

kernel void vec_add_bf16(
    device bfloat* dst       [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant VecAddParams& p [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint idx = gid * 4u;
    if (idx + 3u < p.count) {
        device bfloat4* d4 = (device bfloat4*)(dst + idx);
        device const bfloat4* s4 = (device const bfloat4*)(src + idx);
        *d4 = bfloat4(float4(*d4) + float4(*s4));
    } else if (idx < p.count) {
        for (uint i = idx; i < p.count; ++i) dst[i] = (bfloat)((float)dst[i] + (float)src[i]);
    }
}

// ============================================================================
// 2. FP8 Blockwise GEMV (B=1 and B=2..8, supports scale_shift = 6 or 7!)
// ============================================================================

struct Fp8GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t n_kb;        // K >> 7
    uint32_t scale_shift; // 7 for 128-row blocks, 6 for 64-row blocks (Full QKV)
    uint32_t flags;       // bit1: add residual aux
};

// Grid = (ceil(N/8), 1), TG = (64)
kernel void gemv_fp8_b1(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8GemvParams& p [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> p.scale_shift) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    device const uchar* w2 = W + (uint64_t)r2 * p.K;
    device const uchar* w3 = W + (uint64_t)r3 * p.K;

    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        ulong2 xu0 = *(device const ulong2*)(X + col);
        ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
        half4 x0 = half4(float4(as_type<bfloat4>(xu0.x))), x1 = half4(float4(as_type<bfloat4>(xu0.y)));
        half4 x2 = half4(float4(as_type<bfloat4>(xu1.x))), x3 = half4(float4(as_type<bfloat4>(xu1.y)));

        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        uint4 vw2 = *(device const uint4*)(w2 + col);
        uint4 vw3 = *(device const uint4*)(w3 + col);

        float d0 = (float)dot(fp8_unpack4_h(vw0.x), x0) + (float)dot(fp8_unpack4_h(vw0.y), x1)
                 + (float)dot(fp8_unpack4_h(vw0.z), x2) + (float)dot(fp8_unpack4_h(vw0.w), x3);
        float d1 = (float)dot(fp8_unpack4_h(vw1.x), x0) + (float)dot(fp8_unpack4_h(vw1.y), x1)
                 + (float)dot(fp8_unpack4_h(vw1.z), x2) + (float)dot(fp8_unpack4_h(vw1.w), x3);
        float d2 = (float)dot(fp8_unpack4_h(vw2.x), x0) + (float)dot(fp8_unpack4_h(vw2.y), x1)
                 + (float)dot(fp8_unpack4_h(vw2.z), x2) + (float)dot(fp8_unpack4_h(vw2.w), x3);
        float d3 = (float)dot(fp8_unpack4_h(vw3.x), x0) + (float)dot(fp8_unpack4_h(vw3.y), x1)
                 + (float)dot(fp8_unpack4_h(vw3.z), x2) + (float)dot(fp8_unpack4_h(vw3.w), x3);

        a0 = fma(d0, sc, a0);
        a1 = fma(d1, sc, a1);
        a2 = fma(d2, sc, a2);
        a3 = fma(d3, sc, a3);
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.flags & 2u) {
            o0 = (float)(bfloat)o0 + (float)aux[r0];
            o1 = (float)(bfloat)o1 + (float)aux[r1];
            o2 = (float)(bfloat)o2 + (float)aux[r2];
            o3 = (float)(bfloat)o3 + (float)aux[r3];
        }
        Y[r0] = (bfloat)o0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)o1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)o2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)o3;
    }
}

// Fused FP8 Gate + Up + SiLU for B=1 (Layer 0 Dense MLP & MTP MLP)
// Grid = (ceil(N/4), 1), TG = (64)
kernel void gemv_fp8_gate_up_silu_b1(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const float* Sg   [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const float* Su   [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Fp8GemvParams& p [[buffer(6)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint s_idx = (r0 >> p.scale_shift) * p.n_kb;
    device const float* sg_row = Sg + s_idx;
    device const float* su_row = Su + s_idx;
    device const uchar* wg0 = Wg + (uint64_t)r0 * p.K;
    device const uchar* wg1 = Wg + (uint64_t)r1 * p.K;
    device const uchar* wu0 = Wu + (uint64_t)r0 * p.K;
    device const uchar* wu1 = Wu + (uint64_t)r1 * p.K;

    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint si = (kb >> 7) + sub_blk;
        float scg = sg_row[si], scu = su_row[si];
        ulong2 xu0 = *(device const ulong2*)(X + col);
        ulong2 xu1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
        float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));

        uint4 vg0 = *(device const uint4*)(wg0 + col), vg1 = *(device const uint4*)(wg1 + col);
        uint4 vu0 = *(device const uint4*)(wu0 + col), vu1 = *(device const uint4*)(wu1 + col);

        float dg0 = dot(fp8_unpack4(vg0.x), x0) + dot(fp8_unpack4(vg0.y), x1)
                  + dot(fp8_unpack4(vg0.z), x2) + dot(fp8_unpack4(vg0.w), x3);
        float dg1 = dot(fp8_unpack4(vg1.x), x0) + dot(fp8_unpack4(vg1.y), x1)
                  + dot(fp8_unpack4(vg1.z), x2) + dot(fp8_unpack4(vg1.w), x3);
        float du0 = dot(fp8_unpack4(vu0.x), x0) + dot(fp8_unpack4(vu0.y), x1)
                  + dot(fp8_unpack4(vu0.z), x2) + dot(fp8_unpack4(vu0.w), x3);
        float du1 = dot(fp8_unpack4(vu1.x), x0) + dot(fp8_unpack4(vu1.y), x1)
                  + dot(fp8_unpack4(vu1.z), x2) + dot(fp8_unpack4(vu1.w), x3);

        ag0 = fma(dg0, scg, ag0); ag1 = fma(dg1, scg, ag1);
        au0 = fma(du0, scu, au0); au1 = fma(du1, scu, au1);
    }

    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        Y[r0] = (bfloat)(silu_f32(og0) * ou0);
        if (rb + 1u < p.N) Y[r1] = (bfloat)(silu_f32(og1) * ou1);
    }
}

template <uint NB>
inline void gemv_fp8_mb_unrolled(
    device const bfloat* X,
    device const uchar* w0, device const uchar* w1,
    device const float* s_row,
    device const bfloat* aux, device bfloat* Y,
    uint b0, uint r0, uint r1, uint rb,
    constant Fp8GemvParams& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        float sc = s_row[(kb >> 7) + sub_blk];
        uint4 vw0 = *(device const uint4*)(w0 + col);
        uint4 vw1 = *(device const uint4*)(w1 + col);
        float4 f0a = float4(fp8_unpack4_h(vw0.x)), f0b = float4(fp8_unpack4_h(vw0.y));
        float4 f0c = float4(fp8_unpack4_h(vw0.z)), f0d = float4(fp8_unpack4_h(vw0.w));
        float4 f1a = float4(fp8_unpack4_h(vw1.x)), f1b = float4(fp8_unpack4_h(vw1.y));
        float4 f1c = float4(fp8_unpack4_h(vw1.z)), f1d = float4(fp8_unpack4_h(vw1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x)), x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x)), x3 = float4(as_type<bfloat4>(xu1.y));
            float d0 = dot(f0a, x0) + dot(f0b, x1) + dot(f0c, x2) + dot(f0d, x3);
            float d1 = dot(f1a, x0) + dot(f1b, x1) + dot(f1c, x2) + dot(f1d, x3);
            a0[i] = fma(d0, sc, a0[i]);
            a1[i] = fma(d1, sc, a1[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t row_off = (uint64_t)(b0 + i) * p.N;
            if (p.flags & 2u) {
                o0 = (float)(bfloat)o0 + (float)aux[row_off + r0];
                o1 = (float)(bfloat)o1 + (float)aux[row_off + r1];
            }
            Y[row_off + r0] = (bfloat)o0;
            if (rb + 1u < p.N) Y[row_off + r1] = (bfloat)o1;
        }
    }
}

// Grid = (ceil(N/8), ceil(B/4)), TG = (128) — register-isolated B<=4 fast path!
kernel void gemv_fp8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> p.scale_shift) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_fp8_mb_unrolled<1u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_fp8_mb_unrolled<2u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_fp8_mb_unrolled<3u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_fp8_mb_unrolled<4u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
    }
}

// Grid = (ceil(N/8), ceil(B/8)), TG = (128) — register-isolated B=5..8 path!
kernel void gemv_fp8_mb_hi(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const float* S    [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device bfloat* Y         [[buffer(4)]],
    constant Fp8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const float* s_row = S + (uint64_t)(r0 >> p.scale_shift) * p.n_kb;
    device const uchar* w0 = W + (uint64_t)r0 * p.K;
    device const uchar* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 5u: gemv_fp8_mb_unrolled<5u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_fp8_mb_unrolled<6u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_fp8_mb_unrolled<7u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_fp8_mb_unrolled<8u>(X, w0, w1, s_row, aux, Y, b0, r0, r1, rb, p, lane); break;
    }
}

template <uint NB>
inline void gemv_fp8_gu_silu_unrolled(
    device const bfloat* X,
    device const uchar* wg0, device const uchar* wg1, device const float* sg_row,
    device const uchar* wu0, device const uchar* wu1, device const float* su_row,
    device bfloat* Y, uint b0, uint r0, uint r1, uint rb,
    constant Fp8GemvParams& p, uint lane
) {
    uint sub_blk = lane >> 3;
    uint l_col = (sub_blk << 7) + ((lane & 7u) << 4);
    float g0[NB], g1[NB], u0[NB], u1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { g0[i]=0; g1[i]=0; u0[i]=0; u1[i]=0; }
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint si = (kb >> 7) + sub_blk;
        float scg = sg_row[si], scu = su_row[si];
        uint4 vg0 = *(device const uint4*)(wg0 + col), vg1 = *(device const uint4*)(wg1 + col);
        uint4 vu0 = *(device const uint4*)(wu0 + col), vu1 = *(device const uint4*)(wu1 + col);
        float4 fg0a=fp8_unpack4(vg0.x)*scg, fg0b=fp8_unpack4(vg0.y)*scg, fg0c=fp8_unpack4(vg0.z)*scg, fg0d=fp8_unpack4(vg0.w)*scg;
        float4 fg1a=fp8_unpack4(vg1.x)*scg, fg1b=fp8_unpack4(vg1.y)*scg, fg1c=fp8_unpack4(vg1.z)*scg, fg1d=fp8_unpack4(vg1.w)*scg;
        float4 fu0a=fp8_unpack4(vu0.x)*scu, fu0b=fp8_unpack4(vu0.y)*scu, fu0c=fp8_unpack4(vu0.z)*scu, fu0d=fp8_unpack4(vu0.w)*scu;
        float4 fu1a=fp8_unpack4(vu1.x)*scu, fu1b=fp8_unpack4(vu1.y)*scu, fu1c=fp8_unpack4(vu1.z)*scu, fu1d=fp8_unpack4(vu1.w)*scu;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp), xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0=float4(as_type<bfloat4>(xu0.x)), x1=float4(as_type<bfloat4>(xu0.y));
            float4 x2=float4(as_type<bfloat4>(xu1.x)), x3=float4(as_type<bfloat4>(xu1.y));
            g0[i] += dot(fg0a,x0)+dot(fg0b,x1)+dot(fg0c,x2)+dot(fg0d,x3);
            g1[i] += dot(fg1a,x0)+dot(fg1b,x1)+dot(fg1c,x2)+dot(fg1d,x3);
            u0[i] += dot(fu0a,x0)+dot(fu0b,x1)+dot(fu0c,x2)+dot(fu0d,x3);
            u1[i] += dot(fu1a,x0)+dot(fu1b,x1)+dot(fu1c,x2)+dot(fu1d,x3);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0=(float)(bfloat)simd_sum(g0[i]), og1=(float)(bfloat)simd_sum(g1[i]);
        float ou0=(float)(bfloat)simd_sum(u0[i]), ou1=(float)(bfloat)simd_sum(u1[i]);
        if (lane == 0u) {
            device bfloat* yb = Y + (uint64_t)(b0 + i) * p.N;
            yb[r0] = (bfloat)(silu_f32(og0) * ou0);
            if (rb + 1u < p.N) yb[r1] = (bfloat)(silu_f32(og1) * ou1);
        }
    }
}

kernel void gemv_fp8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const float* Sg   [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const float* Su   [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Fp8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint s_idx = (r0 >> p.scale_shift) * p.n_kb;
    device const float* sg_row = Sg + s_idx;
    device const float* su_row = Su + s_idx;
    device const uchar* wg0 = Wg + (uint64_t)r0 * p.K, *wg1 = Wg + (uint64_t)r1 * p.K;
    device const uchar* wu0 = Wu + (uint64_t)r0 * p.K, *wu1 = Wu + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_fp8_gu_silu_unrolled<1u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_fp8_gu_silu_unrolled<2u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_fp8_gu_silu_unrolled<3u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_fp8_gu_silu_unrolled<4u>(X, wg0, wg1, sg_row, wu0, wu1, su_row, Y, b0, r0, r1, rb, p, lane); break;
    }
}

// ============================================================================
// 3. BF16 GEMV (o_proj, router, lm_head, DFlash layers; optional residual add!)
// ============================================================================

struct Bf16GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual_aux (when out_is_bf16)
};

// Grid = (ceil(N/8), 1), TG = (64)
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device uchar* Y_raw      [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vx = *(device const ulong2*)(X + k);
        float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
        ulong2 vw0 = *(device const ulong2*)(w0 + k);
        ulong2 vw1 = *(device const ulong2*)(w1 + k);
        ulong2 vw2 = *(device const ulong2*)(w2 + k);
        ulong2 vw3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(vw0.x)), xa) + dot(float4(as_type<bfloat4>(vw0.y)), xb);
        a1 += dot(float4(as_type<bfloat4>(vw1.x)), xa) + dot(float4(as_type<bfloat4>(vw1.y)), xb);
        a2 += dot(float4(as_type<bfloat4>(vw2.x)), xa) + dot(float4(as_type<bfloat4>(vw2.y)), xb);
        a3 += dot(float4(as_type<bfloat4>(vw3.x)), xa) + dot(float4(as_type<bfloat4>(vw3.y)), xb);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.flags & 1u) {
            if (p.flags & 2u) {
                o0 = (float)(bfloat)o0 + (float)aux[r0];
                o1 = (float)(bfloat)o1 + (float)aux[r1];
                o2 = (float)(bfloat)o2 + (float)aux[r2];
                o3 = (float)(bfloat)o3 + (float)aux[r3];
            }
            device bfloat* yb = (device bfloat*)Y_raw;
            yb[r0] = (bfloat)o0;
            if (rb + 1u < p.N) yb[r1] = (bfloat)o1;
            if (rb + 2u < p.N) yb[r2] = (bfloat)o2;
            if (rb + 3u < p.N) yb[r3] = (bfloat)o3;
        } else {
            device float* yf = (device float*)Y_raw;
            yf[r0] = o0;
            if (rb + 1u < p.N) yf[r1] = o1;
            if (rb + 2u < p.N) yf[r2] = o2;
            if (rb + 3u < p.N) yf[r3] = o3;
        }
    }
}

template <uint NB>
inline void gemv_bf16_mb_unrolled(
    device const bfloat* X,
    device const bfloat* w0, device const bfloat* w1,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r0, uint r1, uint rb,
    constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vw0 = *(device const ulong2*)(w0 + k);
        ulong2 vw1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(vw0.x)), f0b = float4(as_type<bfloat4>(vw0.y));
        float4 f1a = float4(as_type<bfloat4>(vw1.x)), f1b = float4(as_type<bfloat4>(vw1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 vx = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
            a0[i] += dot(f0a, xa) + dot(f0b, xb);
            a1[i] += dot(f1a, xa) + dot(f1b, xb);
        }
    }
    bool out_bf16 = (p.flags & 1u) != 0u;
    bool add_res  = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v0 = simd_sum(a0[i]), v1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (out_bf16) {
                if (add_res) {
                    v0 = (float)(bfloat)v0 + (float)aux[ro + r0];
                    v1 = (float)(bfloat)v1 + (float)aux[ro + r1];
                }
                device bfloat* yb = (device bfloat*)Y_raw + ro;
                yb[r0] = (bfloat)v0;
                if (rb + 1u < p.N) yb[r1] = (bfloat)v1;
            } else {
                device float* yf = (device float*)Y_raw + ro;
                yf[r0] = v0;
                if (rb + 1u < p.N) yf[r1] = v1;
            }
        }
    }
}

// Grid = (ceil(N/4), ceil(B/4)), TG = (64) — register-isolated B<=4 fast path!
kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device uchar* Y_raw      [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_unrolled<1u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_mb_unrolled<2u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_mb_unrolled<3u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_mb_unrolled<4u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// Grid = (ceil(N/4), ceil(B/8)), TG = (64) — register-isolated B=5..8 path!
kernel void gemv_bf16_mb_hi(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device uchar* Y_raw      [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 5u: gemv_bf16_mb_unrolled<5u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_bf16_mb_unrolled<6u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_bf16_mb_unrolled<7u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_mb_unrolled<8u>(X, w0, w1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// Fused BF16 Gate + Up + SiLU for DFlash MLP (B <= 8)
template <uint NB>
inline void gemv_bf16_gu_silu_unrolled(
    device const bfloat* X,
    device const bfloat* wg0, device const bfloat* wg1,
    device const bfloat* wu0, device const bfloat* wu1,
    device bfloat* Y, uint b0, uint r0, uint r1, uint rb,
    constant Bf16GemvParams& p, uint lane
) {
    float g0[NB], g1[NB], u0[NB], u1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { g0[i]=0; g1[i]=0; u0[i]=0; u1[i]=0; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vg0 = *(device const ulong2*)(wg0 + k), vg1 = *(device const ulong2*)(wg1 + k);
        ulong2 vu0 = *(device const ulong2*)(wu0 + k), vu1 = *(device const ulong2*)(wu1 + k);
        float4 fg0a=float4(as_type<bfloat4>(vg0.x)), fg0b=float4(as_type<bfloat4>(vg0.y));
        float4 fg1a=float4(as_type<bfloat4>(vg1.x)), fg1b=float4(as_type<bfloat4>(vg1.y));
        float4 fu0a=float4(as_type<bfloat4>(vu0.x)), fu0b=float4(as_type<bfloat4>(vu0.y));
        float4 fu1a=float4(as_type<bfloat4>(vu1.x)), fu1b=float4(as_type<bfloat4>(vu1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 vx = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
            g0[i] += dot(fg0a, xa) + dot(fg0b, xb);
            g1[i] += dot(fg1a, xa) + dot(fg1b, xb);
            u0[i] += dot(fu0a, xa) + dot(fu0b, xb);
            u1[i] += dot(fu1a, xa) + dot(fu1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og0=(float)(bfloat)simd_sum(g0[i]), og1=(float)(bfloat)simd_sum(g1[i]);
        float ou0=(float)(bfloat)simd_sum(u0[i]), ou1=(float)(bfloat)simd_sum(u1[i]);
        if (lane == 0u) {
            device bfloat* yb = Y + (uint64_t)(b0 + i) * p.N;
            yb[r0] = (bfloat)(silu_f32(og0) * ou0);
            if (rb + 1u < p.N) yb[r1] = (bfloat)(silu_f32(og1) * ou1);
        }
    }
}

kernel void gemv_bf16_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* Wg  [[buffer(1)]],
    device const bfloat* Wu  [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* wg0 = Wg + (uint64_t)r0 * p.K, *wg1 = Wg + (uint64_t)r1 * p.K;
    device const bfloat* wu0 = Wu + (uint64_t)r0 * p.K, *wu1 = Wu + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_gu_silu_unrolled<1u>(X, wg0, wg1, wu0, wu1, Y, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_bf16_gu_silu_unrolled<2u>(X, wg0, wg1, wu0, wu1, Y, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_bf16_gu_silu_unrolled<3u>(X, wg0, wg1, wu0, wu1, Y, b0, r0, r1, rb, p, lane); break;
        default: gemv_bf16_gu_silu_unrolled<4u>(X, wg0, wg1, wu0, wu1, Y, b0, r0, r1, rb, p, lane); break;
    }
}

// ============================================================================
// 3b. Barrier-Free Zero-LUT Split-Nibble half4 Q4_0 Batched GEMV (B=1..16 1-pass!)
// ============================================================================

struct Q4GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual_aux
};

template <uint NB>
inline void gemv_q4_mb_1r(
    device const bfloat* X,
    device const uchar* w, device const half* s,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r, constant Q4GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    // 2 lanes per 32-elem Q4_0 block (each lane reads 8 contiguous bytes = 16 split-nibble weights!)
    uint sub_blk = lane >> 1;
    uint sub_off = (lane & 1u) << 4;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + (sub_blk << 5) + sub_off;
        float sc = (float)s[(kb >> 5) + sub_blk];
        uint2 vw = *(device const uint2*)(w + (col >> 1));
        uchar4 b0u = as_type<uchar4>(vw.x);
        uchar4 b1u = as_type<uchar4>(vw.y);
        half4 w0 = half4(b0u & 0x0Fu) - 8.0h;
        half4 w1 = half4(b0u >> 4u)   - 8.0h;
        half4 w2 = half4(b1u & 0x0Fu) - 8.0h;
        half4 w3 = half4(b1u >> 4u)   - 8.0h;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            float d = (float)dot(w0, half4(float4(as_type<bfloat4>(xu0.x))))
                    + (float)dot(w1, half4(float4(as_type<bfloat4>(xu0.y))))
                    + (float)dot(w2, half4(float4(as_type<bfloat4>(xu1.x))))
                    + (float)dot(w3, half4(float4(as_type<bfloat4>(xu1.y))));
            a[i] = fma(d, sc, a[i]);
        }
    }
    bool out_bf16 = (p.flags & 1u) != 0u;
    bool add_res  = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (out_bf16) {
                if (add_res) v = (float)(bfloat)v + (float)aux[ro + r];
                ((device bfloat*)Y_raw)[ro + r] = (bfloat)v;
            } else {
                ((device float*)Y_raw)[ro + r] = v;
            }
        }
    }
}

template <uint NB>
inline void gemv_q4_mb_2r(
    device const bfloat* X,
    device const uchar* w0p, device const half* s0p,
    device const uchar* w1p, device const half* s1p,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r0, uint r1, uint rb, constant Q4GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    uint sub_blk = lane >> 1;
    uint sub_off = (lane & 1u) << 4;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + (sub_blk << 5) + sub_off;
        uint gi = (kb >> 5) + sub_blk;
        float sc0 = (float)s0p[gi], sc1 = (float)s1p[gi];
        uint2 vw0 = *(device const uint2*)(w0p + (col >> 1));
        uint2 vw1 = *(device const uint2*)(w1p + (col >> 1));
        uchar4 b0a = as_type<uchar4>(vw0.x), b0b = as_type<uchar4>(vw0.y);
        uchar4 b1a = as_type<uchar4>(vw1.x), b1b = as_type<uchar4>(vw1.y);
        half4 w00 = half4(b0a & 0x0Fu) - 8.0h, w01 = half4(b0a >> 4u) - 8.0h;
        half4 w02 = half4(b0b & 0x0Fu) - 8.0h, w03 = half4(b0b >> 4u) - 8.0h;
        half4 w10 = half4(b1a & 0x0Fu) - 8.0h, w11 = half4(b1a >> 4u) - 8.0h;
        half4 w12 = half4(b1b & 0x0Fu) - 8.0h, w13 = half4(b1b >> 4u) - 8.0h;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            half4 x0 = half4(float4(as_type<bfloat4>(xu0.x)));
            half4 x1 = half4(float4(as_type<bfloat4>(xu0.y)));
            half4 x2 = half4(float4(as_type<bfloat4>(xu1.x)));
            half4 x3 = half4(float4(as_type<bfloat4>(xu1.y)));
            float d0 = (float)dot(w00, x0) + (float)dot(w01, x1) + (float)dot(w02, x2) + (float)dot(w03, x3);
            float d1 = (float)dot(w10, x0) + (float)dot(w11, x1) + (float)dot(w12, x2) + (float)dot(w13, x3);
            a0[i] = fma(d0, sc0, a0[i]);
            a1[i] = fma(d1, sc1, a1[i]);
        }
    }
    bool out_bf16 = (p.flags & 1u) != 0u;
    bool add_res  = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v0 = simd_sum(a0[i]), v1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (out_bf16) {
                if (add_res) {
                    v0 = (float)(bfloat)v0 + (float)aux[ro + r0];
                    v1 = (float)(bfloat)v1 + (float)aux[ro + r1];
                }
                ((device bfloat*)Y_raw)[ro + r0] = (bfloat)v0;
                if (rb + 1u < p.N) ((device bfloat*)Y_raw)[ro + r1] = (bfloat)v1;
            } else {
                ((device float*)Y_raw)[ro + r0] = v0;
                if (rb + 1u < p.N) ((device float*)Y_raw)[ro + r1] = v1;
            }
        }
    }
}

// Grid = (ceil(N/8), ceil(B/8)), TG = (128) (4 SGs x 2 rows = 8 rows/TG, 2x X reuse, 0 barriers!)
kernel void gemv_q4_mb_2r_k(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* Y_raw      [[buffer(4)]],
    constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* w0 = W + (uint64_t)r0 * kb, *w1 = W + (uint64_t)r1 * kb;
    device const half*  s0 = S + (uint64_t)r0 * kg, *s1 = S + (uint64_t)r1 * kg;
    switch (nb) {
        case 1u: gemv_q4_mb_2r<1u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 2u: gemv_q4_mb_2r<2u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 3u: gemv_q4_mb_2r<3u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 4u: gemv_q4_mb_2r<4u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 5u: gemv_q4_mb_2r<5u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 6u: gemv_q4_mb_2r<6u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        case 7u: gemv_q4_mb_2r<7u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
        default: gemv_q4_mb_2r<8u>(X, w0, s0, w1, s1, aux, Y_raw, b0, r0, r1, rb, p, lane); break;
    }
}

// Grid = (ceil(N/4), ceil(B/16)), TG = (128) (4 SGs x 1 row, 0 barriers, 1-pass for B=1..16!)
kernel void gemv_q4_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]], // [N, K/2]
    device const half* S     [[buffer(2)]], // [N, K/32]
    device const bfloat* aux [[buffer(3)]],
    device uchar* Y_raw      [[buffer(4)]],
    constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint b0 = tgid.y * 16u;
    if (b0 >= p.B) return;
    uint nb = min(16u, p.B - b0);
    device const uchar* w = W + (uint64_t)r * (p.K >> 1);
    device const half*  s = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u:  gemv_q4_mb_1r<1u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 2u:  gemv_q4_mb_1r<2u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 3u:  gemv_q4_mb_1r<3u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 4u:  gemv_q4_mb_1r<4u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 5u:  gemv_q4_mb_1r<5u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 6u:  gemv_q4_mb_1r<6u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 7u:  gemv_q4_mb_1r<7u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 8u:  gemv_q4_mb_1r<8u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 9u:  gemv_q4_mb_1r<9u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 10u: gemv_q4_mb_1r<10u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 11u: gemv_q4_mb_1r<11u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 12u: gemv_q4_mb_1r<12u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 13u: gemv_q4_mb_1r<13u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 14u: gemv_q4_mb_1r<14u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 15u: gemv_q4_mb_1r<15u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        default:  gemv_q4_mb_1r<16u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_gu_silu_1r(
    device const bfloat* X,
    device const uchar* gw, device const half* gs,
    device const uchar* uw, device const half* us,
    device bfloat* Y, uint b0, uint r, constant Q4GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    uint sub_blk = lane >> 1;
    uint sub_off = (lane & 1u) << 4;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + (sub_blk << 5) + sub_off;
        uint gi = (kb >> 5) + sub_blk;
        float scg = (float)gs[gi], scu = (float)us[gi];
        uint2 vgw = *(device const uint2*)(gw + (col >> 1));
        uint2 vuw = *(device const uint2*)(uw + (col >> 1));
        uchar4 bg0 = as_type<uchar4>(vgw.x), bg1 = as_type<uchar4>(vgw.y);
        uchar4 bu0 = as_type<uchar4>(vuw.x), bu1 = as_type<uchar4>(vuw.y);
        half4 g0 = half4(bg0 & 0x0Fu) - 8.0h, g1 = half4(bg0 >> 4u) - 8.0h;
        half4 g2 = half4(bg1 & 0x0Fu) - 8.0h, g3 = half4(bg1 >> 4u) - 8.0h;
        half4 u0 = half4(bu0 & 0x0Fu) - 8.0h, u1 = half4(bu0 >> 4u) - 8.0h;
        half4 u2 = half4(bu1 & 0x0Fu) - 8.0h, u3 = half4(bu1 >> 4u) - 8.0h;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            half4 x0 = half4(float4(as_type<bfloat4>(xu0.x)));
            half4 x1 = half4(float4(as_type<bfloat4>(xu0.y)));
            half4 x2 = half4(float4(as_type<bfloat4>(xu1.x)));
            half4 x3 = half4(float4(as_type<bfloat4>(xu1.y)));
            float dg = (float)dot(g0, x0) + (float)dot(g1, x1) + (float)dot(g2, x2) + (float)dot(g3, x3);
            float du = (float)dot(u0, x0) + (float)dot(u1, x1) + (float)dot(u2, x2) + (float)dot(u3, x3);
            ag[i] = fma(dg, scg, ag[i]);
            au[i] = fma(du, scu, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]), ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

// 1-pass Q4 Gate+Up+SiLU for B=1..16! Grid = (ceil(N/4), ceil(B/16)), TG = (128)
kernel void gemv_q4_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q4GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint b0 = tgid.y * 16u;
    if (b0 >= p.B) return;
    uint nb = min(16u, p.B - b0);
    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* gw = Wg + (uint64_t)r * kb, *uw = Wu + (uint64_t)r * kb;
    device const half*  gs = Sg + (uint64_t)r * kg, *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u:  gemv_q4_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u:  gemv_q4_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u:  gemv_q4_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u:  gemv_q4_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u:  gemv_q4_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u:  gemv_q4_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u:  gemv_q4_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 8u:  gemv_q4_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 9u:  gemv_q4_gu_silu_1r<9u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 10u: gemv_q4_gu_silu_1r<10u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 11u: gemv_q4_gu_silu_1r<11u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 12u: gemv_q4_gu_silu_1r<12u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 13u: gemv_q4_gu_silu_1r<13u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 14u: gemv_q4_gu_silu_1r<14u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 15u: gemv_q4_gu_silu_1r<15u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default:  gemv_q4_gu_silu_1r<16u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 3c. Barrier-Free half4 Q8_0 Batched GEMV (0 barriers, 1-pass for B=1..16!)
// ============================================================================

struct Q8GemvParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual_aux
};

template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X,
    device const char* w, device const half* s,
    device const bfloat* aux, device uchar* Y_raw,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    uint sub_blk = lane >> 1;
    uint sub_off = (lane & 1u) << 4;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + (sub_blk << 5) + sub_off;
        float sc = (float)s[(kb >> 5) + sub_blk];
        device const char* wp = w + col;
        float4 w0 = float4(*(device const char4*)(wp + 0u));
        float4 w1 = float4(*(device const char4*)(wp + 4u));
        float4 w2 = float4(*(device const char4*)(wp + 8u));
        float4 w3 = float4(*(device const char4*)(wp + 12u));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            float d = dot(w0, float4(as_type<bfloat4>(xu0.x)))
                    + dot(w1, float4(as_type<bfloat4>(xu0.y)))
                    + dot(w2, float4(as_type<bfloat4>(xu1.x)))
                    + dot(w3, float4(as_type<bfloat4>(xu1.y)));
            a[i] = fma(d, sc, a[i]);
        }
    }
    bool out_bf16 = (p.flags & 1u) != 0u;
    bool add_res  = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float v = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t ro = (uint64_t)(b0 + i) * p.N;
            if (out_bf16) {
                if (add_res) v = (float)(bfloat)v + (float)aux[ro + r];
                ((device bfloat*)Y_raw)[ro + r] = (bfloat)v;
            } else {
                ((device float*)Y_raw)[ro + r] = v;
            }
        }
    }
}

// Grid = (ceil(N/4), ceil(B/8)), TG = (128) (4 SGs x 1 row, zero register spill, FP32 NaN-free!)
kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* Y_raw      [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const char* w = W + (uint64_t)r * p.K;
    device const half* s = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, w, s, aux, Y_raw, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X,
    device const char* gw, device const half* gs,
    device const char* uw, device const half* us,
    device bfloat* Y, uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    uint sub_blk = lane >> 1;
    uint sub_off = (lane & 1u) << 4;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + (sub_blk << 5) + sub_off;
        uint gi = (kb >> 5) + sub_blk;
        float scg = (float)gs[gi], scu = (float)us[gi];
        device const char* gwp = gw + col;
        device const char* uwp = uw + col;
        float4 g0 = float4(*(device const char4*)(gwp + 0u));
        float4 g1 = float4(*(device const char4*)(gwp + 4u));
        float4 g2 = float4(*(device const char4*)(gwp + 8u));
        float4 g3 = float4(*(device const char4*)(gwp + 12u));
        float4 u0 = float4(*(device const char4*)(uwp + 0u));
        float4 u1 = float4(*(device const char4*)(uwp + 4u));
        float4 u2 = float4(*(device const char4*)(uwp + 8u));
        float4 u3 = float4(*(device const char4*)(uwp + 12u));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* xp = X + (uint64_t)(b0 + i) * p.K + col;
            ulong2 xu0 = *(device const ulong2*)(xp);
            ulong2 xu1 = *(device const ulong2*)(xp + 8u);
            float4 x0 = float4(as_type<bfloat4>(xu0.x));
            float4 x1 = float4(as_type<bfloat4>(xu0.y));
            float4 x2 = float4(as_type<bfloat4>(xu1.x));
            float4 x3 = float4(as_type<bfloat4>(xu1.y));
            float dg = dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3);
            float du = dot(u0, x0) + dot(u1, x1) + dot(u2, x2) + dot(u3, x3);
            ag[i] = fma(dg, scg, ag[i]);
            au[i] = fma(du, scu, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]), ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

// 1-pass Q8_0 Gate+Up+SiLU for B=1..16! Grid = (ceil(N/4), ceil(B/16)), TG = (128)
kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    uint64_t kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 4. Argmax + Exact Full-Vocab Softmax Top-1 Probability (two-stage, B >= 1)
// ============================================================================

struct ArgmaxParams {
    uint32_t B;
    uint32_t V;
    uint32_t chunks;
};

inline void merge_softmax_top1(thread float& v1, thread int32_t& i1, thread float& s1,
                               float ov1, int32_t oi1, float os1) {
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
        float sc = (v1 == -INFINITY) ? 0.0f : exp2((v1 - ov1) * 1.44269504f);
        s1 = os1 + s1 * sc;
        v1 = ov1;
        i1 = oi1;
    } else if (ov1 > -INFINITY) {
        s1 += os1 * exp2((ov1 - v1) * 1.44269504f);
    }
}

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val     [[buffer(1)]], // [B, chunks] max logit
    device int32_t* part_idx   [[buffer(2)]], // [B, chunks] argmax idx
    device float* part_sum     [[buffer(3)]], // [B, chunks] sum exp(l - max)
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u;
    uint end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, sum_e = 0.0f;
    int32_t best_i = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > best_v) {
            sum_e = (best_v == -INFINITY) ? 1.0f : (sum_e * exp2((best_v - v) * 1.44269504f) + 1.0f);
            best_v = v;
            best_i = (int32_t)i;
        } else {
            sum_e += exp2((v - best_v) * 1.44269504f);
        }
    }
    threadgroup float sv[8], ss[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        float os = simd_shuffle_down(sum_e, off);
        merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; ss[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sum_e  = (lane < 8u) ? ss[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int32_t oi = simd_shuffle_down(best_i, off);
            float os = simd_shuffle_down(sum_e, off);
            merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
        }
        if (lane == 0u) {
            uint64_t idx = (uint64_t)b * p.chunks + chunk;
            part_val[idx] = best_v;
            part_idx[idx] = best_i;
            part_sum[idx] = sum_e;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val   [[buffer(0)]],
    device const int32_t* part_idx [[buffer(1)]],
    device const float* part_sum   [[buffer(2)]],
    device int32_t* out_tok        [[buffer(3)]],
    device float* out_prob         [[buffer(4)]], // [B] exact softmax top-1 prob p(argmax)
    constant ArgmaxParams& p       [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* ps = part_sum + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sum_e = 0.0f;
    int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) {
        merge_softmax_top1(best_v, best_i, sum_e, pv[i], pi[i], ps[i]);
    }
    threadgroup float sv[8], ss[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        float os = simd_shuffle_down(sum_e, off);
        merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; ss[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sum_e  = (lane < 8u) ? ss[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int32_t oi = simd_shuffle_down(best_i, off);
            float os = simd_shuffle_down(sum_e, off);
            merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
        }
        if (lane == 0u) {
            out_tok[b] = best_i;
            out_prob[b] = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        }
    }
}

// Grid = (B), TG = (256)
kernel void vec_add_rms_norm_bf16(
    device bfloat* hidden          [[buffer(0)]], // [B, D] in-place hidden += delta
    device const bfloat* delta     [[buffer(1)]], // [B, D] RDMA allreduced delta
    device const bfloat* w         [[buffer(2)]], // [D]
    device bfloat* norm_out        [[buffer(3)]], // [B, D]
    constant RmsNormParams& p      [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint D4 = p.D >> 2;
    device bfloat4* hp = (device bfloat4*)(hidden + (uint64_t)b * p.D);
    device const bfloat4* dp = (device const bfloat4*)(delta + (uint64_t)b * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* np = (device bfloat4*)(norm_out + (uint64_t)b * p.D);

    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        bfloat4 sum_bf = bfloat4(float4(hp[i]) + float4(dp[i]));
        hp[i] = sum_bf;
        float4 v = float4(sum_bf);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    ss = block_sum<256>(ss, sbuf, lane, sg);
    float inv = rsqrt(ss / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        np[i] = bfloat4(float4(hp[i]) * inv * float4(wp[i]));
    }
}

kernel void argmax_f32_stage2_local(
    device const float* part_val   [[buffer(0)]],
    device const int32_t* part_idx [[buffer(1)]],
    device const float* part_sum   [[buffer(2)]],
    device int32_t* out_tok        [[buffer(3)]],
    device float* out_val          [[buffer(4)]],
    device float* out_sum          [[buffer(5)]],
    constant ArgmaxParams& p       [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* ps = part_sum + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sum_e = 0.0f;
    int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) {
        merge_softmax_top1(best_v, best_i, sum_e, pv[i], pi[i], ps[i]);
    }
    threadgroup float sv[8], ss[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int32_t oi = simd_shuffle_down(best_i, off);
        float os = simd_shuffle_down(sum_e, off);
        merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; ss[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sum_e  = (lane < 8u) ? ss[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int32_t oi = simd_shuffle_down(best_i, off);
            float os = simd_shuffle_down(sum_e, off);
            merge_softmax_top1(best_v, best_i, sum_e, ov, oi, os);
        }
        if (lane == 0u) {
            out_tok[b] = best_i;
            out_val[b] = best_v;
            out_sum[b] = sum_e;
        }
    }
}

// ============================================================================
// 5. MiMo-V2.6 MoE Router (up to 512 experts, sigmoid + corr_bias, top-8, norm)
// ============================================================================

struct RouterParams {
    uint32_t B;
    uint32_t E;     // 256
    uint32_t H;     // 4096
    uint32_t top_k; // 8
};

// Fused Router GEMV + Sigmoid + Top-8 Selection for B=1..8
// Grid = (B), TG = (256) (1 thread per expert? No, 8 SGs x 32 lanes; each SG handles 32 experts!)
// Actually: let gemv_bf16 compute router_logits [B, 256] F32 (or fused 1-TG kernel!).
// Separate router_topk_select on [B, 256] F32 logits is super clean and works for B=1..512!
kernel void mimo_router_topk_select(
    device const float* logits    [[buffer(0)]], // [B, 256] F32
    device const float* corr_bias [[buffer(1)]], // [256] F32
    device uint32_t* out_ids      [[buffer(2)]], // [B, 8]
    device float* out_weights     [[buffer(3)]], // [B, 8]
    constant RouterParams& p      [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    threadgroup float s_orig[512];
    threadgroup float s_choice[512];
    uint e0 = tid;
    uint e1 = tid + 256u;
    float c0 = -INFINITY;
    float c1 = -INFINITY;
    if (e0 < p.E) {
        float sc = sigmoid_f32(logits[(uint64_t)b * p.E + e0]);
        s_orig[e0] = sc;
        c0 = sc + corr_bias[e0];
        s_choice[e0] = c0;
    }
    if (e1 < p.E) {
        float sc = sigmoid_f32(logits[(uint64_t)b * p.E + e1]);
        s_orig[e1] = sc;
        c1 = sc + corr_bias[e1];
        s_choice[e1] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel top-8 selection across up to 512 experts (256 threads x 2 experts/thread)
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint top_id[8];
    threadgroup float top_w[8];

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
        if (sg == 0u) {
            float bv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint bi = (lane < 8u) ? sg_i[lane] : 0u;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                top_id[k] = bi;
                top_w[k] = s_orig[bi];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e0 == top_id[k]) c0 = -INFINITY;
        if (e1 == top_id[k]) c1 = -INFINITY;
    }

    if (tid == 0u) {
        float denom = 1e-20f;
        for (uint k = 0u; k < p.top_k; ++k) denom += top_w[k];
        float inv = 1.0f / denom;
        for (uint k = 0u; k < p.top_k; ++k) {
            out_ids[(uint64_t)b * p.top_k + k] = top_id[k];
            out_weights[(uint64_t)b * p.top_k + k] = top_w[k] * inv;
        }
    }
}

// ============================================================================
// 6. MXFP4 MoE Decode (B=1 & small B) + Weighted Combine + Residual Add
// ============================================================================

struct MoeMxfp4Params {
    uint32_t B;
    uint32_t top_k; // 8
    uint32_t N;     // 2048 for gu, 4096 for down
    uint32_t K;     // 4096 for gu, 2048 for down
};

// Grid = (ceil(N/4), B * top_k), TG = (64)
kernel void moe_mxfp4_gate_up_silu_mb(
    device const bfloat* x         [[buffer(0)]], // [B, 4096]
    device const uint32_t* exp_ids [[buffer(1)]], // [B, 8]
    device const uchar* w1         [[buffer(2)]], // [256, 2048, 2048]
    device const uchar* s1         [[buffer(3)]], // [256, 2048, 128]
    device const uchar* w3         [[buffer(4)]], // [256, 2048, 2048]
    device const uchar* s3         [[buffer(5)]], // [256, 2048, 128]
    device bfloat* mid             [[buffer(6)]], // [B * 8, 2048]
    constant MoeMxfp4Params& p     [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint b = slot / p.top_k;
    uint e = exp_ids[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    uint64_t base_r0 = ((uint64_t)e * p.N + r0), base_r1 = ((uint64_t)e * p.N + r1);
    device const uchar* g_w0 = w1 + base_r0 * kb, *g_w1 = w1 + base_r1 * kb;
    device const uchar* g_s0 = s1 + base_r0 * kg, *g_s1 = s1 + base_r1 * kg;
    device const uchar* u_w0 = w3 + base_r0 * kb, *u_w1 = w3 + base_r1 * kb;
    device const uchar* u_s0 = s3 + base_r0 * kg, *u_s1 = s3 + base_r1 * kg;
    device const bfloat* X = x + (uint64_t)b * p.K;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vgw0 = *(device const uint4*)(g_w0 + off), vgw1 = *(device const uint4*)(g_w1 + off);
        uint4 vuw0 = *(device const uint4*)(u_w0 + off), vuw1 = *(device const uint4*)(u_w1 + off);
        float sg0 = ue8m0_to_float(g_s0[g]), sg1 = ue8m0_to_float(g_s1[g]);
        float su0 = ue8m0_to_float(u_s0[g]), su1 = ue8m0_to_float(u_s1[g]);
        device const bfloat* xp = X + k;
        float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
        { ulong2 xr = *(device const ulong2*)(xp);       float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.x,x0,x1); tg1+=fp4_dot8_f4(vgw1.x,x0,x1); tu0+=fp4_dot8_f4(vuw0.x,x0,x1); tu1+=fp4_dot8_f4(vuw1.x,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.y,x0,x1); tg1+=fp4_dot8_f4(vgw1.y,x0,x1); tu0+=fp4_dot8_f4(vuw0.y,x0,x1); tu1+=fp4_dot8_f4(vuw1.y,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.z,x0,x1); tg1+=fp4_dot8_f4(vgw1.z,x0,x1); tu0+=fp4_dot8_f4(vuw0.z,x0,x1); tu1+=fp4_dot8_f4(vuw1.z,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); tg0+=fp4_dot8_f4(vgw0.w,x0,x1); tg1+=fp4_dot8_f4(vgw1.w,x0,x1); tu0+=fp4_dot8_f4(vuw0.w,x0,x1); tu1+=fp4_dot8_f4(vuw1.w,x0,x1); }
        ag0 = fma(tg0, sg0, ag0); ag1 = fma(tg1, sg1, ag1);
        au0 = fma(tu0, su0, au0); au1 = fma(tu1, su1, au1);
    }
    float og0 = (float)(bfloat)simd_sum(ag0), og1 = (float)(bfloat)simd_sum(ag1);
    float ou0 = (float)(bfloat)simd_sum(au0), ou1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)(silu_f32(og0) * ou0);
        if (rb + 1u < p.N) dst[r1] = (bfloat)(silu_f32(og1) * ou1);
    }
}

// Grid = (ceil(N/4), B * top_k), TG = (64)
kernel void moe_mxfp4_down_mb(
    device const bfloat* mid       [[buffer(0)]], // [B * 8, 2048]
    device const uint32_t* exp_ids [[buffer(1)]], // [B, 8]
    device const uchar* w2         [[buffer(2)]], // [256, 4096, 1024]
    device const uchar* s2         [[buffer(3)]], // [256, 4096, 64]
    device bfloat* out             [[buffer(4)]], // [B * 8, 4096]
    constant MoeMxfp4Params& p     [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= p.B * p.top_k) return;
    uint e = exp_ids[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* dw0 = w2 + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* dw1 = w2 + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* ds0 = s2 + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* ds1 = s2 + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)slot * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(dw0 + off), vw1 = *(device const uint4*)(dw1 + off);
        float sc0 = ue8m0_to_float(ds0[g]), sc1 = ue8m0_to_float(ds1[g]);
        device const bfloat* xp = mp + k;
        float t0 = 0.0f, t1 = 0.0f;
        { ulong2 xr = *(device const ulong2*)(xp);       float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.x,x0,x1); t1+=fp4_dot8_f4(vw1.x,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.y,x0,x1); t1+=fp4_dot8_f4(vw1.y,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.z,x0,x1); t1+=fp4_dot8_f4(vw1.z,x0,x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0=float4(as_type<bfloat4>(xr.x)),x1=float4(as_type<bfloat4>(xr.y)); t0+=fp4_dot8_f4(vw0.w,x0,x1); t1+=fp4_dot8_f4(vw1.w,x0,x1); }
        a0 = fma(t0, sc0, a0);
        a1 = fma(t1, sc1, a1);
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = out + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

struct MoeCombineAddParams {
    uint32_t B;
    uint32_t D;     // 4096
    uint32_t top_k; // 8
};

// Weighted combine over top_k + add into residual hidden [B, 4096]
// Grid = (B), TG = (256)
kernel void moe_combine_add_bf16(
    device const bfloat* exp_out [[buffer(0)]], // [B, 8, 4096]
    device const float* weights  [[buffer(1)]], // [B, 8]
    device bfloat* hidden        [[buffer(2)]], // [B, 4096] (in-place residual add)
    constant MoeCombineAddParams& p [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* wb = weights + (uint64_t)b * p.top_k;
    device bfloat4* h4 = (device bfloat4*)(hidden + (uint64_t)b * p.D);
    uint D4 = p.D >> 2;
    for (uint i = tid; i < D4; i += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const bfloat4* ep = (device const bfloat4*)(exp_out + ((uint64_t)b * p.top_k + k) * p.D);
            acc = fma(float4(wb[k]), float4(ep[i]), acc);
        }
        h4[i] = bfloat4(float4(h4[i]) + float4(bfloat4(acc)));
    }
}

// Weighted combine over top_k WITHOUT residual add (writes partial sum for TP=2 RDMA AllReduce!)
// Multi-TG Grid = (8, B), TG = (256) — saturates 80 cores!
kernel void moe_combine_partial_bf16(
    device const bfloat* exp_out [[buffer(0)]], // [B, 8, D]
    device const float* weights  [[buffer(1)]], // [B, 8]
    device bfloat* out           [[buffer(2)]], // [B, D]
    constant MoeCombineAddParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B) return;
    device const float* wb = weights + (uint64_t)b * p.top_k;
    device bfloat4* o4 = (device bfloat4*)(out + (uint64_t)b * p.D);
    uint D4 = p.D >> 2;
    uint chunk = (D4 + 7u) >> 3;
    uint i0 = tgid.x * chunk;
    uint i1 = min(i0 + chunk, D4);
    for (uint i = i0 + tid; i < i1; i += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            device const bfloat4* ep = (device const bfloat4*)(exp_out + ((uint64_t)b * p.top_k + k) * p.D);
            acc = fma(float4(wb[k]), float4(ep[i]), acc);
        }
        o4[i] = bfloat4(acc);
    }
}

// ============================================================================
// 7. MiMo-V2.6 GQA Attention (Full Paged-1024 + SWA-128, HD=192, VD=128, RoPE=64)
// ============================================================================

struct QkvPrepParams {
    uint32_t B;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4
    uint32_t head_dim;  // 192
    uint32_t v_dim;     // 128
    uint32_t qkv_dim;   // 13568
    uint32_t cache_cap; // max_ctx (Full) or SWA_RING (SWA)
    uint32_t is_swa;    // 0 (Full, paged-1024) or 1 (SWA, ring)
    uint32_t q_head_major; // 1 = write q_out as [q_heads, B, 192]
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    uint32_t tree_row;     // 0xFFFFFFFFu if none; else row b writes KV to tree_kv_pos (RoPE uses pos_ids[b]!)
    uint32_t tree_kv_pos;
    uint32_t max_pages_per_slot; // Full paged KV: stride in page_table per slot (1024 for 1M ctx)
    float rope_base;
    float v_scale;
};

// Splits fused QKV [B, qkv_dim], applies FP64-exact NeoX RoPE on first 64 dims of Q & K,
// scales V by v_scale, writes Q_rot and writes K/V into per-slot KV cache (Paged-1024 Full / Ring SWA)!
// Grid = (q_heads + kv_heads, B), TG = (192)
kernel void mimo_qkv_rope_kv_write(
    device const bfloat* qkv       [[buffer(0)]], // [B, qkv_dim]
    device const int32_t* slot_ids [[buffer(1)]], // [B]
    device const uint32_t* pos_ids [[buffer(2)]], // [B]
    device bfloat* q_out           [[buffer(3)]], // [B, 64, 192] or [64, B, 192]
    device bfloat* k_cache         [[buffer(4)]], // Full: [NUM_PAGES, 4, 1024, 192]; SWA: [MAX_SLOTS, 4, 8192, 192]
    device bfloat* v_cache         [[buffer(5)]], // Full: [NUM_PAGES, 4, 1024, 128]; SWA: [MAX_SLOTS, 4, 8192, 128]
    constant QkvPrepParams& p      [[buffer(6)]],
    device const uint32_t* page_table [[buffer(7)]], // [MAX_SLOTS, max_pages_per_slot] (Full only)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || tid >= p.head_dim) return;

    device const bfloat* row = qkv + (uint64_t)b * p.qkv_dim;
    uint pos = pos_ids[b];

    if (h < p.q_heads) {
        device const bfloat* q_src = row + h * p.head_dim;
        uint64_t q_row = p.q_head_major ? ((uint64_t)h * p.B + b) : ((uint64_t)b * p.q_heads + h);
        device bfloat* q_dst = q_out + q_row * p.head_dim;
        if (tid < 32u) {
            float x0 = (float)q_src[tid];
            float x1 = (float)q_src[tid + 32u];
            apply_neox_rope_pair_u32(x0, x1, tid, pos, p.rope_base);
            q_dst[tid] = (bfloat)x0;
            q_dst[tid + 32u] = (bfloat)x1;
        } else if (tid >= 64u) {
            q_dst[tid] = q_src[tid];
        }
    } else {
        uint kvh = h - p.q_heads;
        if (kvh >= p.kv_heads) return;
        uint slot = (uint)slot_ids[b];
        uint kv_pos = (b == p.tree_row) ? p.tree_kv_pos : pos;

        uint k_off = p.q_heads * p.head_dim + kvh * p.head_dim;
        device const bfloat* k_src = row + k_off;
        device bfloat* k_dst;
        device bfloat* v_dst;
        if (p.is_swa != 0u) {
            uint cpos = kv_pos & (p.cache_cap - 1u);
            uint64_t kv_idx = (uint64_t)kvh * p.cache_cap + cpos;
            k_dst = k_cache + (uint64_t)slot * p.slot_stride_k + kv_idx * p.head_dim;
            v_dst = v_cache + (uint64_t)slot * p.slot_stride_v + kv_idx * p.v_dim;
        } else {
            uint pg_idx = kv_pos >> 10u;
            uint in_pg  = kv_pos & 1023u;
            uint phys_pg = page_table[(uint64_t)slot * p.max_pages_per_slot + pg_idx];
            uint64_t pg_idx_el = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull + in_pg;
            k_dst = k_cache + pg_idx_el * p.head_dim;
            v_dst = v_cache + pg_idx_el * p.v_dim;
        }

        if (tid < 32u) {
            float x0 = (float)k_src[tid];
            float x1 = (float)k_src[tid + 32u];
            apply_neox_rope_pair_u32(x0, x1, tid, pos, p.rope_base);
            k_dst[tid] = (bfloat)x0;
            k_dst[tid + 32u] = (bfloat)x1;
        } else if (tid >= 64u) {
            k_dst[tid] = k_src[tid];
        }

        if (tid < p.v_dim) {
            uint v_off = p.q_heads * p.head_dim + p.kv_heads * p.head_dim + kvh * p.v_dim;
            v_dst[tid] = (bfloat)((float)row[v_off + tid] * p.v_scale);
        }
    }
}

struct GqaDecodeParams {
    uint32_t B;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4
    uint32_t head_dim;  // 192
    uint32_t v_dim;     // 128
    uint32_t cache_cap; // max_ctx or SWA_RING
    uint32_t is_swa;    // 0 (Full paged-1024) or 1 (SWA ring)
    uint32_t window;    // 128 for SWA
    uint32_t has_sink;  // 1 for SWA, 0 for Full
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    uint32_t tree_row;     // 0xFFFFFFFFu if none; else row b reads its own KV at tree_kv_pos instead of qpos
    uint32_t tree_kv_pos;
    uint32_t max_pages_per_slot; // Full paged KV
    float scale;        // 1 / sqrt(192)
};

// High-occupancy GQA Decode / Verify SDPA (handles B=1..64, Full Paged-1024 & SWA-128, exact sink bias!)
// 8 simdgroups (256 threads) split the KV positions; each lane holds 6 Q/K dims (192) & 4 V dims (128).
// Grid = (q_heads, B), TG = (256)
kernel void mimo_gqa_decode_sdpa(
    device const bfloat* q_in         [[buffer(0)]], // [B, 64, 192]
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device const float* sink_bias     [[buffer(3)]], // [64] (valid iff has_sink)
    device const int32_t* slot_ids    [[buffer(4)]], // [B]
    device const uint32_t* pos_ids    [[buffer(5)]], // [B] (causal: attend 0..pos_ids[b] inclusive!)
    device bfloat* out                [[buffer(6)]], // [B, 64, 128]
    constant GqaDecodeParams& p       [[buffer(7)]],
    device const uint32_t* page_table [[buffer(8)]], // [MAX_SLOTS, max_pages_per_slot] (Full only)
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;

    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint qpos = pos_ids[b];
    uint kv_end = qpos + 1u;
    uint kv_start = (p.is_swa && kv_end > p.window) ? (kv_end - p.window) : 0u;

    device const bfloat* q_ptr = q_in + ((uint64_t)b * p.q_heads + h) * 192u;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc2 = p.scale * LOG2E;
    // Load Q (6 floats per lane: lane*6 .. lane*6+5 -> 32*6 = 192)
    float q0 = (float)q_ptr[lane * 6u + 0u] * sc2;
    float q1 = (float)q_ptr[lane * 6u + 1u] * sc2;
    float q2 = (float)q_ptr[lane * 6u + 2u] * sc2;
    float q3 = (float)q_ptr[lane * 6u + 3u] * sc2;
    float q4 = (float)q_ptr[lane * 6u + 4u] * sc2;
    float q5 = (float)q_ptr[lane * 6u + 5u] * sc2;

    float m = (p.has_sink && sg == 0u) ? (sink_bias[h] * LOG2E) : -INFINITY;
    float l = (p.has_sink && sg == 0u) ? 1.0f : 0.0f;
    float4 o = float4(0.0f);

    bool is_tree = (b == p.tree_row);
    if (p.is_swa != 0u) {
        // SWA head-major ring layout: [slot, kvh, SWA_RING, dim] (100% untouched fast path!)
        device const bfloat* kb = k_cache + (uint64_t)slot * p.slot_stride_k + (uint64_t)kvh * p.cache_cap * 192u;
        device const bfloat* vb = v_cache + (uint64_t)slot * p.slot_stride_v + (uint64_t)kvh * p.cache_cap * 128u;
        uint cap_mask = p.cache_cap - 1u;
        for (uint pos = kv_start + sg; pos < kv_end; pos += 8u) {
            uint phys_pos = (is_tree && pos == qpos) ? p.tree_kv_pos : pos;
            uint cpos = phys_pos & cap_mask;
            device const bfloat* kp = kb + (uint64_t)cpos * 192ull;
            float dot_p = q0 * (float)kp[lane * 6u + 0u]
                        + q1 * (float)kp[lane * 6u + 1u]
                        + q2 * (float)kp[lane * 6u + 2u]
                        + q3 * (float)kp[lane * 6u + 3u]
                        + q4 * (float)kp[lane * 6u + 4u]
                        + q5 * (float)kp[lane * 6u + 5u];
            float score = simd_sum(dot_p);

            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
            float beta = exp2(score - m_new);
            l = l * alpha + beta;
            m = m_new;

            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)cpos * 128ull);
            o = o * alpha + float4(vp[lane]) * beta;
        }
    } else {
        // Full paged-1024 layout: [phys_pg, kvh, 1024, dim] — caches page base across 1024 tokens!
        device const uint32_t* pt = page_table + (uint64_t)slot * p.max_pages_per_slot;
        uint cached_pg_idx = 0xFFFFFFFFu;
        device const bfloat* cur_kb = nullptr;
        device const bfloat* cur_vb = nullptr;
        for (uint pos = kv_start + sg; pos < kv_end; pos += 8u) {
            uint phys_pos = (is_tree && pos == qpos) ? p.tree_kv_pos : pos;
            uint pg_idx = phys_pos >> 10u;
            if (pg_idx != cached_pg_idx) {
                cached_pg_idx = pg_idx;
                uint phys_pg = pt[pg_idx];
                uint64_t head_base = ((uint64_t)phys_pg * p.kv_heads + kvh) * 1024ull;
                cur_kb = k_cache + head_base * 192ull;
                cur_vb = v_cache + head_base * 128ull;
            }
            uint in_pg = phys_pos & 1023u;
            device const bfloat* kp = cur_kb + (uint64_t)in_pg * 192ull;
            float dot_p = q0 * (float)kp[lane * 6u + 0u]
                        + q1 * (float)kp[lane * 6u + 1u]
                        + q2 * (float)kp[lane * 6u + 2u]
                        + q3 * (float)kp[lane * 6u + 3u]
                        + q4 * (float)kp[lane * 6u + 4u]
                        + q5 * (float)kp[lane * 6u + 5u];
            float score = simd_sum(dot_p);

            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
            float beta = exp2(score - m_new);
            l = l * alpha + beta;
            m = m_new;

            device const bfloat4* vp = (device const bfloat4*)(cur_vb + (uint64_t)in_pg * 128ull);
            o = o * alpha + float4(vp[lane]) * beta;
        }
    }

    // Merge 8 simdgroups in threadgroup memory
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) g_m = max(g_m, tg_m[s]);
        float g_l = 0.0f;
        float4 g_o = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp2(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                g_o += tg_o[s][lane] * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)b * p.q_heads + h) * 128u);
        dst[lane] = bfloat4(g_o * inv_l);
    }
}

// ============================================================================
// 8. DFlash 5-Layer Parallel Block-8 Drafter Kernels
// ============================================================================

struct DFlashConcatParams {
    uint32_t B;
    uint32_t H; // 4096
};

// Concatenate 5 target layers' hidden states [B, 4096] -> [B, 20480]
// Grid = (B), TG = (256)
kernel void dflash_concat5_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device bfloat* out      [[buffer(5)]],
    constant DFlashConcatParams& p [[buffer(6)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)b * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)b * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)b * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)b * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)b * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)b * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u * H4 + i] = s0[i];
        d[1u * H4 + i] = s1[i];
        d[2u * H4 + i] = s2[i];
        d[3u * H4 + i] = s3[i];
        d[4u * H4 + i] = s4[i];
    }
}

struct DFlashHeadPrepParams {
    uint32_t B;
    uint32_t n_heads;   // 64 for Q, 8 for K
    uint32_t start_pos; // base position id
    uint32_t write_kv;  // 1 = write into ring KV cache, 0 = write linear
    uint32_t ring_cap;  // 1024
    float eps;
    float rope_base;    // 10000.0
    float v_scale;      // 0.612
};

// RMSNorm(head_dim=128) + NeoX RoPE on first 64 dims for DFlash Q or K (and optional ring cache write!)
// Grid = (n_heads, B), TG = (128)
kernel void dflash_qk_norm_rope(
    device const bfloat* x      [[buffer(0)]], // [B, n_heads, 128]
    device const bfloat* norm_w [[buffer(1)]], // [128]
    device bfloat* out          [[buffer(2)]], // [B, n_heads, 128] or ring [ring_cap, n_heads, 128]
    constant DFlashHeadPrepParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = rsqrt(ss / 128.0f + p.eps);
    threadgroup float tmp[128];
    tmp[tid] = (float)(bfloat)(v * inv) * (float)norm_w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + b;
    uint dst_row = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device bfloat* dst = out + ((uint64_t)dst_row * p.n_heads + h) * 128u;
    if (tid < 32u) {
        float x0 = tmp[tid], x1 = tmp[tid + 32u];
        apply_neox_rope_pair_u32(x0, x1, tid, pos, p.rope_base);
        dst[tid] = (bfloat)x0;
        dst[tid + 32u] = (bfloat)x1;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)tmp[tid];
    }
}

// Scale DFlash V by 0.612 and optionally write to ring KV cache
// Grid = (n_heads, B), TG = (128)
kernel void dflash_v_scale_write(
    device const bfloat* v_in [[buffer(0)]],
    device bfloat* v_out      [[buffer(1)]],
    constant DFlashHeadPrepParams& p [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint pos = p.start_pos + b;
    uint dst_row = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device const bfloat* src = v_in + ((uint64_t)b * p.n_heads + h) * 128u;
    device bfloat* dst = v_out + ((uint64_t)dst_row * p.n_heads + h) * 128u;
    dst[tid] = (bfloat)((float)src[tid] * p.v_scale);
}

struct DFlashAttnParams {
    uint32_t q_len;     // 8 (block_size)
    uint32_t ctx_end;   // start (number of valid context tokens in ring cache)
    uint32_t window;    // 1024
    uint32_t ring_cap;  // 1024
    float scale;        // 1 / sqrt(128)
};

struct DFlashBatchHeadPrepParams {
    uint32_t B_streams; // 1..4
    uint32_t q_per_stream; // 2 for K=1
    uint32_t n_heads;   // 64 or 8
    uint32_t ring_cap;  // 1024
    float eps;
    float rope_base;
    float v_scale;
};

// Batched DFlash Q/K norm + RoPE where each stream s has its own start_pos = pos_ids[s]!
// Grid = (n_heads, B_streams * q_per_stream), TG = (128)
kernel void dflash_qk_norm_rope_batch(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* norm_w    [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]], // [B_streams * q_per_stream]
    device bfloat* out             [[buffer(3)]],
    constant DFlashBatchHeadPrepParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_streams * p.q_per_stream) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = rsqrt(ss / 128.0f + p.eps);
    threadgroup float tmp[128];
    tmp[tid] = (float)(bfloat)(v * inv) * (float)norm_w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = pos_ids[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 128u;
    if (tid < 32u) {
        float x0 = tmp[tid], x1 = tmp[tid + 32u];
        apply_neox_rope_pair_u32(x0, x1, tid, pos, p.rope_base);
        dst[tid] = (bfloat)x0;
        dst[tid + 32u] = (bfloat)x1;
    } else if (tid >= 64u) {
        dst[tid] = (bfloat)tmp[tid];
    }
}

struct DFlashBatchAttnParams {
    uint32_t B_streams;    // 1..4
    uint32_t q_per_stream; // 2
    uint32_t window;       // 1024
    uint32_t ring_cap;     // 1024
    uint32_t slot_stride;  // 1024 * 8 * 128
    float scale;           // 1 / sqrt(128)
};

// Batched non-causal DFlash attention across B_streams independent slots!
// MiMo-V2.6-Pro DFlash: Q=128, KV=8 (GQA=16, head_dim=128)
// Grid = (128, B_streams * q_per_stream), TG = (256)
kernel void dflash_noncausal_sdpa_batch(
    device const bfloat* q_noise   [[buffer(0)]], // [B_streams * q_per_stream, 128, 128]
    device const bfloat* k_ring    [[buffer(1)]], // [MAX_SLOTS, 1024, 8, 128]
    device const bfloat* v_ring    [[buffer(2)]],
    device const bfloat* k_noise   [[buffer(3)]], // [B_streams * q_per_stream, 8, 128]
    device const bfloat* v_noise   [[buffer(4)]],
    device const float* sink_bias  [[buffer(5)]], // [128]
    device const int32_t* slot_ids [[buffer(6)]], // [B_streams]
    device const uint32_t* ctx_ends[[buffer(7)]], // [B_streams]
    device bfloat* out             [[buffer(8)]], // [B_streams * q_per_stream, 128, 128]
    constant DFlashBatchAttnParams& p [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 128u || qb >= p.B_streams * p.q_per_stream) return;
    uint st = qb / p.q_per_stream;
    uint slot = (uint)slot_ids[st];
    uint ctx_end = ctx_ends[st];
    uint kvh = h >> 4; // 128 / 8 = 16

    constexpr float LOG2E = 1.4426950408889634f;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 128u + h) * 128u);
    float4 q4 = float4(qp[lane]) * (p.scale * LOG2E);

    uint total_end = ctx_end + p.q_per_stream;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint cap_mask = p.ring_cap - 1u;

    device const bfloat* kr = k_ring + (uint64_t)slot * p.slot_stride;
    device const bfloat* vr = v_ring + (uint64_t)slot * p.slot_stride;

    float m = (sg == 0u) ? (sink_bias[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o = float4(0.0f);

    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cpos = pos & cap_mask;
        device const bfloat4* kp = (device const bfloat4*)(kr + ((uint64_t)cpos * 8u + kvh) * 128u);
        float score = simd_sum(dot(q4, float4(kp[lane])));
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
        float beta = exp2(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        device const bfloat4* vp = (device const bfloat4*)(vr + ((uint64_t)cpos * 8u + kvh) * 128u);
        o = o * alpha + float4(vp[lane]) * beta;
    }
    if (sg < p.q_per_stream) {
        uint nb = st * p.q_per_stream + sg;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)nb * 8u + kvh) * 128u);
        float score = simd_sum(dot(q4, float4(kp[lane])));
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
        float beta = exp2(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)nb * 8u + kvh) * 128u);
        o = o * alpha + float4(vp[lane]) * beta;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) g_m = max(g_m, tg_m[s]);
        float g_l = 0.0f;
        float4 g_o = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp2(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                g_o += tg_o[s][lane] * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)qb * 128u + h) * 128u);
        dst[lane] = bfloat4(g_o * inv_l);
    }
}

struct DFlashGatherDraftParams {
    uint32_t B_streams;
    uint32_t K; // draft tokens per stream (1..3); q_per_stream = K + 1
    uint32_t H; // 4096
};

// Gather draft rows (skipping anchor row 0 of each stream): row [s*(K+1) + 1 + k] -> [s*K + k]
// Grid = (B_streams * K), TG = (256)
kernel void dflash_gather_draft_rows(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst       [[buffer(1)]],
    constant DFlashGatherDraftParams& p [[buffer(2)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint out_r = tgid;
    if (out_r >= p.B_streams * p.K) return;
    uint s = out_r / p.K;
    uint k = out_r - s * p.K;
    uint src_r = s * (p.K + 1u) + 1u + k;
    uint H4 = p.H >> 2;
    device const bfloat4* sp = (device const bfloat4*)(src + (uint64_t)src_r * p.H);
    device bfloat4* dp = (device bfloat4*)(dst + (uint64_t)out_r * p.H);
    for (uint i = tid; i < H4; i += 256u) dp[i] = sp[i];
}

// Non-causal DFlash attention: each of q_len=8 noise queries attends to
// [max(0, ctx_end + q_len - window) .. ctx_end - 1] in ring cache PLUS all q_len noise keys/values + sink_bias!
// MiMo-V2.6-Pro DFlash: Q=128, KV=8 (GQA=16, head_dim=128)
// Grid = (128, q_len), TG = (256) (8 SGs x 32 lanes, each lane holds 4 dims of head_dim=128!)
kernel void dflash_noncausal_sdpa(
    device const bfloat* q_noise  [[buffer(0)]], // [q_len, 128, 128]
    device const bfloat* k_ring   [[buffer(1)]], // [1024, 8, 128]
    device const bfloat* v_ring   [[buffer(2)]], // [1024, 8, 128]
    device const bfloat* k_noise  [[buffer(3)]], // [q_len, 8, 128]
    device const bfloat* v_noise  [[buffer(4)]], // [q_len, 8, 128]
    device const float* sink_bias [[buffer(5)]], // [128]
    device bfloat* out            [[buffer(6)]], // [q_len, 128, 128]
    constant DFlashAttnParams& p  [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 128u || qb >= p.q_len) return;
    uint kvh = h >> 4; // 128 / 8 = 16

    constexpr float LOG2E = 1.4426950408889634f;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 128u + h) * 128u);
    float4 q4 = float4(qp[lane]) * (p.scale * LOG2E);

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint cap_mask = p.ring_cap - 1u;

    float m = (sg == 0u) ? (sink_bias[h] * LOG2E) : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o = float4(0.0f);

    // 1. Context KV in ring cache
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cpos = pos & cap_mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cpos * 8u + kvh) * 128u);
        float score = simd_sum(dot(q4, float4(kp[lane])));
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
        float beta = exp2(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cpos * 8u + kvh) * 128u);
        o = o * alpha + float4(vp[lane]) * beta;
    }
    // 2. All q_len noise KV (non-causal!)
    if (sg < p.q_len) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        float score = simd_sum(dot(q4, float4(kp[lane])));
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp2(m - m_new);
        float beta = exp2(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        o = o * alpha + float4(vp[lane]) * beta;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) g_m = max(g_m, tg_m[s]);
        float g_l = 0.0f;
        float4 g_o = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp2(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                g_o += tg_o[s][lane] * w;
            }
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        device bfloat4* dst = (device bfloat4*)(out + ((uint64_t)qb * 128u + h) * 128u);
        dst[lane] = bfloat4(g_o * inv_l);
    }
}
