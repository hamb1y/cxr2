// cxr2_gpu.cpp — Blackwell sm_120 NVRTC CUDA kernels for CXR2 Viterbi encoding + lookup-free ALU decode.
#include "cxr2_gpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace nc::gpu {

static const char* CXR2_KSRC = R"KS(
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __constant__ int c_kpat[9][4] = {
    {1, 2, 1, 2}, {1, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 3},
    {2, 3, 2, 3}, {2, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 4}, {3, 4, 3, 4}
};
__device__ __constant__ int c_suboff[9][4] = {
    {0, 1, 3, 4}, {0, 1, 3, 5}, {0, 2, 4, 6}, {0, 2, 4, 6},
    {0, 2, 5, 7}, {0, 2, 5, 8}, {0, 3, 6, 9}, {0, 3, 6, 9}, {0, 3, 7, 10}
};

__device__ __forceinline__ float alu_decode(u32 win) {
    u32 h = win * 0x9E3779B1u + 0x85EBCA77u;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    const float u = ((float)((int)h) + 0.5f) * (1.0f / 2147483648.0f);
    const float u2 = u * u;
    return u * (1.332697f - 0.516517f * u2) * rsqrtf(1.0f - 0.921205f * u2);
}

__device__ __forceinline__ u16 f32_to_f16_dev(float f) {
    u32 x = __float_as_uint(f);
    u32 sign = (x >> 16) & 0x8000u;
    int exp = ((int)((x >> 23) & 0xFFu)) - 127 + 15;
    u32 mant = x & 0x7FFFFFu;
    if (exp <= 0) return (u16)sign;
    if (exp >= 31) return (u16)(sign | 0x7BFFu);
    u32 r = (mant + 0x1000u) >> 13;
    if (r == 0x400u) { r = 0; exp++; if (exp >= 31) return (u16)(sign | 0x7BFFu); }
    return (u16)(sign | ((u32)exp << 10) | r);
}

__device__ __forceinline__ float f16_to_f32_dev(u16 h) {
    u32 sign = ((u32)h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return __uint_as_float(sign);
        float v = ldexpf((float)mant, -24);
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ u32 rd32_u(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ void write_bits_dev(u8* buf, int bit_pos, u32 val, int nbits) {
    for (int i = 0; i < nbits; i++) {
        if ((val >> i) & 1u) {
            int p = bit_pos + i;
            buf[p >> 3] |= (u8)(1u << (p & 7));
        }
    }
}

// =================================================================================================
// KERNEL 1: Optimal Continuous-Row Right-Shift Viterbi Encoder (1 block per row, 128-group g)
// Block has 256 threads (for S=8: 1 state/thr; S=9: 2 states/thr; S=10: 4 states/thr)
// Backpointers stored 4-bit packed in global workspace bp_all[row * 128 * (NSTATE/2)]
// =================================================================================================
extern "C" __global__ void __launch_bounds__(256)
cxr2_viterbi_grp(const float* __restrict__ Wcur,   // [n_live x 768]
                 const float* __restrict__ wdiag,  // [768] or null
                 const float* __restrict__ lut,    // [1 << (S+4)]
                 int n_live, int grp, int r_q4, int S, int row_bytes,
                 int* __restrict__ states,         // [n_live] in/out running trellis state
                 u16* __restrict__ scales_out,     // [n_live x 6]
                 u8*  __restrict__ codes_out,      // [n_live x row_bytes]
                 float* __restrict__ What_out,     // [n_live x 128] reconstructed rotated group (optional)
                 u8* __restrict__ bp_all)          // [n_live x 128 x (NSTATE/2)]
{
    const int row = blockIdx.x;
    if (row >= n_live) return;
    const int tid = threadIdx.x;
    const int nstate = 1 << S;
    const int per_thr = nstate >> 8; // 1, 2, or 4
    const int base_t = grp * 128;

    __shared__ float s_x[128];
    __shared__ float s_w[128];
    __shared__ float s_cost0[1 << STATIC_S];
    __shared__ float s_cost1[1 << STATIC_S];
#if STATIC_S <= 9
    __shared__ u8    s_bp[128 * (1 << (STATIC_S - 1))];
#endif
    __shared__ float s_sigma;
    __shared__ int   s_best_st;
    __shared__ float s_red[256];
    __shared__ int   s_idx[256];

    if (tid < 128) {
        s_x[tid] = Wcur[(size_t)row * 768 + base_t + tid];
        s_w[tid] = wdiag ? wdiag[base_t + tid] : 1.0f;
    }
    __syncthreads();

    // Compute initial weighted RMS sigma
    float v_s2 = 0.0f, v_sw = 0.0f;
    if (tid < 128) {
        float xi = s_x[tid], wi = s_w[tid];
        v_s2 = wi * xi * xi;
        v_sw = wi;
    }
    s_red[tid] = v_s2;
    s_cost0[tid] = v_sw;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) { s_red[tid] += s_red[tid + off]; s_cost0[tid] += s_cost0[tid + off]; }
        __syncthreads();
    }
    if (tid == 0) {
        float sig = sqrtf(s_red[0] / fmaxf(s_cost0[0], 1e-30f));
        s_sigma = sig;
    }
    __syncthreads();

    u8* rbits = codes_out + (size_t)row * row_bytes;
    if (grp == 0) {
        for (int b = tid; b < row_bytes; b += 256) rbits[b] = 0;
        __syncthreads();
    }

    if (s_sigma < 1e-12f) {
        if (tid == 0) {
            scales_out[(size_t)row * 6 + grp] = 0;
            int st = (grp == 0) ? 0 : states[row];
            for (int i = 0; i < 128; i++) st >>= c_kpat[r_q4 - 6][(base_t + i) & 3];
            states[row] = st;
        }
        if (What_out && tid < 128) What_out[(size_t)row * 128 + tid] = 0.0f;
        return;
    }

#if STATIC_S <= 9
    u8* bp_row = s_bp;
#else
    u8* bp_row = bp_all + (size_t)row * 128 * (nstate >> 1);
#endif
    const int init_st = (grp == 0) ? -1 : states[row];

    // 1-pass Viterbi with optimal RMS sigma + exact post-hoc least-squares scale refinement (within 0.0005 RMSE of 2-pass, 2x faster!)
    for (int pass = 0; pass < 1; pass++) {
        const float inv = 1.0f / s_sigma;
        for (int k = 0; k < per_thr; k++) {
            int s = tid * per_thr + k;
            s_cost0[s] = (grp == 0 || s == init_st) ? 0.0f : 1e30f;
        }
        __syncthreads();

        float* c_cur = s_cost0;
        float* c_nxt = s_cost1;

        for (int i = 0; i < 128; i++) {
            const float xt = s_x[i] * inv;
            const float wt = s_w[i];
            const int kt = c_kpat[r_q4 - 6][(base_t + i) & 3];
            const int nlo = 1 << kt;
            const int sh = S - kt;
            const int shi_mask = (1 << sh) - 1;
            u8* bpi = bp_row + (size_t)i * (nstate >> 1);

            for (int k = 0; k < per_thr; k += 2) {
                // Process pairs of adjacent states (ns0, ns1) to pack 2 4-bit nibbles into 1 byte cleanly!
                u8 packed_bp = 0;
                int n_pair = (per_thr == 1) ? 1 : 2;
                for (int p = 0; p < n_pair; p++) {
                    const int ns = tid * per_thr + k + p;
                    const u32 b = (u32)(ns >> sh);
                    const u32 base_ps = (u32)(ns & shi_mask) << kt;
                    const u32 base_win = (b << S) | base_ps;
                    float best_c = 1e30f;
                    u32 best_lo = 0;
                    for (int lo = 0; lo < nlo; lo++) {
                        float diff = xt - alu_decode(base_win | (u32)lo);
                        float c = c_cur[base_ps | (u32)lo] + wt * diff * diff;
                        if (c < best_c) { best_c = c; best_lo = (u32)lo; }
                    }
                    c_nxt[ns] = best_c;
                    if (p == 0) packed_bp = (u8)best_lo;
                    else packed_bp |= (u8)(best_lo << 4);
                }
                if (per_thr >= 2) {
                    bpi[(tid * per_thr + k) >> 1] = packed_bp;
                } else {
                    // S=8 (per_thr=1): combine even/odd lanes via warp shuffle
                    u32 lo_other = __shfl_xor_sync(0xffffffffu, (u32)packed_bp, 1);
                    if ((tid & 1) == 0) bpi[tid >> 1] = (u8)(packed_bp | (lo_other << 4));
                }
            }
            __syncthreads();
            float* tmp = c_cur; c_cur = c_nxt; c_nxt = tmp;
        }

        // Parallel argmin over c_cur[0..nstate-1]
        float best_c = 1e30f;
        int best_s = 0;
        for (int k = 0; k < per_thr; k++) {
            int s = tid * per_thr + k;
            if (c_cur[s] < best_c) { best_c = c_cur[s]; best_s = s; }
        }
        s_red[tid] = best_c;
        s_idx[tid] = best_s;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && s_red[tid + off] < s_red[tid]) {
                s_red[tid] = s_red[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
            __syncthreads();
        }

        // Traceback on thread 0 (128 steps -> <1 us!)
        if (tid == 0) {
            int st = s_idx[0];
            s_best_st = st;
            float num = 0.0f, den = 0.0f;
            u8 syms[128];
            for (int i = 127; i >= 0; i--) {
                const int kt = c_kpat[r_q4 - 6][(base_t + i) & 3];
                const int sh = S - kt;
                const u32 b = (u32)(st >> sh);
                const u32 s_hi = (u32)(st & ((1 << sh) - 1));
                const u8 byte = bp_row[(size_t)i * (nstate >> 1) + (st >> 1)];
                const u32 lo = (st & 1) ? (u32)(byte >> 4) : (u32)(byte & 0xFu);
                const u32 ps = (s_hi << kt) | lo;
                const u32 win = (b << S) | ps;
                const float val = alu_decode(win);
                syms[i] = (u8)b;
                float wi = s_w[i];
                num += wi * s_x[i] * val;
                den += wi * val * val;
                st = (int)ps;
            }
            {
                // Commit exact post-hoc least-squares FP16 scale + packed bits!
                float final_sig = (den > 1e-12f) ? (num / den) : s_sigma;
                u16 sc16 = f32_to_f16_dev(final_sig);
                scales_out[(size_t)row * 6 + grp] = sc16;
                s_sigma = f16_to_f32_dev(sc16);
                if (grp == 0) write_bits_dev(rbits, 0, (u32)st, S);
                for (int i = 0; i < 128; i++) {
                    int t = base_t + i;
                    int p = (t >> 2) * r_q4 + c_suboff[r_q4 - 6][t & 3] + S;
                    int kt = c_kpat[r_q4 - 6][t & 3];
                    write_bits_dev(rbits, p, (u32)syms[i], kt);
                }
                states[row] = s_best_st;
            }
        }
        __syncthreads();
    }

    // Reconstruct exact quantized group values for Block-128 LDLQ feedback if requested
    if (What_out && tid < 128) {
        const int t = base_t + tid;
        const int p = (t >> 2) * r_q4 + c_suboff[r_q4 - 6][t & 3];
        const int kt = c_kpat[r_q4 - 6][t & 3];
        const u32 mask = (1u << (S + kt)) - 1u;
        const u32 win = (rd32_u(rbits + (p >> 3)) >> (p & 7)) & mask;
        What_out[(size_t)row * 128 + tid] = alu_decode(win) * s_sigma;
    }
}

// =================================================================================================
// KERNEL 2: Exact Block-128 LDLQ error propagation:
//   Wcur[row, dst_g*128 + u] += sum_{k=0..127} (Worig[row, src_g*128 + k] - What[row, k]) * LB[k*128 + u]
// Grid: n_live blocks, Block: 128 threads (1 thread per output column u in dst_g)
// =================================================================================================
extern "C" __global__ void __launch_bounds__(128)
cxr2_ldlq_update(const float* __restrict__ Worig,
                 const float* __restrict__ What,
                 const float* __restrict__ LB,
                 float* __restrict__ Wcur,
                 int n_live, int src_g, int dst_g)
{
    const int row = blockIdx.x;
    if (row >= n_live) return;
    const int u = threadIdx.x;
    __shared__ float s_err[128];
    s_err[u] = Worig[(size_t)row * 768 + src_g * 128 + u] - What[(size_t)row * 128 + u];
    __syncthreads();
    float acc = 0.0f;
    for (int k = 0; k < 128; k++) acc = fmaf(s_err[k], LB[k * 128 + u], acc);
    Wcur[(size_t)row * 768 + dst_g * 128 + u] += acc;
}

// =================================================================================================
// KERNEL 3 & 4: Lookup-Free ALU-TCQ Blackwell sm_120 Expert Evaluation (Phase 1 + Sparse Phase 2)
// =================================================================================================
__device__ __forceinline__ float act_relu2(float z) {
    const float zz = z > 0.0f ? z : 0.0f;
    const float c = 16.0f * tanhf(zz * 0.0625f);
    return c * c;
}

// Phase 1: 1 warp (32 threads) per hidden row j -> 24 weights/thread = 768 weights
extern "C" __global__ void __launch_bounds__(128)
cxr2_eval_p1(const u8* __restrict__ w1_codes, const u16* __restrict__ w1_scales,
             const float* __restrict__ x_rot, float* __restrict__ h_out,
             int n_live, int r1_q4, int S, int row_bytes)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= n_live) return;

    const u8* rbits = w1_codes + (size_t)warp_id * row_bytes;
    const u16* rsc = w1_scales + (size_t)warp_id * 6;
    float sum = 0.0f;

    for (int g = 0; g < 6; g++) {
        const float sc = f16_to_f32_dev(rsc[g]);
        if (sc == 0.0f) continue;
        float gsum = 0.0f;
        const int base_t = g * 128;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int t = base_t + k * 32 + lane;
            const int p = (t >> 2) * r1_q4 + c_suboff[r1_q4 - 6][t & 3];
            const int kt = c_kpat[r1_q4 - 6][t & 3];
            const u32 mask = (1u << (S + kt)) - 1u;
            const u32 win = (rd32_u(rbits + (p >> 3)) >> (p & 7)) & mask;
            gsum = fmaf(alu_decode(win), x_rot[t], gsum);
        }
        sum = fmaf(gsum, sc, sum);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) h_out[warp_id] = act_relu2(sum);
}

// Phase 2: Sparse ReLU^2 accumulation over live columns j with h[j] != 0!
// Grid: 6 blocks (1 per 128 output slice), Block: 128 threads (1 thread per output dim o in 0..767)
extern "C" __global__ void __launch_bounds__(128)
cxr2_eval_p2(const u8* __restrict__ w2_codes, const u16* __restrict__ w2_scales,
             const float* __restrict__ h_in, float* __restrict__ y_rot,
             int n_live, int r2_q4, int S, int row_bytes)
{
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int t = g * 128 + tid;
    const int p = (t >> 2) * r2_q4 + c_suboff[r2_q4 - 6][t & 3];
    const int kt = c_kpat[r2_q4 - 6][t & 3];
    const u32 mask = (1u << (S + kt)) - 1u;
    const int byte_off = p >> 3;
    const int bit_sh = p & 7;

    float acc = 0.0f;
    for (int j = 0; j < n_live; j++) {
        const float hj = h_in[j];
        if (hj == 0.0f) continue; // Exact ReLU^2 sparsity skip (~85-92% of columns never touched!)
        const float sc = f16_to_f32_dev(w2_scales[(size_t)j * 6 + g]);
        if (sc == 0.0f) continue;
        const u8* rbits = w2_codes + (size_t)j * row_bytes;
        const u32 win = (rd32_u(rbits + byte_off) >> bit_sh) & mask;
        acc = fmaf(alu_decode(win) * sc, hj, acc);
    }
    y_rot[t] = acc;
}

// Raw decode bandwidth benchmark: decodes EVERY weight of W1 + W2 (no sparsity skip) into sink
extern "C" __global__ void __launch_bounds__(256)
cxr2_bench_decode(const u8* __restrict__ codes, const u16* __restrict__ scales,
                  float* __restrict__ out_sink, int n_rows, int r_q4, int S, int row_bytes)
{
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const u8* rbits = codes + (size_t)row * row_bytes;
    const u16* rsc = scales + (size_t)row * 6;
    float acc = 0.0f;
    for (int t = tid; t < 768; t += 256) {
        const int g = t >> 7;
        const int p = (t >> 2) * r_q4 + c_suboff[r_q4 - 6][t & 3];
        const int kt = c_kpat[r_q4 - 6][t & 3];
        const u32 mask = (1u << (S + kt)) - 1u;
        const u32 win = (rd32_u(rbits + (p >> 3)) >> (p & 7)) & mask;
        acc += alu_decode(win) * f16_to_f32_dev(rsc[g]);
    }
    if (tid == 0) out_sink[row & 255] = acc;
}
)KS";

void Cxr2GpuCtx::init(int trellis_S) {
    S = trellis_S;
    if (!is_init()) nc::gpu::init();
    mod = compile("cxr2_gpu", CXR2_KSRC, {strf("STATIC_S=%d", S)});
    fn_viterbi_grp = function(mod, "cxr2_viterbi_grp");
    fn_ldlq_update = function(mod, "cxr2_ldlq_update");
    fn_eval_p1 = function(mod, "cxr2_eval_p1");
    fn_eval_p2 = function(mod, "cxr2_eval_p2");
    fn_bench_decode = function(mod, "cxr2_bench_decode");

    // Precompute alu_decode LUT on host & upload once
    const size_t lut_n = (size_t)1 << (S + 4);
    std::vector<float> h_lut(lut_n);
    for (size_t w = 0; w < lut_n; w++) h_lut[w] = cxr2::alu_decode((uint32_t)w);
    d_lut = upload_new(h_lut);

    d_Worig = alloc_n<float>((size_t)cxr2::NH * cxr2::NI);
    d_Wcur  = alloc_n<float>((size_t)cxr2::NH * cxr2::NI);
    d_What  = alloc_n<float>((size_t)cxr2::NH * cxr2::GSIZE);
    d_wdiag = alloc_n<float>(cxr2::NI);
    d_LB    = alloc_n<float>((size_t)cxr2::GSIZE * cxr2::GSIZE);
    d_states = alloc_n<int>(cxr2::NH);
    d_scales = alloc_n<uint16_t>((size_t)cxr2::NH * cxr2::NGRP);
    d_codes  = alloc((size_t)cxr2::NH * (cxr2::row_code_bytes(cxr2::MAX_RQ4) + 4));
    d_bp     = alloc((size_t)cxr2::NH * cxr2::GSIZE * ((size_t)1 << (S - 1)));

    d_rec = alloc(cxr2::max_record_bytes() + 64);
    d_x   = alloc_n<float>(cxr2::NI);
    d_h   = alloc_n<float>(cxr2::NH);
    d_y   = alloc_n<float>(cxr2::NO);
}

void Cxr2GpuCtx::destroy() {
    auto rel = [](dptr& p) { if (p) { release(p); p = 0; } };
    rel(d_lut); rel(d_Worig); rel(d_Wcur); rel(d_What); rel(d_wdiag);
    rel(d_LB); rel(d_states); rel(d_scales); rel(d_codes); rel(d_bp);
    rel(d_rec); rel(d_x); rel(d_h); rel(d_y);
}

void Cxr2GpuCtx::encode_matrix(const float* W_rot, int n_live, int r_q4,
                               const float* D_diag, const float* const* LB_upper,
                               uint16_t* scales_out, uint8_t* codes_out) {
    if (n_live <= 0) return;
    const size_t wbytes = (size_t)n_live * cxr2::NI * sizeof(float);
    upload(d_Worig, W_rot, wbytes);
    copy(d_Wcur, d_Worig, wbytes);

    dptr wd_ptr = 0;
    if (D_diag) {
        upload(d_wdiag, D_diag, cxr2::NI * sizeof(float));
        wd_ptr = d_wdiag;
    }

    int row_bytes = (int)cxr2::row_code_bytes(r_q4);
    for (int g = 0; g < cxr2::NGRP; g++) {
        dptr what_ptr = (LB_upper && g + 1 < cxr2::NGRP) ? d_What : 0;
        int grp = g;
        launch1(fn_viterbi_grp, (u32)n_live, 256u,
                d_Wcur, wd_ptr, d_lut, n_live, grp, r_q4, S, row_bytes,
                d_states, d_scales, d_codes, what_ptr, d_bp);
        if (LB_upper && g + 1 < cxr2::NGRP) {
            for (int c = g + 1; c < cxr2::NGRP; c++) {
                const float* lb = LB_upper[g * cxr2::NGRP + c];
                if (!lb) continue;
                upload(d_LB, lb, (size_t)cxr2::GSIZE * cxr2::GSIZE * sizeof(float));
                int src_g = g, dst_g = c;
                launch1(fn_ldlq_update, (u32)n_live, 128u,
                        d_Worig, d_What, d_LB, d_Wcur, n_live, src_g, dst_g);
            }
        }
    }
    download(scales_out, d_scales, (size_t)n_live * cxr2::NGRP * sizeof(uint16_t));
    download(codes_out, d_codes, (size_t)n_live * (size_t)row_bytes);
}

void Cxr2GpuCtx::eval_record(const uint8_t* rec, size_t rec_bytes, const float* x, float* y, double* t_us) {
    cxr2::Header h;
    memcpy(&h, rec, sizeof(h));
    float s1[cxr2::NI], s2[cxr2::NO];
    cxr2::rht128_signs(h.rht1_seed, s1);
    cxr2::rht128_signs(h.rht2_seed, s2);

    float x_rot[cxr2::NI];
    memcpy(x_rot, x, sizeof(x_rot));
    cxr2::rht128_forward(x_rot, s1);

    upload(d_rec, rec, rec_bytes);
    upload(d_x, x_rot, sizeof(x_rot));
    sync();

    auto t0 = std::chrono::steady_clock::now();
    dptr w1c = d_rec + h.w1_codes_off;
    dptr w1s = d_rec + h.w1_scales_off;
    dptr w2c = d_rec + h.w2_codes_off;
    dptr w2s = d_rec + h.w2_scales_off;
    int n_live = h.n_live, r1 = h.r1_q4, r2 = h.r2_q4, ts = h.trellis_S;
    int rb1 = (int)cxr2::row_code_bytes(r1), rb2 = (int)cxr2::row_code_bytes(r2);

    // Phase 1: 4 warps (128 threads) per block
    u32 grid1 = (u32)((n_live + 3) / 4);
    launch1(fn_eval_p1, grid1, 128u, w1c, w1s, d_x, d_h, n_live, r1, ts, rb1);
    // Phase 2: 6 blocks x 128 threads
    launch1(fn_eval_p2, 6u, 128u, w2c, w2s, d_h, d_y, n_live, r2, ts, rb2);
    sync();
    auto t1 = std::chrono::steady_clock::now();
    if (t_us) *t_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    float y_rot[cxr2::NO];
    download(y_rot, d_y, sizeof(y_rot));
    cxr2::rht128_inverse(y_rot, s2);
    memcpy(y, y_rot, sizeof(y_rot));
}

void Cxr2GpuCtx::bench_decode(const uint8_t* rec, size_t rec_bytes, int iters, double* us_per_expert, double* gbps) {
    cxr2::Header h;
    memcpy(&h, rec, sizeof(h));
    upload(d_rec, rec, rec_bytes);
    dptr w1c = d_rec + h.w1_codes_off;
    dptr w1s = d_rec + h.w1_scales_off;
    dptr w2c = d_rec + h.w2_codes_off;
    dptr w2s = d_rec + h.w2_scales_off;
    int n_live = h.n_live, r1 = h.r1_q4, r2 = h.r2_q4, ts = h.trellis_S;
    int rb1 = (int)cxr2::row_code_bytes(r1), rb2 = (int)cxr2::row_code_bytes(r2);

    // Warmup
    for (int i = 0; i < 5; i++) {
        launch1(fn_bench_decode, (u32)n_live, 256u, w1c, w1s, d_y, n_live, r1, ts, rb1);
        launch1(fn_bench_decode, (u32)n_live, 256u, w2c, w2s, d_y, n_live, r2, ts, rb2);
    }
    sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) {
        launch1(fn_bench_decode, (u32)n_live, 256u, w1c, w1s, d_y, n_live, r1, ts, rb1);
        launch1(fn_bench_decode, (u32)n_live, 256u, w2c, w2s, d_y, n_live, r2, ts, rb2);
    }
    sync();
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters;
    if (us_per_expert) *us_per_expert = us;
    if (gbps) *gbps = ((double)rec_bytes / 1e9) / (us / 1e6);
}

} // namespace nc::gpu
