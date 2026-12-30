// cxr2.cpp — CXR2 codec implementation (encoder, decoder, validator, scalar evaluator).
#include "cxr2.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nc::cxr2 {

namespace {

// Exact clamped ReLU^2 activation matching Mistral 5 Nano (clamp = 16, tc = 2 / clamp)
inline float relu2_clamped_act(float z, float tc, float clamp) {
    const float zz = z > 0.0f ? z : 0.0f;
    float a = zz * tc;
    a = a < 40.0f ? a : 40.0f;
    const float na = 0.0f - a;
    const float n = std::nearbyint(na * 1.44269504088896341f);
    float r = std::fma(-n, 0.693145751953125f, na);
    r = std::fma(-n, 1.428606765330187e-06f, r);
    float q = 1.0f / 5040;
    q = std::fma(q, r, 1.0f / 720);
    q = std::fma(q, r, 1.0f / 120);
    q = std::fma(q, r, 1.0f / 24);
    q = std::fma(q, r, 1.0f / 6);
    q = std::fma(q, r, 0.5f);
    const float rr = r * r;
    const float p = std::fma(rr, q, r);
    const float s = std::ldexp(1.0f, (int)n);
    const float em1 = std::fma(s, p, s - 1.0f);
    const float t = (0.0f - em1) / (2.0f + em1);
    const float cc = t * clamp;
    return cc * cc;
}

inline u32 splitmix32(u32& s) {
    u32 z = (s += 0x9e3779b9u);
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}

inline u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }

inline void fwht128(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; j++) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; i++) x[i] *= inv;
}

inline void write_bits(u8* buf, int bit_pos, u32 val, int nbits) {
    for (int i = 0; i < nbits; i++) {
        if ((val >> i) & 1u) {
            int p = bit_pos + i;
            buf[p >> 3] |= (u8)(1u << (p & 7));
        }
    }
}

// Lazy per-S cache of alu_decode(win) used ONLY to accelerate offline Viterbi encoding
const std::vector<float>& encode_lut(int S) {
    static std::vector<float> lut8, lut9, lut10;
    auto init = [](std::vector<float>& v, int s) -> const std::vector<float>& {
        if (v.empty()) {
            size_t n = (size_t)1 << (s + 4);
            v.resize(n);
            for (u32 w = 0; w < (u32)n; w++) v[w] = alu_decode(w);
        }
        return v;
    };
    if (S == 8) return init(lut8, 8);
    if (S == 9) return init(lut9, 9);
    return init(lut10, 10);
}

} // namespace

u16 f32_to_f16(float f) {
    u32 x; memcpy(&x, &f, 4);
    u32 sign = (x >> 16) & 0x8000u;
    int exp = ((int)((x >> 23) & 0xFFu)) - 127 + 15;
    u32 mant = x & 0x7FFFFFu;
    if (exp <= 0) return (u16)sign;
    if (exp >= 31) return (u16)(sign | 0x7BFFu);
    u32 r = (mant + 0x1000u) >> 13;
    if (r == 0x400u) { r = 0; exp++; if (exp >= 31) return (u16)(sign | 0x7BFFu); }
    return (u16)(sign | ((u32)exp << 10) | r);
}

float f16_to_f32(u16 h) {
    u32 sign = ((u32)h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) { float f; memcpy(&f, &sign, 4); return f; }
        float v = std::ldexp((float)mant, -24);
        return sign ? -v : v;
    }
    u32 x = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; memcpy(&f, &x, 4); return f;
}

void rht128_signs(u32 seed, float signs[NI]) {
    u32 st = seed;
    for (int i = 0; i < NI; i++) signs[i] = (splitmix32(st) & 1u) ? 1.0f : -1.0f;
}

void rht128_forward(float* v, const float signs[NI]) {
    for (int i = 0; i < NI; i++) v[i] *= signs[i];
    for (int g = 0; g < NGRP; g++) fwht128(v + g * GSIZE);
}

void rht128_inverse(float* v, const float signs[NI]) {
    for (int g = 0; g < NGRP; g++) fwht128(v + g * GSIZE);
    for (int i = 0; i < NI; i++) v[i] *= signs[i];
}

void decode_row_scalar(const u8* row_bits, const u16 scales[NGRP], int r_q4, int S, float out[NI]) {
    for (int g = 0; g < NGRP; g++) {
        const float sc = f16_to_f32(scales[g]);
        const int base_t = g * GSIZE;
        if (sc == 0.0f) {
            memset(out + base_t, 0, sizeof(float) * GSIZE);
            continue;
        }
        for (int i = 0; i < GSIZE; i++) {
            const int t = base_t + i;
            const int p = bit_off(r_q4, t);
            const int kt = k_for_step(r_q4, t);
            const u32 mask = (1u << (S + kt)) - 1u;
            const u32 win = (rd32(row_bits + (p >> 3)) >> (p & 7)) & mask;
            out[t] = alu_decode(win) * sc;
        }
    }
}

void encode_row_viterbi(const float x[NI], int r_q4, int S, u16 scales[NGRP], u8* row_bits,
                        const float* w_diag, float* q_out) {
    const int nstate = 1 << S;
    const auto& lut = encode_lut(S);
    const size_t rbytes = row_code_bytes(r_q4);
    memset(row_bits, 0, rbytes);

    std::vector<u8> bp_lo((size_t)GSIZE * nstate);
    std::vector<float> cost_cur(nstate), cost_nxt(nstate);
    int cur_state = -1; // -1 for g==0 (free initial state), fixed >=0 for g>0

    for (int g = 0; g < NGRP; g++) {
        const int base_t = g * GSIZE;
        const float* xg = x + base_t;
        const float* wg = w_diag ? (w_diag + base_t) : nullptr;

        double s2 = 0.0, sw = 0.0;
        for (int i = 0; i < GSIZE; i++) {
            double wi = wg ? (double)wg[i] : 1.0;
            s2 += wi * (double)xg[i] * xg[i];
            sw += wi;
        }
        float sigma = (float)std::sqrt(s2 / std::max(sw, 1e-30));
        if (sigma < 1e-12f) {
            scales[g] = 0;
            // Keep state flowing cleanly through zero symbols
            if (g == 0) {
                cur_state = 0;
                write_bits(row_bits, 0, 0, S);
            }
            for (int i = 0; i < GSIZE; i++) {
                const int kt = k_for_step(r_q4, base_t + i);
                cur_state >>= kt;
                if (q_out) q_out[base_t + i] = 0.0f;
            }
            continue;
        }

        u8 best_sym[GSIZE];
        int best_s0 = 0, best_send = 0;

        for (int pass = 0; pass < 2; pass++) {
            const float inv = 1.0f / sigma;
            if (g == 0) {
                std::fill(cost_cur.begin(), cost_cur.end(), 0.0f);
            } else {
                std::fill(cost_cur.begin(), cost_cur.end(), 1e30f);
                cost_cur[(size_t)cur_state] = 0.0f;
            }

            for (int i = 0; i < GSIZE; i++) {
                const int t = base_t + i;
                const float xt = xg[i] * inv;
                const float wt = wg ? wg[i] : 1.0f;
                const int kt = k_for_step(r_q4, t);
                const int nlo = 1 << kt;
                const int sh = S - kt;
                const int shi_mask = (1 << sh) - 1;
                u8* bpi = bp_lo.data() + (size_t)i * nstate;

                // Right-shift recurrence: next_s = (prev_s >> kt) | (b << (S - kt)), win = prev_s | (b << S)
                // Given next_s: b = next_s >> (S - kt), s_hi = next_s & shi_mask, prev_s = (s_hi << kt) | lo
                for (int ns = 0; ns < nstate; ns++) {
                    const u32 b = (u32)(ns >> sh);
                    const u32 base_ps = (u32)(ns & shi_mask) << kt;
                    const u32 base_win = (b << S) | base_ps;
                    float best_c = 1e30f;
                    u8 best_lo = 0;
                    for (int lo = 0; lo < nlo; lo++) {
                        const float c0 = cost_cur[(size_t)(base_ps | (u32)lo)];
                        const float diff = xt - lut[(size_t)(base_win | (u32)lo)];
                        const float c = c0 + wt * diff * diff;
                        if (c < best_c) { best_c = c; best_lo = (u8)lo; }
                    }
                    cost_nxt[(size_t)ns] = best_c;
                    bpi[ns] = best_lo;
                }
                cost_cur.swap(cost_nxt);
            }

            int st = 0;
            for (int s = 1; s < nstate; s++) if (cost_cur[(size_t)s] < cost_cur[(size_t)st]) st = s;
            best_send = st;

            double num = 0.0, den = 0.0;
            for (int i = GSIZE - 1; i >= 0; i--) {
                const int t = base_t + i;
                const int kt = k_for_step(r_q4, t);
                const int sh = S - kt;
                const u32 b = (u32)(st >> sh);
                const u32 s_hi = (u32)(st & ((1 << sh) - 1));
                const u32 lo = (u32)bp_lo[(size_t)i * nstate + (size_t)st];
                const u32 ps = (s_hi << kt) | lo;
                const u32 win = (b << S) | ps;
                const float val = lut[(size_t)win];
                best_sym[i] = (u8)b;
                double wi = wg ? (double)wg[i] : 1.0;
                num += wi * (double)xg[i] * val;
                den += wi * (double)val * val;
                st = (int)ps;
            }
            best_s0 = st;
            if (den > 1e-12) sigma = (float)(num / den);
        }

        const u16 sc16 = f32_to_f16(sigma);
        scales[g] = sc16;
        if (g == 0) write_bits(row_bits, 0, (u32)best_s0, S);
        for (int i = 0; i < GSIZE; i++) {
            const int t = base_t + i;
            const int p = bit_off(r_q4, t) + S;
            const int kt = k_for_step(r_q4, t);
            write_bits(row_bits, p, (u32)best_sym[i], kt);
        }
        cur_state = best_send;

        if (q_out) {
            const float sc = f16_to_f32(sc16);
            for (int i = 0; i < GSIZE; i++) {
                const int t = base_t + i;
                const int p = bit_off(r_q4, t);
                const int kt = k_for_step(r_q4, t);
                const u32 mask = (1u << (S + kt)) - 1u;
                const u32 win = (rd32(row_bits + (p >> 3)) >> (p & 7)) & mask;
                q_out[t] = alu_decode(win) * sc;
            }
        }
    }
}

size_t pack_record(const u64 mask[64], int n_live, int S, int r1_q4, int r2_q4,
                   u32 rht1_seed, u32 rht2_seed,
                   const u16* w1_scales, const u8* w1_codes,
                   const u16* w2_scales, const u8* w2_codes,
                   u8* out_buf) {
    Layout L = compute_layout(n_live, r1_q4, r2_q4);
    memset(out_buf, 0, L.total_bytes);

    Header h{};
    h.magic = MAGIC;
    h.layout_version = LAYOUT_VERSION;
    h.header_bytes = sizeof(Header);
    h.total_bytes = L.total_bytes;
    h.n_live = (u16)n_live;
    h.n_dead = (u16)(NH - n_live);
    h.codec_id = CODEC_ALU_TCQ;
    h.trellis_S = (u8)S;
    h.r1_q4 = (u8)r1_q4;
    h.r2_q4 = (u8)r2_q4;
    h.rht1_seed = rht1_seed;
    h.rht2_seed = rht2_seed;
    h.w1_scales_off = L.w1_scales_off;
    h.w1_codes_off = L.w1_codes_off;
    h.w2_scales_off = L.w2_scales_off;
    h.w2_codes_off = L.w2_codes_off;

    memcpy(out_buf, &h, sizeof(h));
    memcpy(out_buf + MASK_OFF, mask, 64 * sizeof(u64));
    if (n_live > 0) {
        memcpy(out_buf + L.w1_scales_off, w1_scales, (size_t)n_live * NGRP * sizeof(u16));
        memcpy(out_buf + L.w1_codes_off, w1_codes, (size_t)n_live * row_code_bytes(r1_q4));
        memcpy(out_buf + L.w2_scales_off, w2_scales, (size_t)n_live * NGRP * sizeof(u16));
        memcpy(out_buf + L.w2_codes_off, w2_codes, (size_t)n_live * row_code_bytes(r2_q4));
    }
    return L.total_bytes;
}

bool validate(const u8* rec, size_t len, std::string* why) {
    auto fail = [&](const char* m) { if (why) *why = m; return false; };
    if (len < DATA_OFF) return fail("cxr2: record shorter than header + mask");
    Header h;
    memcpy(&h, rec, sizeof(h));
    if (h.magic != MAGIC) return fail("cxr2: bad magic");
    if (h.layout_version != LAYOUT_VERSION) return fail("cxr2: bad layout version");
    if (h.header_bytes != 64) return fail("cxr2: bad header_bytes");
    if (h.codec_id != CODEC_ALU_TCQ) return fail("cxr2: unknown codec_id");
    if (h.trellis_S < MIN_S || h.trellis_S > MAX_S) return fail("cxr2: trellis_S out of range [8..10]");
    if (h.r1_q4 < MIN_RQ4 || h.r1_q4 > MAX_RQ4) return fail("cxr2: r1_q4 out of range [6..14]");
    if (h.r2_q4 < MIN_RQ4 || h.r2_q4 > MAX_RQ4) return fail("cxr2: r2_q4 out of range [6..14]");
    if ((int)h.n_live + (int)h.n_dead != NH) return fail("cxr2: n_live + n_dead != 4096");
    for (u32 v : h.reserved) if (v != 0) return fail("cxr2: reserved header fields not zero");

    Layout L = compute_layout(h.n_live, h.r1_q4, h.r2_q4);
    if (h.total_bytes != L.total_bytes || h.total_bytes > len || (h.total_bytes % 64) != 0)
        return fail("cxr2: total_bytes mismatch");
    if (h.w1_scales_off != L.w1_scales_off || h.w1_codes_off != L.w1_codes_off ||
        h.w2_scales_off != L.w2_scales_off || h.w2_codes_off != L.w2_codes_off)
        return fail("cxr2: section offsets mismatch");

    int cnt = 0;
    for (int u = 0; u < 64; u++) {
        u64 m; memcpy(&m, rec + MASK_OFF + 8 * u, 8);
        cnt += __builtin_popcountll(m);
    }
    if (cnt != h.n_live) return fail("cxr2: mask popcount != n_live");

    // Verify tail guard + padding bytes are zero
    auto check_zero = [&](size_t a, size_t b) {
        for (size_t p = a; p < b; p++) if (rec[p] != 0) return false;
        return true;
    };
    if (!check_zero(L.w1_scales_off + (size_t)h.n_live * NGRP * 2, L.w1_codes_off))
        return fail("cxr2: w1_scales padding not zero");
    if (!check_zero(L.w1_codes_off + (size_t)h.n_live * row_code_bytes(h.r1_q4), L.w2_scales_off))
        return fail("cxr2: w1_codes tail padding not zero");
    if (!check_zero(L.w2_scales_off + (size_t)h.n_live * NGRP * 2, L.w2_codes_off))
        return fail("cxr2: w2_scales padding not zero");
    if (!check_zero(L.w2_codes_off + (size_t)h.n_live * row_code_bytes(h.r2_q4), L.total_bytes))
        return fail("cxr2: w2_codes tail padding not zero");
    return true;
}

void decode_weights_unrotated(const u8* rec, std::vector<int>& live_idx,
                              std::vector<float>& W1, std::vector<float>& W2T) {
    Header h; memcpy(&h, rec, sizeof(h));
    live_idx.clear();
    live_idx.reserve(h.n_live);
    for (int u = 0; u < 64; u++) {
        u64 m; memcpy(&m, rec + MASK_OFF + 8 * u, 8);
        for (int k = 0; k < 64; k++) if ((m >> k) & 1ull) live_idx.push_back(64 * u + k);
    }
    W1.resize((size_t)h.n_live * NI);
    W2T.resize((size_t)h.n_live * NO);

    float s1[NI], s2[NO];
    rht128_signs(h.rht1_seed, s1);
    rht128_signs(h.rht2_seed, s2);

    const u16* w1s = (const u16*)(rec + h.w1_scales_off);
    const u8*  w1c = rec + h.w1_codes_off;
    const u16* w2s = (const u16*)(rec + h.w2_scales_off);
    const u8*  w2c = rec + h.w2_codes_off;
    const size_t rb1 = row_code_bytes(h.r1_q4);
    const size_t rb2 = row_code_bytes(h.r2_q4);

    for (int j = 0; j < h.n_live; j++) {
        float* r1 = W1.data() + (size_t)j * NI;
        decode_row_scalar(w1c + (size_t)j * rb1, w1s + (size_t)j * NGRP, h.r1_q4, h.trellis_S, r1);
        rht128_inverse(r1, s1);

        float* r2 = W2T.data() + (size_t)j * NO;
        decode_row_scalar(w2c + (size_t)j * rb2, w2s + (size_t)j * NGRP, h.r2_q4, h.trellis_S, r2);
        rht128_inverse(r2, s2);
    }
}

void eval_scalar(const u8* rec, const float* x, float* y) {
    Header h; memcpy(&h, rec, sizeof(h));
    float s1[NI], s2[NO];
    rht128_signs(h.rht1_seed, s1);
    rht128_signs(h.rht2_seed, s2);

    // 1. Rotate input x ONCE: x_rot = H_in x
    float x_rot[NI];
    memcpy(x_rot, x, sizeof(x_rot));
    rht128_forward(x_rot, s1);

    float y_rot[NO] = {};
    const u16* w1s = (const u16*)(rec + h.w1_scales_off);
    const u8*  w1c = rec + h.w1_codes_off;
    const u16* w2s = (const u16*)(rec + h.w2_scales_off);
    const u8*  w2c = rec + h.w2_codes_off;
    const size_t rb1 = row_code_bytes(h.r1_q4);
    const size_t rb2 = row_code_bytes(h.r2_q4);
    const float clamp = 16.0f, tc = 2.0f / clamp;

    float wbuf[NI];
    for (int j = 0; j < h.n_live; j++) {
        decode_row_scalar(w1c + (size_t)j * rb1, w1s + (size_t)j * NGRP, h.r1_q4, h.trellis_S, wbuf);
        float z = 0.0f;
        for (int i = 0; i < NI; i++) z += wbuf[i] * x_rot[i];
        const float a = relu2_clamped_act(z, tc, clamp);
        if (a != 0.0f) {
            // ReLU^2 sparsity: ONLY decode W2 column j when activation a > 0! (~85-92% of W2 columns skipped!)
            decode_row_scalar(w2c + (size_t)j * rb2, w2s + (size_t)j * NGRP, h.r2_q4, h.trellis_S, wbuf);
            for (int o = 0; o < NO; o++) y_rot[o] += wbuf[o] * a;
        }
    }

    // 2. Inverse RHT-128 on output ONCE: y = H_out^T y_rot
    rht128_inverse(y_rot, s2);
    memcpy(y, y_rot, sizeof(y_rot));
}

} // namespace nc::cxr2
