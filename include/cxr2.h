// cxr2.h — CXR2 ultra-low-bit routed expert record (layout version 2):
//   * Exact CXR1 dead-unit pruning (drops hidden units whose W2 column has only +-0 codes: 0.000 KLD)
//   * Deterministic block Walsh-Hadamard rotation (RHT-128) along the 768-dim axis of BOTH W1 (input)
//     and W2 (output), preserving 100% of dead-unit pruning AND 100% of runtime ReLU^2 column sparsity!
//   * Lookup-free ALU Bitshift Trellis Coded Quantization (ALU-TCQ, S in {8, 9, 10} overlap states,
//     continuous right-shift bitstream per 768-element row/column, pure-ALU hash + rsqrt Gaussian
//     inverse-CDF transfer -> 100% parallel random-access decode, zero LUTs, memory-bandwidth bound
//     on both AVX-512 and Blackwell sm_120!).
//   * Asymmetric per-matrix code rate r1_q4, r2_q4 in [6..14] (1.50 .. 3.50 bpw in 0.25 bpw steps)
//     to exploit ReLU^2 W1/W2 sensitivity asymmetry and per-expert rate-distortion mixed precision.
//
// ---------------------------------------------------------------------------------------------------------------
// BINARY LAYOUT (all offsets in bytes from record start; 64-byte aligned; little-endian)
//   [0, 64)                      Header (64 B)
//   [64, 576)                    live mask: u64 mask[64] (bit k of word u = unit 64u + k is live)
//   [w1_scales_off, ...)         W1 FP16 group scales: u16[n_live * 6], padded to 64 B
//   [w1_codes_off,  ...)         W1 packed bitstreams: n_live rows, each (24 * r1_q4 + 2) bytes,
//                                + 4 bytes tail guard, padded to 64 B
//   [w2_scales_off, ...)         W2 FP16 group scales: u16[n_live * 6], padded to 64 B
//   [w2_codes_off,  ...)         W2 packed bitstreams: n_live columns (each length 768), each
//                                (24 * r2_q4 + 2) bytes, + 4 bytes tail guard, padded to 64 B = total_bytes
//
// BITSTREAM FORMAT (per 768-element vector, LSB-first):
//   Bits [0 .. S-1]          = initial trellis state s_0 (u16 in low bits of bytes [0..1])
//   Bits [S + bit_off(t) ..] = k_t new bits for weight t = 0..767, where:
//     k_t = K_PAT[r_q4 - 6][t & 3], sum over 4 consecutive steps = r_q4 bits.
//     bit_off(t) = (t >> 2) * r_q4 + SUB_OFF[r_q4 - 6][t & 3].
//   Decode of weight t is 100% random-access and branchless:
//     p   = bit_off(t)
//     win = (rd32(row_bits + (p >> 3)) >> (p & 7)) & ((1u << (S + k_t)) - 1u)
//     w_t = alu_decode(win) * f16_to_f32(scale[t >> 7])
// ---------------------------------------------------------------------------------------------------------------
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nc::cxr2 {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 MAGIC = 0x32525843u;     // bytes "CXR2"
constexpr u16 LAYOUT_VERSION = 2;
constexpr u8  CODEC_ALU_TCQ = 1;
constexpr int NI = 768, NH = 4096, NO = 768, GSIZE = 128, NGRP = 6;
constexpr u32 MASK_OFF = 64, DATA_OFF = 576;
constexpr int MIN_RQ4 = 6, MAX_RQ4 = 14; // 1.50 .. 3.50 bpw
constexpr int MIN_S = 8, MAX_S = 10;     // 256, 512, 1024 trellis states

#pragma pack(push, 1)
struct Header {
    u32 magic;            //  0 MAGIC ("CXR2")
    u16 layout_version;   //  4 LAYOUT_VERSION (2)
    u16 header_bytes;     //  6 64
    u32 total_bytes;      //  8 record length (multiple of 64)
    u16 n_live;           // 12 live units (0 .. 4096)
    u16 n_dead;           // 14 4096 - n_live
    u8  codec_id;         // 16 CODEC_ALU_TCQ (1)
    u8  trellis_S;        // 17 8, 9, or 10
    u8  r1_q4;            // 18 W1 rate * 4 (6..14)
    u8  r2_q4;            // 19 W2 rate * 4 (6..14)
    u32 rht1_seed;        // 20 SplitMix32 seed for W1 input RHT-128 sign vector
    u32 rht2_seed;        // 24 SplitMix32 seed for W2 output RHT-128 sign vector
    u32 w1_scales_off;    // 28 offset of W1 FP16 scales [n_live * 6]
    u32 w1_codes_off;     // 32 offset of W1 packed bitstreams
    u32 w2_scales_off;    // 36 offset of W2 FP16 scales [n_live * 6]
    u32 w2_codes_off;     // 40 offset of W2 packed bitstreams
    u32 reserved[5];      // 44 zeros
};
#pragma pack(pop)
static_assert(sizeof(Header) == 64, "cxr2::Header must be 64 bytes");

// Bit-width pattern per 4 consecutive weights for r_q4 in [6..14] (sum = r_q4)
inline constexpr int K_PAT[9][4] = {
    {1, 2, 1, 2}, //  6 -> 1.50 bpw
    {1, 2, 2, 2}, //  7 -> 1.75 bpw
    {2, 2, 2, 2}, //  8 -> 2.00 bpw
    {2, 2, 2, 3}, //  9 -> 2.25 bpw
    {2, 3, 2, 3}, // 10 -> 2.50 bpw
    {2, 3, 3, 3}, // 11 -> 2.75 bpw
    {3, 3, 3, 3}, // 12 -> 3.00 bpw
    {3, 3, 3, 4}, // 13 -> 3.25 bpw
    {3, 4, 3, 4}, // 14 -> 3.50 bpw
};

inline constexpr int SUB_OFF[9][4] = {
    {0, 1, 3, 4}, //  6
    {0, 1, 3, 5}, //  7
    {0, 2, 4, 6}, //  8
    {0, 2, 4, 6}, //  9
    {0, 2, 5, 7}, // 10
    {0, 2, 5, 8}, // 11
    {0, 3, 6, 9}, // 12
    {0, 3, 6, 9}, // 13
    {0, 3, 7, 10},// 14
};

inline constexpr int k_for_step(int r_q4, int t) { return K_PAT[r_q4 - MIN_RQ4][t & 3]; }
inline constexpr int bit_off(int r_q4, int t) { return (t >> 2) * r_q4 + SUB_OFF[r_q4 - MIN_RQ4][t & 3]; }
inline constexpr size_t row_code_bytes(int r_q4) { return (size_t)24 * (size_t)r_q4 + 2; } // covers S<=10 + 192*r_q4 bits
inline constexpr size_t align64(size_t n) { return (n + 63) & ~(size_t)63; }

struct Layout {
    u32 w1_scales_off = 0, w1_codes_off = 0;
    u32 w2_scales_off = 0, w2_codes_off = 0;
    u32 total_bytes = 0;
};

inline Layout compute_layout(int n_live, int r1_q4, int r2_q4) {
    Layout L;
    L.w1_scales_off = DATA_OFF;
    size_t w1s_bytes = align64((size_t)n_live * NGRP * sizeof(u16));
    L.w1_codes_off = (u32)(L.w1_scales_off + w1s_bytes);
    size_t w1c_bytes = align64((size_t)n_live * row_code_bytes(r1_q4) + 4);
    L.w2_scales_off = (u32)(L.w1_codes_off + w1c_bytes);
    size_t w2s_bytes = align64((size_t)n_live * NGRP * sizeof(u16));
    L.w2_codes_off = (u32)(L.w2_scales_off + w2s_bytes);
    size_t w2c_bytes = align64((size_t)n_live * row_code_bytes(r2_q4) + 4);
    L.total_bytes = (u32)(L.w2_codes_off + w2c_bytes);
    return L;
}

inline size_t max_record_bytes() { return compute_layout(NH, MAX_RQ4, MAX_RQ4).total_bytes; }

// Pure-ALU lookup-free Gaussian codebook function (shared across CPU scalar, AVX-512, and CUDA sm_120!)
inline float alu_decode(u32 win) {
    u32 h = (win * 0x9E3779B1u + 0x85EBCA77u);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    const float u = ((float)((int32_t)h) + 0.5f) * (1.0f / 2147483648.0f);
    const float u2 = u * u;
    return u * (1.332697f - 0.516517f * u2) / std::sqrt(1.0f - 0.921205f * u2);
}

// IEEE-754 FP16 helpers
u16 f32_to_f16(float f);
float f16_to_f32(u16 h);

// Deterministic RHT-128 sign vector + forward/inverse transform on 768 floats
void rht128_signs(u32 seed, float signs[NI]);
void rht128_forward(float* v, const float signs[NI]);
void rht128_inverse(float* v, const float signs[NI]);

// Decode one 768-element vector (scalar reference, exact)
void decode_row_scalar(const u8* row_bits, const u16 scales[NGRP], int r_q4, int S, float out[NI]);

// Encode one 768-element vector (6 groups of 128) with continuous trellis state and optional
// per-coordinate Hessian weights w_diag[768] (nullptr = uniform). Writes scales[6] and row_bits[row_code_bytes(r_q4)].
// Optionally returns the reconstructed rotated vector in q_out[768].
void encode_row_viterbi(const float x[NI], int r_q4, int S, u16 scales[NGRP], u8* row_bits,
                        const float* w_diag = nullptr, float* q_out = nullptr);

// Assemble a complete CXR2 record from already-encoded W1/W2 scales & bitstreams + live mask
size_t pack_record(const u64 mask[64], int n_live, int S, int r1_q4, int r2_q4,
                   u32 rht1_seed, u32 rht2_seed,
                   const u16* w1_scales, const u8* w1_codes,
                   const u16* w2_scales, const u8* w2_codes,
                   u8* out_buf);

// Structural validator (checks header, offsets, mask population, rate/S bounds, zero padding)
bool validate(const u8* rec, size_t len, std::string* why = nullptr);

// Decode full weights W1[n_live x 768] and W2T[n_live x 768] in ORIGINAL (unrotated) space
void decode_weights_unrotated(const u8* rec, std::vector<int>& live_idx,
                              std::vector<float>& W1, std::vector<float>& W2T);

// Scalar evaluation y[768] = W2 act(W1 x) directly on a CXR2 record (exploits ReLU^2 column sparsity!)
void eval_scalar(const u8* rec, const float* x, float* y);

} // namespace nc::cxr2
