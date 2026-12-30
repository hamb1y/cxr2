// cxr2_gpu.h — Blackwell sm_120 (and sm_80+) NVRTC CUDA kernels for CXR2:
//   1. Fast GPU Viterbi encoder (S=8, 9, or 10 overlap states, continuous 768-element row bitstream,
//      per-group Block-128 LDLQ support with diagonal Hessian weights) -> ~2-5 ms per full expert on RTX 5070 Ti!
//   2. Fast lookup-free ALU-TCQ GPU decoder & sparse-ReLU^2 expert evaluator (for parity verification
//      and Blackwell sm_120 bandwidth benchmarking).
// NOTE: Reference NVRTC CUDA kernel wrapper extracted from NimbleChonk (hamb1y/nimblechonk).
// Requires NimbleChonk's thin NVRTC driver wrapper (core/kernels/gpu/cuda.h) to compile.
#pragma once
#include <cstdint>
#include <vector>
#include "cxr2.h"
#include "kernels/gpu/cuda.h"

namespace nc::gpu {

struct Cxr2GpuCtx {
    Module* mod = nullptr;
    Fn fn_viterbi_grp = nullptr;    // Viterbi encode one 128-group across all n_live rows (S in {8,9,10})
    Fn fn_ldlq_update = nullptr;    // Exact Block-128 LDLQ error propagation: Wcur[:, c] += (Worig[:, g] - What[:, g]) @ LB[g, c]
    Fn fn_eval_p1 = nullptr;        // CXR2 GPU Phase 1: h[j] = act(W1_rot[j] . x_rot)
    Fn fn_eval_p2 = nullptr;        // CXR2 GPU Phase 2: y_rot = sum_{j: h[j]>0} h[j] * W2_rot[:, j]
    Fn fn_bench_decode = nullptr;   // Raw decode bandwidth benchmark kernel (reads full CXR2 bitstream -> fp32 accum)

    // Pre-allocated device workspaces (reused across all 14,848 experts -> zero per-expert allocs!)
    dptr d_lut = 0;                 // [1 << (S+4)] float alu_decode cache for fast offline Viterbi
    dptr d_Worig = 0;               // [4096 * 768] float
    dptr d_Wcur = 0;                // [4096 * 768] float
    dptr d_What = 0;                // [4096 * 128] float (current group reconstructed)
    dptr d_wdiag = 0;               // [768] float diagonal Hessian weights
    dptr d_LB = 0;                  // [128 * 128] float single block feedback matrix
    dptr d_states = 0;              // [4096] int32 running trellis state across groups 0..5
    dptr d_scales = 0;              // [4096 * 6] uint16 FP16 scales
    dptr d_codes = 0;               // [4096 * 340] uint8 packed bitstreams (max r_q4=14 -> 338 B/row)
    dptr d_bp = 0;                  // [4096 * 128 * 512] uint8 packed 4-bit backpointers (256 MB, supports up to S=10!)

    // Eval buffers
    dptr d_rec = 0;                 // [max_record_bytes] uint8
    dptr d_x = 0;                   // [768] float
    dptr d_h = 0;                   // [4096] float
    dptr d_y = 0;                   // [768] float
    int S = 9;

    void init(int trellis_S = 9);
    void destroy();

    // Encode rotated matrix W_rot [n_live x 768] on GPU.
    // If use_ldlq && LB_blocks != nullptr, performs exact forward Block-128 LDLQ (g = 0..5) using
    // LB_blocks[g][c] (c > g, each 128x128) and diag weights D_diag[768].
    // Outputs FP16 scales [n_live * 6] and packed bitstreams [n_live * row_code_bytes(r_q4)].
    void encode_matrix(const float* W_rot, int n_live, int r_q4,
                       const float* D_diag, // [768] or nullptr
                       const float* const* LB_upper, // [6*6] pointers to 128x128 blocks for c > g, or nullptr
                       uint16_t* scales_out, uint8_t* codes_out);

    // Evaluate one CXR2 record on GPU: y[768] = W2 act(W1 x). Returns kernel elapsed time in microseconds if t_us != nullptr.
    void eval_record(const uint8_t* rec, size_t rec_bytes, const float* x, float* y, double* t_us = nullptr);

    // Benchmark raw Blackwell sm_120 decode throughput on a CXR2 record (returns GB/s and us/expert)
    void bench_decode(const uint8_t* rec, size_t rec_bytes, int iters, double* us_per_expert, double* gbps);
};

} // namespace nc::gpu
