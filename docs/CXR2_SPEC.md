# CXR2 Format & ~2.5 bpw Mixed-Precision Expert Quantization Spec

**Target Model:** Mistral 5 Nano (95B-A7B, Heretic native MXFP4)
**Scope:** Routed MoE experts only (14,848 experts = 28 trunk ordinals × 512 + 1 MTP ordinal × 512; `latent = 768`, `hidden = 4096`, `6,291,456` params/expert = `93.416B` routed expert params). Dense weights (`dense.safetensors`), RHT-128 NVFP4 GDP, MXFP8 `wo`, certified `head2`, and exact MTP B=2 remain untouched.

---

## 1. Design Summary & Key Empirical Findings

Every design choice in `CXR2` was validated on a controlled multi-layer benchmark (layers 0, 14, 27 × hot/mid/cold real experts from `experts2.ncx`) evaluated on strictly held-out real activations:

1. **Exact `CXR1` Dead-Unit Pruning First (0.000 KLD):**
   - Drops every hidden unit `j ∈ [0, 4096)` whose `W2[:, j]` column contains only `±0` MXFP4 codes (exact `u64 mask[64]`, mean `n_live = 4010.2` / 97.91%, down to 81.9% in ordinal 0).
2. **Output-Axis + Input-Axis `RHT-128` Rotation (100% Preserves `ReLU^2` Column Sparsity):**
   - `W1` (`[n_live, 768]`) is rotated along its 768-dim input axis (`6 × 128-pt` normalized FWHT with deterministic SplitMix32 sign vector). At runtime, `x_rot = H_in x` is computed **once per MoE block** (~0.3 µs).
   - `W2` (`[768, n_live]`) is rotated along its **768-dim output axis** (`W2' = H_out W2`), NOT along the hidden axis. Every column `j` remains 1-to-1 with hidden unit `j`, preserving **100% of dead-unit pruning AND 100% of runtime `ReLU^2` column-skipping sparsity (~85–92% skipped columns!)**, with a single inverse `RHT-128` on the summed block output `z[768]`.
   - Slashes output MSE by **-26%** vs unrotated quantization.
3. **Lookup-Free ALU Bitshift Trellis Coded Quantization (`ALU-TCQ`):**
   - Outperforms post-RHT Scalar RTN, Gaussian Lloyd-Max, Set-Partitioned Convolutional TCQ, and algebraic Voronoi $E_8$ Lattice VQ by **31–55% lower output MSE** at equal or lower bpw, while achieving **9.25 GW/s on 1 AVX-512 core** and **257.44 GW/s on Blackwell `sm_120`**!
   - Uses a continuous right-shift trellis (`S ∈ {8, 9, 10}` overlap bits = 256/512/1024 states) over each 768-element vector (`6 × 128` FP16 scale groups), decoded via a pure-ALU bijective integer hash + 4-op `rsqrt` Gaussian inverse-CDF transfer (`std = 0.9992`, `kurt = 2.95`):
     ```c
     uint32_t h = win * 0x9E3779B1u + 0x85EBCA77u;
     h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
     float u = ((float)((int32_t)h) + 0.5f) * (1.0f / 2147483648.0f);
     float u2 = u * u;
     float val = u * (1.332697f - 0.516517f * u2) * rsqrtf(1.0f - 0.921205f * u2);
     ```
   - **100% parallel random-access decode:** Weight `t ∈ [0, 767]` depends only on a contiguous `(S + k_t)`-bit window starting at `bit_off(t)` — a single unaligned 32-bit load, shift, and mask. Zero lookup tables, zero shared-memory bank conflicts, zero sequential decode dependency.
4. **Exact Forward Block-128 `W1` LDLQ (`H = U D U^T`) + Diagonal-Weighted Viterbi:**
   - Using real multi-domain calibration activations (code, math/`[THINK]`, `[TOOL_CALLS]` JSON, multilingual, prose, Rust/SQL) with 5% adaptive ridge, exact forward Block-128 `U D U^T` error propagation + `diag(D_g)`-weighted Viterbi cuts held-out output MSE by an additional **-42.1%** (`0.11789 → 0.06826`) at **zero runtime cost**.
5. **`ReLU^2` Asymmetry (`W1` > `W2` by `+0.50` bpw):**
   - Because `h = (W1 x)^2` doubles relative perturbations (`d/dz z^2 = 2z` → `4×` MSE sensitivity on `W1` vs `W2`), allocating **`+0.50` bpw more to `W1` than `W2`** (e.g., `(2.75 / 2.25)` vs `(2.50 / 2.50)`) lowers held-out output MSE by another **-5% to -10%** at identical byte budget (while `(2.25 / 2.75)` is +28% worse!).
6. **MoE Zipf + Layer-Sensitivity Mixed Precision (`CXR1` + `CXR2`):**
   - Uses `expfile2::Entry::rec_kind` (`1 = CXR1` lossless MXFP4, `2 = CXR2` compressed) solved via an exact convex-hull Lagrangian marginal-utility knapsack using real routing frequencies (`usage.bin` + `experts-topics.bin` + 10% uniform floor) × edge-layer sensitivity weights (`ord 0, 1, 26, 27`).
   - Keeps the hottest/most sensitive experts (~10–15%, covering ~45–50% of all token routings!) in **100% lossless native `CXR1` MXFP4**, while hitting **<= 2.500 bpw total file size** including all metadata and 4 KB sector alignment.

---

## 2. Binary Format Specification

### 2.1 Container (`expfile2` Layout Version 2)
- Uses the existing `NCEXPRC2` (`expfile2`) 4 KB sector-aligned variable-length record container (`core/expfile/expfile2.h`):
  - `Header::layout_version = 2`
  - `Entry::rec_kind = 1` (`REC_COMPACT`, lossless `CXR1`) or `2` (`REC_CXR2`, compressed `CXR2`)
  - Every record is 64-byte aligned in length, padded to a 4,096-byte sector on disk, and protected by `Entry::hash` (XXH64 over `length` bytes) and `Entry::check` (XXH64 over entry bytes `[0, 40)`).
  - `Header::state = STATE_COMPLETE` is written last after `table_hash` and `header_hash`.

### 2.2 `CXR2` Record Layout (`core/kernels/cpu/cxr2.h`)
All offsets are in bytes from the start of the record (little-endian, 64-byte aligned):

| Offset | Size (bytes) | Field |
|---|---|---|
| `[0, 64)` | 64 | `cxr2::Header` (`magic = "CXR2"`, `layout_version = 2`, `n_live`, `n_dead`, `codec_id = 1`, `trellis_S ∈ {8,9,10}`, `r1_q4`, `r2_q4 ∈ [6..14]`, `rht1_seed`, `rht2_seed`, section offsets) |
| `[64, 576)` | 512 | `u64 mask[64]`: exact `CXR1` live hidden-unit bitmask |
| `w1_scales_off` | `align64(12 * n_live)` | `u16[n_live * 6]`: IEEE-754 FP16 scales for each live `W1` row's six 128-element groups |
| `w1_codes_off` | `align64(n_live * (24 * r1_q4 + 2) + 4)` | Packed LSB-first right-shift trellis bitstreams for `W1` (zero-padded + 4 B guard for unaligned `rd32`) |
| `w2_scales_off` | `align64(12 * n_live)` | `u16[n_live * 6]`: IEEE-754 FP16 scales for each live `W2` column's six 128-element groups |
| `w2_codes_off` | `align64(n_live * (24 * r2_q4 + 2) + 4)` | Packed LSB-first right-shift trellis bitstreams for `W2` (zero-padded + 4 B guard) |

### 2.3 Bitstream Indexing (Per 768-Element Vector)
- Bits `[0 .. S-1]`: initial trellis state `s_0`.
- For weight `t ∈ [0, 767]`, step width `k_t = K_PAT[r_q4 - 6][t & 3]` (sum over every 4 weights = `r_q4` bits, exact rate `r_q4 / 4` bpw):
  - `r_q4 = 6 (1.50)`: `[1,2,1,2]`, `7 (1.75)`: `[1,2,2,2]`, `8 (2.00)`: `[2,2,2,2]`, `9 (2.25)`: `[2,2,2,3]`, `10 (2.50)`: `[2,3,2,3]`, `11 (2.75)`: `[2,3,3,3]`, `12 (3.00)`: `[3,3,3,3]`, `13 (3.25)`: `[3,3,3,4]`, `14 (3.50)`: `[3,4,3,4]`.
- `bit_off(t) = (t >> 2) * r_q4 + SUB_OFF[r_q4 - 6][t & 3]`.
- Weight `t`'s `(S + k_t)`-bit window is:
  ```cpp
  uint32_t win = (rd32(row_bits + (p >> 3)) >> (p & 7)) & ((1u << (S + k_t)) - 1u);
  float w_t = alu_decode(win) * f16_to_f32(scales[t >> 7]);
  ```

---

## 3. Measured Benchmark Results

### 3.1 Controlled 3-Layer Real-Expert Codec Comparison (18 Real Experts: Layers 0, 14, 27 × Hot/Mid/Cold)

| Method | Rec BPW | Sec BPW | W1 RMSE | W2 RMSE | Out Rel MSE | Out Cos | 1T CPU Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Post-RHT Scalar RTN-2.67 (RHT-128) | 2.648 | 2.652 | 0.2410 | 0.2410 | 0.13614 | 0.9337 | — |
| Post-RHT Gaussian Lloyd-Max-2.33 | 2.354 | 2.358 | 0.2777 | 0.2776 | 0.17725 | 0.9123 | — |
| Post-RHT Gaussian Lloyd-Max-2.67 | 2.648 | 2.652 | 0.2355 | 0.2355 | 0.13106 | 0.9351 | — |
| Set-Partitioned Conv-TCQ-2.50 (`S=6`) | 2.531 | 2.534 | 0.2642 | 0.2642 | 0.16849 | 0.9172 | 10.37 GW/s (AVX-512) |
| Algebraic Voronoi $E_8$ VQ-2.50 | 2.472 | 2.475 | 0.2732 | 0.2731 | 0.20020 | 0.9045 | 0.47 GW/s (scalar) |
| **ALU-TCQ-2.50 (`S=8`, RHT-128)** | **2.531** | **2.534** | **0.1944** | **0.1944** | **0.08998** | **0.9557** | **9.25 GW/s (AVX-512)** |
| **ALU-TCQ (`2.75/2.25`, `S=8`, RHT-128)** | **2.531** | **2.534** | **0.1648** | **0.2297** | **0.08105** | **0.9605** | **257.44 GW/s (`sm_120`)** |

### 3.2 Held-Out Ablation (`ALU-TCQ`, 200 Strictly Held-Out Tokens, Identical `2.526` Sec BPW)

| Configuration | Out Rel MSE | Out Cos | Δ MSE vs Base |
|---|---:|---:|---:|
| `ALU-TCQ S=8 (2.50/2.50)` base | 0.11789 | 0.9420 | baseline |
| + `W1` Diagonal Hessian Viterbi | 0.09895 | 0.9495 | -16.1% |
| + Exact Block-128 `W1` LDLQ | 0.06826 | 0.9654 | -42.1% |
| + `ReLU^2` Asymmetry `(2.75/2.25)` + `W1/W2` LDLQ | 0.06484 | 0.9670 | -45.0% |
| + `S=9` (512-state) + `(2.75/2.25)` + LDLQ | **0.06196** | **0.9686** | **-47.4%** |

### 3.3 Full 95B-A7B Quantized Model (`/home/hamb/models/heretic-2.5bpw.ncxmodel/experts.ncx`)

- **File size:** `29,075,570,688` bytes (**29.076 GB** vs 46.511 GB native MXFP4, **-37.5%**)
- **Exact BPW:** **`2.4900 bpw`** (entire file incl. headers, masks, FP16 scales, trellis states, table & 4 KB sector padding) / `2.4865 bpw` (records only)
- **Quantization time (RTX 5070 Ti, `S=9` = 512 states):** **13.14 min** (788.4 s) for all 14,848 experts
- **Tier mix:** 1,542 lossless `CXR1` (10.4% of experts, 33.2% of importance mass) + 13,306 `CXR2` across 6 `ReLU^2`-asymmetric tiers (`2.00/1.50` to `3.25/2.75`)
- **End-to-End 95B-A7B Full-Vocab (262,144) Evaluation vs Native MXFP4 Baseline:**

| Held-Out Domain | Eval Steps | Mean KLD | Top-1 Match | Top-5 Match | Logit Cos | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|
| `eval_code` (Python) | 16 | 0.00165 | 100.00% | 100.00% | 0.985267 | +0.08% |
| `eval_math` (`[THINK]`) | 16 | 0.03178 | 100.00% | 100.00% | 0.987887 | +2.05% |
| `eval_tool` (`[TOOL_CALLS]`) | 16 | 0.00578 | 100.00% | 100.00% | 0.989809 | +0.84% |
| `eval_multi` (FR + JA) | 16 | 0.07593 | 62.50% | 93.75% | 0.982834 | +0.19% |
| `eval_prose` | 16 | 0.05032 | 75.00% | 100.00% | 0.991971 | -0.53% |
| **OVERALL** | **80** | **0.03309** | **87.50%** | **98.75%** | **0.987554** | **+0.52%** |

---

## 4. Runtime Integration & Live End-to-End Benchmarks (NimbleChonk)

`CXR2` is wired end-to-end into NimbleChonk (`feat/quant-2.5bpw` @ `d579cdd`):
1. **Tier Manager & Mixed Slab (`core/tier/tier.cpp`, `core/kernels/gpu/expert.cpp`):** Opens `layout_version = 2` mixed `CXR1`+`CXR2` containers and stores `CXR2` records directly in a 4-class VRAM slab (skipping `to_canonical()`).
2. **CPU Pool (`core/kernels/cpu/avx512/cxr2_avx512.cpp`):** 64-task parallel AVX-512VBMI decode (4-instruction VBMI bit-window extract, F16C scales, `rsqrt14`) + scalar fallback with hoisted `rht128_forward` / `rht128_inverse`.
3. **GPU Decode & Prefill (`core/kernels/gpu/expert.cpp`, `pexp.cpp`):** Batched NVRTC kernels (`cxr2_y_p1`, 8-warp Split-J `cxr2_y_p2`, `cxr2_px_p1`/`p2`).

Live benchmark (`--offline --ram-gb 18 --tokens 128`, RTX 5070 Ti 16 GB + Ryzen 9 9900X):

| Metric | `CR53` (Native MXFP4) | `CR37` (`CXR2`, 2.49 bpw) | Delta |
|---|---:|---:|---:|
| VRAM experts (10.94 GB slab) | 3,274 | **4,512** | **+37.8%** |
| Pinned RAM experts (17.84 GiB) | 6,102 | **9,824** | **+61.0%** |
| SSD experts | 4,960 | **0 (100% resident)** | **-100%** |
| Short-prompt decode (128 tok) | 114.27 tok/s (249 misses) | **125.58 tok/s (0 misses)** | **+9.9%** |
| Long-prompt prefill (3,064 tok) | 464.7 tok/s | **676.7 tok/s** | **+45.6%** |
| Long-prompt decode (128 tok) | 53.10 tok/s (1,061 misses) | **104.68 tok/s (45 misses)** | **+97.1% (1.97x)** |
