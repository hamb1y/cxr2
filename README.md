# CXR2

`CXR2` is a lookup-free, ultra-low-bit Mixture-of-Experts quantization format I built from scratch for [NimbleChonk](https://github.com/hamb1y/nimblechonk) (Mistral 5 Nano 95B-A7B). No `exllamav3` code.

The goal was simple: shrink the 93.42B routed expert parameters down to **~2.5 bpw** while keeping code, tool calls, and math at 100% Top-1 match and keeping decode memory-bandwidth bound on both consumer GPUs and CPUs.

## `CR[size]` naming

I name quant releases **`CR[size]`**, where `[size]` is the model size on disk in **GiB, excluding vision weights** (`vision.safetensors` is 3.08 GiB / 3.31 GB and optional):

| Name | Experts Format | Experts Only | Total Disk (excl. vision) | Experts BPW |
|---|---|---:|---:|---:|
| **`CR53`** | Native MXFP4 (`CXR1`) | 43.32 GiB (46.51 GB) | **53.01 GiB** (56.92 GB) | 3.983 bpw |
| **`CR37`** | `CXR2` (`ALU-TCQ`, `S=9`) | **27.08 GiB** (29.08 GB) | **36.77 GiB** (39.49 GB) | **2.4900 bpw** |
| `CR22` *(wip)* | Ultra-low-bit research | ~11.96 GiB (12.84 GB) | ~21.66 GiB (23.25 GB) | ~1.10 bpw |

*`dense.safetensors` (9.64 GiB disk) and shared assets (`tekken.json`, `experts-guess.bin`, `experts-topics.bin`, 56.0 MiB) stay untouched across quants.*

`CR37` cuts the expert file by **16.24 GiB (17.44 GB, -37.5%, 1.60× smaller)** and total LLM disk footprint by **-30.7%**.

## How CXR2 works

1. **Exact `CXR1` dead-unit pruning first (0.000 KLD):** drops hidden units whose `W2` column contains only `±0` MXFP4 codes (mean 97.9% live, down to 81.9% in ordinal 0).
2. **Input + output `RHT-128` rotation:** rotates `W1` along its 768 input axis and `W2` along its 768 **output** axis (`6 × 128-pt` FWHT with SplitMix32 signs). Cuts MSE by **-26%** while keeping **100% of dead-unit pruning and `ReLU²` column skipping** (~85-92% skipped columns at runtime).
3. **Lookup-free `ALU-TCQ`:** continuous right-shift trellis (`S ∈ {8, 9, 10}` overlap bits = 256/512/1024 states) decoded from a contiguous `(S + k_t)`-bit window using a 4-op bijective integer hash + `rsqrt` Gaussian inverse-CDF:
   ```c
   uint32_t h = win * 0x9E3779B1u + 0x85EBCA77u;
   h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
   float u = ((float)((int32_t)h) + 0.5f) * (1.0f / 2147483648.0f);
   float u2 = u * u;
   float val = u * (1.332697f - 0.516517f * u2) * rsqrtf(1.0f - 0.921205f * u2);
   ```
   Zero lookup tables, zero bank conflicts, 100% parallel random-access decode.
4. **Block-128 `W1` LDLQ + diagonal-weighted Viterbi:** exact forward `H = U D U^T` error propagation using multi-domain calibration activations cuts held-out MSE by **-42.1%** at zero runtime cost.
5. **`ReLU²` asymmetry (`W1 > W2` by `+0.50` bpw):** since `h = (W1 x)²` amplifies `W1` error ~4× relative to `W2`, shifting bits from `W2` to `W1` (e.g. `2.75 / 2.25` instead of `2.50 / 2.50`) cuts MSE another **-5% to -10%** at identical bytes.
6. **MoE Zipf + layer-sensitivity knapsack:** keeps the ~10.4% hottest / edge-layer experts (33.2% of importance mass) in lossless `CXR1` MXFP4 and packs the rest across 6 `CXR2` tiers (`2.00/1.50` to `3.25/2.75`).

Full binary layout and specs live in [docs/CXR2_SPEC.md](docs/CXR2_SPEC.md).

## Results

### Codec comparison (18 real experts: layers 0, 14, 27 × hot/mid/cold)

| Method | Sec BPW | Out Rel MSE | Out Cos | 1T CPU Decode |
|---|---:|---:|---:|---:|
| Post-RHT Scalar RTN-2.67 | 2.652 | 0.13614 | 0.9337 | - |
| Post-RHT Gaussian Lloyd-Max-2.67 | 2.652 | 0.13106 | 0.9351 | - |
| Set-Partitioned Conv-TCQ-2.50 (`S=6`) | 2.534 | 0.16849 | 0.9172 | 10.37 GW/s |
| Algebraic Voronoi E8 VQ-2.50 | 2.475 | 0.20020 | 0.9045 | 0.47 GW/s |
| **`ALU-TCQ` (`2.75/2.25`, `S=8`, RHT-128)** | **2.534** | **0.08105** | **0.9605** | **257.4 GW/s (`sm_120`)** |

*On 1 AVX-512 core, `ALU-TCQ` decodes at **9.25 GW/s**. On RTX 5070 Ti `sm_120`, full-expert decode takes **24.44 µs/expert** (85.2 GB/s, 257.44 GW/s).*

### Live end-to-end NimbleChonk benchmark: `CR37` vs `CR53`

RTX 5070 Ti (16 GB VRAM) + Ryzen 9 9900X, `--offline --ram-gb 18 --tokens 128`:

| Metric | `CR53` (Native MXFP4) | `CR37` (`CXR2`, 2.49 bpw) | Delta |
|---|---:|---:|---:|
| VRAM experts (10.94 GB slab) | 3,274 | **4,512** | **+37.8%** |
| Pinned RAM experts (17.84 GiB) | 6,102 | **9,824** | **+61.0%** |
| SSD experts | 4,960 | **0 (100% resident)** | **-100%** |
| Short prompt (55 tok) | 90.7 tok/s | **104.1 tok/s** | **+14.8%** |
| Short-prompt decode (128 tok) | 114.27 tok/s (249 misses) | **125.58 tok/s (0 misses)** | **+9.9%** |
| Long prompt prefill (3,064 tok) | 464.7 tok/s (6.59 s) | **676.7 tok/s (4.53 s)** | **+45.6%** |
| Long-prompt decode (128 tok) | 53.10 tok/s (1,061 misses) | **104.68 tok/s (45 misses)** | **+97.1% (1.97×)** |

### Full 95B-A7B eval: `CR37` (`2.4900 bpw`) vs `CR53` (native MXFP4)

Full 262,144-token vocabulary logits, 80 eval steps (16 per domain). Packed on a single RTX 5070 Ti in **13.14 min**.

| Domain | Mean KLD | Top-1 Match | Top-5 Match | Logit Cos | ΔPPL |
|---|---:|---:|---:|---:|---:|
| `eval_code` (Python) | 0.00165 | 100.00% | 100.00% | 0.985267 | +0.08% |
| `eval_tool` (`[TOOL_CALLS]`) | 0.00578 | 100.00% | 100.00% | 0.989809 | +0.84% |
| `eval_math` (`[THINK]`) | 0.03178 | 100.00% | 100.00% | 0.987887 | +2.05% |
| `eval_prose` | 0.05032 | 75.00% | 100.00% | 0.991971 | -0.53% |
| `eval_multi` (FR + JA) | 0.07593 | 62.50% | 93.75% | 0.982834 | +0.19% |
| **Overall** | **0.03309** | **87.50%** | **98.75%** | **0.987554** | **+0.52%** |

## Repo layout

- `include/cxr2.h` — self-contained C++20 codec header (`alu_decode`, layout math, encode/decode, validator)
- `src/cxr2.cpp` — scalar reference encoder (Viterbi), decoder, validator, and `eval_scalar`
- `cuda/cxr2_gpu.{h,cpp}` — NVRTC CUDA kernels (GPU Viterbi encoder + Block-128 LDLQ + `sm_120` decode benchmark) extracted from NimbleChonk
- `docs/CXR2_SPEC.md` — full binary format spec, ablations, and integration notes
- `tests/t_cxr2_standalone.cpp` — dependency-free roundtrip, distribution, validation, and parity tests

## Build & test (standalone CPU reference)

```bash
g++ -std=c++20 -O3 -Iinclude src/cxr2.cpp tests/t_cxr2_standalone.cpp -lm -o t_cxr2
./t_cxr2
```

## License

BSD 3-Clause. See [LICENSE](LICENSE). Built for [NimbleChonk](https://github.com/hamb1y/nimblechonk), which uses [ChonkStream](https://github.com/Straull/ChonkStream) (MIT).
