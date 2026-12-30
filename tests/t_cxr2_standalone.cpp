#include "cxr2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc::cxr2;

static int fails = 0;

static void check(bool ok, const char* msg) {
    if (ok) {
        std::printf("[PASS] %s\n", msg);
    } else {
        std::printf("[FAIL] %s\n", msg);
        fails++;
    }
}

int main() {
    // 1. alu_decode Gaussian distribution stats
    {
        const int N = 1 << 13;
        double sum = 0.0, sum2 = 0.0;
        for (u32 w = 0; w < (u32)N; w++) {
            double v = alu_decode(w);
            sum += v;
            sum2 += v * v;
        }
        double mean = sum / N;
        double stdv = std::sqrt(sum2 / N - mean * mean);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "alu_decode stats (mean=%.4f, std=%.4f)", mean, stdv);
        check(std::fabs(mean) < 0.05 && std::fabs(stdv - 1.0) < 0.05, buf);
    }

    // 2. FP16 roundtrip
    {
        bool ok = true;
        for (float v : {0.0f, 0.25f, 1.0f, -2.5f, 12.25f, 100.0f}) {
            float r = f16_to_f32(f32_to_f16(v));
            if (std::fabs(r - v) > 1e-2f) ok = false;
        }
        check(ok, "FP16 conversion roundtrip");
    }

    // 3. RHT-128 orthogonality
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        float x[NI], y[NI], signs[NI];
        rht128_signs(0xC0FFEEu, signs);
        for (int i = 0; i < NI; i++) x[i] = y[i] = nd(rng);
        rht128_forward(y, signs);
        rht128_inverse(y, signs);
        float maxd = 0.0f;
        for (int i = 0; i < NI; i++) maxd = std::max(maxd, std::fabs(x[i] - y[i]));
        char buf[128];
        std::snprintf(buf, sizeof(buf), "RHT-128 forward+inverse roundtrip (max_diff=%.2e)", maxd);
        check(maxd < 1e-5f, buf);
    }

    // 4. Encode/decode roundtrip across S in {8,9,10} and r_q4 in [6..14]
    {
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        float src[NI], qout[NI], dec[NI];
        for (int i = 0; i < NI; i++) src[i] = nd(rng);

        bool all_ok = true;
        double rmse_15 = 0.0, rmse_35 = 0.0;
        for (int S : {8, 9}) {
            for (int rq4 = MIN_RQ4; rq4 <= MAX_RQ4; rq4++) {
                u16 scales[NGRP];
                std::vector<u8> bits(row_code_bytes(rq4) + 4, 0);
                encode_row_viterbi(src, rq4, S, scales, bits.data(), nullptr, qout);
                decode_row_scalar(bits.data(), scales, rq4, S, dec);
                double mse = 0.0, maxd = 0.0;
                for (int i = 0; i < NI; i++) {
                    double d = (double)src[i] - dec[i];
                    mse += d * d;
                    maxd = std::max(maxd, std::fabs((double)qout[i] - dec[i]));
                }
                if (maxd > 1e-6) all_ok = false;
                if (S == 9 && rq4 == MIN_RQ4) rmse_15 = std::sqrt(mse / NI);
                if (S == 9 && rq4 == MAX_RQ4) rmse_35 = std::sqrt(mse / NI);
            }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "Viterbi encode/decode parity (S=9: 1.50bpw RMSE=%.4f, 3.50bpw RMSE=%.4f)", rmse_15, rmse_35);
        check(all_ok && rmse_35 < rmse_15, buf);
    }

    // 5. Pack, validate, negative controls, and eval parity on tiny live expert
    {
        const int n_live = 16;
        const int S = 8, r1 = 11, r2 = 9;
        u64 mask[64] = {};
        for (int i = 0; i < n_live; i++) mask[0] |= (1ull << i);

        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        float s1[NI], s2[NO];
        rht128_signs(111u, s1);
        rht128_signs(222u, s2);

        const size_t rb1 = row_code_bytes(r1), rb2 = row_code_bytes(r2);
        std::vector<u16> w1s(n_live * NGRP), w2s(n_live * NGRP);
        std::vector<u8> w1c(n_live * rb1, 0), w2c(n_live * rb2, 0);
        float row[NI];
        for (int j = 0; j < n_live; j++) {
            for (int i = 0; i < NI; i++) row[i] = nd(rng);
            rht128_forward(row, s1);
            encode_row_viterbi(row, r1, S, w1s.data() + j * NGRP, w1c.data() + j * rb1);
            for (int i = 0; i < NO; i++) row[i] = nd(rng);
            rht128_forward(row, s2);
            encode_row_viterbi(row, r2, S, w2s.data() + j * NGRP, w2c.data() + j * rb2);
        }

        Layout L = compute_layout(n_live, r1, r2);
        std::vector<u8> rec(L.total_bytes, 0);
        size_t written = pack_record(mask, n_live, S, r1, r2, 111u, 222u,
                                     w1s.data(), w1c.data(), w2s.data(), w2c.data(), rec.data());
        std::string why;
        check(written == L.total_bytes && validate(rec.data(), rec.size(), &why), "pack_record + validate()");

        auto bad = rec;
        bad[0] ^= 0xFF;
        check(!validate(bad.data(), bad.size()), "negative control: corrupted magic rejected");
        bad = rec;
        bad.back() = 1;
        check(!validate(bad.data(), bad.size()), "negative control: non-zero tail pad rejected");

        float x[NI], y_eval[NO];
        for (int i = 0; i < NI; i++) x[i] = nd(rng) * 3.0f;
        eval_scalar(rec.data(), x, y_eval);

        std::vector<int> live_idx;
        std::vector<float> W1, W2T;
        decode_weights_unrotated(rec.data(), live_idx, W1, W2T);
        std::vector<float> y_ref(NO, 0.0f);
        for (int j = 0; j < n_live; j++) {
            float z = 0.0f;
            for (int i = 0; i < NI; i++) z += W1[(size_t)j * NI + i] * x[i];
            if (z <= 0.0f) continue;
            float a = std::tanh(z / 16.0f) * 16.0f;
            a = a * a;
            for (int o = 0; o < NO; o++) y_ref[o] += W2T[(size_t)j * NO + o] * a;
        }
        float maxd = 0.0f;
        for (int o = 0; o < NO; o++) maxd = std::max(maxd, std::fabs(y_eval[o] - y_ref[o]));
        char buf[128];
        std::snprintf(buf, sizeof(buf), "eval_scalar vs unrotated decode parity (max_diff=%.2e)", maxd);
        check(maxd < 1e-4f, buf);
    }

    if (fails == 0) {
        std::printf("\nALL CHECKS PASSED\n");
        return 0;
    }
    std::printf("\nFAILED (%d)\n", fails);
    return 1;
}
