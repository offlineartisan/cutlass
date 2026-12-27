// SPDX-License-Identifier: BSD-3-Clause
// Independent exact-reference + golden-oracle + UB regression verifier for
// cutlass::float8_base<T>::convert_float_to_fp8 (host x86-64 & ARM64 QEMU).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cutlass/float8.h"

static double e4m3_vals[127];
static double e5m2_vals[124];

static void init_tables() {
    for (int i = 0; i < 127; ++i) {
        int e = (i >> 3) & 0xf, m = i & 0x7;
        e4m3_vals[i] = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(double(8 + m), e - 10);
    }
    for (int i = 0; i < 124; ++i) {
        int e = (i >> 2) & 0x1f, m = i & 0x3;
        e5m2_vals[i] = (e == 0) ? std::ldexp(double(m), -16) : std::ldexp(double(4 + m), e - 17);
    }
}

static uint8_t ref_f32_to_e4m3(uint32_t s) {
    uint32_t sign = (s >> 24) & 0x80u;
    uint32_t abs_s = s & 0x7fffffffu;
    if (abs_s > 0x7f800000u) return 0x7fu;
    if (abs_s >= 0x43e00000u) return uint8_t(sign | 0x7eu);
    if (abs_s == 0u) return uint8_t(sign);
    float f;
    std::memcpy(&f, &abs_s, 4);
    double v = double(f);
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (e4m3_vals[mid] <= v) lo = mid; else hi = mid - 1;
    }
    if (lo == 126) return uint8_t(sign | 126);
    double d_lo = v - e4m3_vals[lo];
    double d_hi = e4m3_vals[lo + 1] - v;
    int best = (d_lo < d_hi) ? lo : (d_hi < d_lo) ? (lo + 1) : ((lo & 1) ? (lo + 1) : lo);
    return uint8_t(sign | best);
}

static uint8_t ref_f32_to_e5m2(uint32_t s) {
    uint32_t sign = (s >> 24) & 0x80u;
    uint32_t abs_s = s & 0x7fffffffu;
    if (abs_s > 0x7f800000u) return 0x7fu;
    if (abs_s >= 0x47600000u) return uint8_t(sign | 0x7bu);
    if (abs_s == 0u) return uint8_t(sign);
    float f;
    std::memcpy(&f, &abs_s, 4);
    double v = double(f);
    int lo = 0, hi = 123;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (e5m2_vals[mid] <= v) lo = mid; else hi = mid - 1;
    }
    if (lo == 123) return uint8_t(sign | 123);
    double d_lo = v - e5m2_vals[lo];
    double d_hi = e5m2_vals[lo + 1] - v;
    int best = (d_lo < d_hi) ? lo : (d_hi < d_lo) ? (lo + 1) : ((lo & 1) ? (lo + 1) : lo);
    return uint8_t(sign | best);
}

int main(int argc, char **argv) {
    init_tables();
    bool exhaustive = (argc > 1 && std::string(argv[1]) == "--exhaustive");

    // 1. All 256 exponents x 2 signs x 16 critical mantissas = 8,192 boundary inputs
    uint32_t mants[16] = {
        0x000000u, 0x000001u, 0x07ffffu, 0x080000u,
        0x080001u, 0x0fffffu, 0x100000u, 0x100001u,
        0x1fffffu, 0x200000u, 0x200001u, 0x3fffffu,
        0x400000u, 0x580000u, 0x600000u, 0x7fffffu
    };
    uint64_t checked = 0;
    for (uint32_t e = 0; e < 256; ++e) {
        for (uint32_t sgn = 0; sgn < 2; ++sgn) {
            for (int k = 0; k < 16; ++k) {
                uint32_t bits = (sgn << 31) | (e << 23) | mants[k];
                float f;
                std::memcpy(&f, &bits, 4);
                uint8_t g4 = cutlass::float_e4m3_t::from_float(f).raw();
                uint8_t r4 = ref_f32_to_e4m3(bits);
                uint8_t g5 = cutlass::float_e5m2_t::from_float(f).raw();
                uint8_t r5 = ref_f32_to_e5m2(bits);
                if (g4 != r4) {
                    std::printf("FAIL E4M3 bits=0x%08x got=0x%02x ref=0x%02x\n", bits, g4, r4);
                    return 1;
                }
                if (g5 != r5) {
                    std::printf("FAIL E5M2 bits=0x%08x got=0x%02x ref=0x%02x\n", bits, g5, r5);
                    return 1;
                }
                checked++;
            }
        }
    }

    if (exhaustive) {
        uint64_t err4 = 0, err5 = 0;
        #pragma omp parallel for reduction(+:err4,err5) schedule(static)
        for (uint64_t i = 0; i <= 0xffffffffULL; ++i) {
            uint32_t bits = uint32_t(i);
            float f;
            std::memcpy(&f, &bits, 4);
            if (cutlass::float_e4m3_t::from_float(f).raw() != ref_f32_to_e4m3(bits)) err4++;
            if (cutlass::float_e5m2_t::from_float(f).raw() != ref_f32_to_e5m2(bits)) err5++;
        }
        if (err4 || err5) {
            std::printf("FAIL EXHAUSTIVE 2^32: err4=%llu err5=%llu\n",
                        (unsigned long long)err4, (unsigned long long)err5);
            return 1;
        }
        std::printf("ORACLE PASS: exhaustive 2^32 (4,294,967,296) float32 inputs -> 0 diffs (E4M3 & E5M2)\n");
        return 0;
    }

    std::printf("ORACLE PASS: %llu critical edge/tie/UB inputs -> 0 diffs (E4M3 & E5M2)\n",
                (unsigned long long)checked);
    return 0;
}
