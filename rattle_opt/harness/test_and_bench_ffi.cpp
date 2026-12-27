// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cutlass/float8.h"
#include "cutlass_rattle.h"

static void run_upstream_e4m3(const uint32_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float f;
        std::memcpy(&f, &src[i], 4);
        dst[i] = cutlass::float_e4m3_t::from_float(f).raw();
    }
}

static void run_upstream_e5m2(const uint32_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float f;
        std::memcpy(&f, &src[i], 4);
        dst[i] = cutlass::float_e5m2_t::from_float(f).raw();
    }
}

static std::vector<uint32_t> make_edge_inputs() {
    std::vector<uint32_t> out;
    uint32_t mants[16] = {
        0x000000u, 0x000001u, 0x07ffffu, 0x080000u,
        0x080001u, 0x0fffffu, 0x100000u, 0x100001u,
        0x1fffffu, 0x200000u, 0x200001u, 0x3fffffu,
        0x400000u, 0x580000u, 0x600000u, 0x7fffffu
    };
    for (uint32_t e = 0; e < 256; ++e) {
        for (uint32_t sgn = 0; sgn < 2; ++sgn) {
            for (int k = 0; k < 16; ++k) {
                out.push_back((sgn << 31) | (e << 23) | mants[k]);
            }
        }
    }
    return out;
}

static void fill_workloads(size_t n, std::vector<uint32_t> &mixed,
                           std::vector<uint32_t> &normal,
                           std::vector<uint32_t> &half50) {
    mixed.resize(n);
    normal.resize(n);
    half50.resize(n);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = next_u32();
        float vm;
        if ((r & 15) == 0) {
            vm = 0.0f;
        } else if ((r & 15) == 1) {
            vm = ((r & 16) ? -1.0f : 1.0f) * (float(r & 0xfff) * 1e-5f);
        } else if ((r & 15) == 2) {
            vm = ((r & 16) ? -1.0f : 1.0f) * (300.0f + float(r & 0x1ff));
        } else {
            vm = (float(int32_t(r)) / 2147483648.0f) * 16.0f;
        }
        float vn = ((r & 1) ? -1.0f : 1.0f) * (0.25f + (float(r & 0xffff) / 65536.0f) * 64.0f);
        float vh = (r & 1) ? vn : (((r & 2) ? -1.0f : 1.0f) * (float(r & 0xfff) * 1e-6f));
        std::memcpy(&mixed[i], &vm, 4);
        std::memcpy(&normal[i], &vn, 4);
        std::memcpy(&half50[i], &vh, 4);
    }
}

static int check_parity(const char *label, const std::vector<uint32_t> &in) {
    size_t n = in.size();
    std::vector<uint8_t> u4(n), b4(n), o4(n), u5(n), b5(n), o5(n);
    run_upstream_e4m3(in.data(), u4.data(), n);
    cutlass_f32_to_e4m3_base(in.data(), n, b4.data(), n);
    cutlass_f32_to_e4m3_opt(in.data(), n, o4.data(), n);
    run_upstream_e5m2(in.data(), u5.data(), n);
    cutlass_f32_to_e5m2_base(in.data(), n, b5.data(), n);
    cutlass_f32_to_e5m2_opt(in.data(), n, o5.data(), n);

    for (size_t i = 0; i < n; ++i) {
        if (u4[i] != b4[i] || u4[i] != o4[i]) {
            std::printf("FAIL E4M3 (%s) idx=%zu bits=0x%08x up=0x%02x base=0x%02x opt=0x%02x\n",
                        label, i, in[i], u4[i], b4[i], o4[i]);
            return 1;
        }
        if (u5[i] != b5[i] || u5[i] != o5[i]) {
            std::printf("FAIL E5M2 (%s) idx=%zu bits=0x%08x up=0x%02x base=0x%02x opt=0x%02x\n",
                        label, i, in[i], u5[i], b5[i], o5[i]);
            return 1;
        }
    }
    return 0;
}

template <typename F0, typename F1, typename F2>
static void bench_interleaved(const char *name, F0 f_up, F1 f_base, F2 f_opt, int rounds = 25) {
    for (int w = 0; w < 5; ++w) {
        f_up();
        f_base();
        f_opt();
    }
    std::vector<double> t0, t1, t2;
    t0.reserve(rounds);
    t1.reserve(rounds);
    t2.reserve(rounds);
    for (int r = 0; r < rounds; ++r) {
        auto a = std::chrono::steady_clock::now();
        f_up();
        auto b = std::chrono::steady_clock::now();
        f_base();
        auto c = std::chrono::steady_clock::now();
        f_opt();
        auto d = std::chrono::steady_clock::now();
        t0.push_back(std::chrono::duration<double, std::micro>(b - a).count());
        t1.push_back(std::chrono::duration<double, std::micro>(c - b).count());
        t2.push_back(std::chrono::duration<double, std::micro>(d - c).count());
    }
    std::sort(t0.begin(), t0.end());
    std::sort(t1.begin(), t1.end());
    std::sort(t2.begin(), t2.end());
    double m0 = t0[rounds / 2], m1 = t1[rounds / 2], m2 = t2[rounds / 2];
    std::printf("%-18s upstream=%8.2f us | rattle-base=%8.2f us (%.2fx) | rattle-opt=%8.2f us (%.2fx)\n",
                name, m0, m1, m0 / m1, m2, m0 / m2);
}

int main(int argc, char **argv) {
    bool do_bench = false;
    bool do_exhaustive = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        if (std::string(argv[i]) == "--exhaustive") do_exhaustive = true;
    }

    auto edges = make_edge_inputs();
    if (check_parity("edges-8192", edges) != 0) return 1;

    // Test every tail length 0..33
    for (size_t len = 0; len <= 33; ++len) {
        std::vector<uint32_t> sub(edges.begin(), edges.begin() + len);
        if (check_parity("tail", sub) != 0) return 1;
    }

    std::vector<uint32_t> mixed, normal, half50;
    fill_workloads(262144, mixed, normal, half50);
    if (check_parity("mixed-262144", mixed) != 0) return 1;
    if (check_parity("normal-262144", normal) != 0) return 1;
    if (check_parity("50/50-262144", half50) != 0) return 1;
    std::printf("FFI PARITY PASS: edges(8192) + tails(0..33) + mixed/normal/50-50(262144) -> 0 diffs\n");

    if (do_exhaustive) {
        constexpr size_t CHUNK = 65536;
        std::vector<uint32_t> buf(CHUNK);
        std::vector<uint8_t> u4(CHUNK), o4(CHUNK), u5(CHUNK), o5(CHUNK);
        for (uint64_t base = 0; base <= 0xffffffffULL; base += CHUNK) {
            for (size_t j = 0; j < CHUNK; ++j) buf[j] = uint32_t(base + j);
            run_upstream_e4m3(buf.data(), u4.data(), CHUNK);
            cutlass_f32_to_e4m3_opt(buf.data(), CHUNK, o4.data(), CHUNK);
            run_upstream_e5m2(buf.data(), u5.data(), CHUNK);
            cutlass_f32_to_e5m2_opt(buf.data(), CHUNK, o5.data(), CHUNK);
            if (std::memcmp(u4.data(), o4.data(), CHUNK) != 0 ||
                std::memcmp(u5.data(), o5.data(), CHUNK) != 0) {
                std::printf("EXHAUSTIVE FFI MISMATCH in chunk 0x%08llx\n",
                            (unsigned long long)base);
                return 1;
            }
        }
        std::printf("EXHAUSTIVE 2^32 FFI PARITY PASS: 0 diffs across all 4,294,967,296 float32 inputs!\n");
    }

    if (do_bench) {
        std::vector<uint8_t> dst(262144);
        bench_interleaved("e4m3 mixed",
            [&] { run_upstream_e4m3(mixed.data(), dst.data(), mixed.size()); },
            [&] { cutlass_f32_to_e4m3_base(mixed.data(), mixed.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e4m3_opt(mixed.data(), mixed.size(), dst.data(), dst.size()); });
        bench_interleaved("e4m3 normal",
            [&] { run_upstream_e4m3(normal.data(), dst.data(), normal.size()); },
            [&] { cutlass_f32_to_e4m3_base(normal.data(), normal.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e4m3_opt(normal.data(), normal.size(), dst.data(), dst.size()); });
        bench_interleaved("e4m3 50/50",
            [&] { run_upstream_e4m3(half50.data(), dst.data(), half50.size()); },
            [&] { cutlass_f32_to_e4m3_base(half50.data(), half50.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e4m3_opt(half50.data(), half50.size(), dst.data(), dst.size()); });
        bench_interleaved("e5m2 mixed",
            [&] { run_upstream_e5m2(mixed.data(), dst.data(), mixed.size()); },
            [&] { cutlass_f32_to_e5m2_base(mixed.data(), mixed.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e5m2_opt(mixed.data(), mixed.size(), dst.data(), dst.size()); });
        bench_interleaved("e5m2 normal",
            [&] { run_upstream_e5m2(normal.data(), dst.data(), normal.size()); },
            [&] { cutlass_f32_to_e5m2_base(normal.data(), normal.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e5m2_opt(normal.data(), normal.size(), dst.data(), dst.size()); });
        bench_interleaved("e5m2 50/50",
            [&] { run_upstream_e5m2(half50.data(), dst.data(), half50.size()); },
            [&] { cutlass_f32_to_e5m2_base(half50.data(), half50.size(), dst.data(), dst.size()); },
            [&] { cutlass_f32_to_e5m2_opt(half50.data(), half50.size(), dst.data(), dst.size()); });
    }
    return 0;
}
