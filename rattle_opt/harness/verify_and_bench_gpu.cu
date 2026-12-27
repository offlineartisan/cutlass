// SPDX-License-Identifier: BSD-3-Clause
// GPU sm_75 exhaustive 2^32 parity verifier and benchmark for
// cutlass::float8_base<T>::convert_float_to_fp8.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "cutlass/float8.h"

__global__ void verify_all_f32_vs_nv_gpu(unsigned long long *err_e4,
                                         unsigned long long *err_e5) {
    uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    unsigned long long e4 = 0, e5 = 0;
    for (uint64_t i = tid; i <= 0xffffffffULL; i += stride) {
        float f = __uint_as_float(uint32_t(i));
        uint8_t c4 = cutlass::float_e4m3_t::from_float(f).raw();
        uint8_t n4 = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
        if (c4 != n4) e4++;
        uint8_t c5 = cutlass::float_e5m2_t::from_float(f).raw();
        uint8_t n5 = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E5M2);
        if (c5 != n5) e5++;
    }
    if (e4) atomicAdd(err_e4, e4);
    if (e5) atomicAdd(err_e5, e5);
}

template <typename FP8>
__global__ void bench_conv_16x(const float *__restrict__ in,
                               uint8_t *__restrict__ out, size_t n) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = in[idx];
        uint8_t acc = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc ^= FP8::from_float(v).raw();
            v = __uint_as_float(__float_as_uint(v) + 0x00010001u);
        }
        out[idx] = acc;
    }
}

template <typename Fn>
static float bench_ms(Fn fn, int rounds = 25) {
    cudaEvent_t st, ed;
    cudaEventCreate(&st);
    cudaEventCreate(&ed);
    for (int i = 0; i < 5; ++i) fn();
    cudaDeviceSynchronize();
    std::vector<float> ms;
    ms.reserve(rounds);
    for (int i = 0; i < rounds; ++i) {
        cudaEventRecord(st);
        fn();
        cudaEventRecord(ed);
        cudaEventSynchronize(ed);
        float t = 0.0f;
        cudaEventElapsedTime(&t, st, ed);
        ms.push_back(t);
    }
    cudaEventDestroy(st);
    cudaEventDestroy(ed);
    std::sort(ms.begin(), ms.end());
    return ms[rounds / 2];
}

int main() {
    unsigned long long *de4 = nullptr, *de5 = nullptr, he4 = 0, he5 = 0;
    cudaMalloc(&de4, 8);
    cudaMalloc(&de5, 8);
    cudaMemset(de4, 0, 8);
    cudaMemset(de5, 0, 8);
    verify_all_f32_vs_nv_gpu<<<4096, 256>>>(de4, de5);
    cudaDeviceSynchronize();
    cudaMemcpy(&he4, de4, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(&he5, de5, 8, cudaMemcpyDeviceToHost);
    cudaFree(de4);
    cudaFree(de5);
    if (he4 != 0 || he5 != 0) {
        std::printf("GPU FAIL: e4_err=%llu e5_err=%llu\n", he4, he5);
        return 1;
    }
    std::printf("GPU sm_75 EXHAUSTIVE 2^32 PARITY vs __nv_cvt_float_to_fp8: PASS (0 diffs)\n");

    const size_t N = 1 << 22;
    std::vector<float> h_mixed(N), h_norm(N);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    for (size_t i = 0; i < N; ++i) {
        uint32_t r = next_u32();
        float v;
        if ((r & 15) == 0) v = 0.0f;
        else if ((r & 15) == 1) v = ((r & 16) ? -1.0f : 1.0f) * (float(r & 0xfff) * 1e-5f);
        else if ((r & 15) == 2) v = ((r & 16) ? -1.0f : 1.0f) * (300.0f + float(r & 0x1ff));
        else v = (float(int32_t(r)) / 2147483648.0f) * 16.0f;
        h_mixed[i] = v;
        h_norm[i] = ((r & 1) ? -1.0f : 1.0f) * (0.25f + (float(r & 0xffff) / 65536.0f) * 64.0f);
    }

    float *d_m = nullptr, *d_n = nullptr;
    uint8_t *d_o = nullptr;
    cudaMalloc(&d_m, N * 4);
    cudaMalloc(&d_n, N * 4);
    cudaMalloc(&d_o, N);
    cudaMemcpy(d_m, h_mixed.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_n, h_norm.data(), N * 4, cudaMemcpyHostToDevice);

    int blk = 256, grd = int((N + blk - 1) / blk);
    float t1 = bench_ms([&] { bench_conv_16x<cutlass::float_e4m3_t><<<grd, blk>>>(d_m, d_o, N); });
    float t2 = bench_ms([&] { bench_conv_16x<cutlass::float_e4m3_t><<<grd, blk>>>(d_n, d_o, N); });
    float t3 = bench_ms([&] { bench_conv_16x<cutlass::float_e5m2_t><<<grd, blk>>>(d_m, d_o, N); });
    float t4 = bench_ms([&] { bench_conv_16x<cutlass::float_e5m2_t><<<grd, blk>>>(d_n, d_o, N); });
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("CUDA ERR: %s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("GPU E4M3 mixed  (4M x 16): %.3f ms\n", t1);
    std::printf("GPU E4M3 normal (4M x 16): %.3f ms\n", t2);
    std::printf("GPU E5M2 mixed  (4M x 16): %.3f ms\n", t3);
    std::printf("GPU E5M2 normal (4M x 16): %.3f ms\n", t4);
    std::fflush(stdout);

    cudaFree(d_m);
    cudaFree(d_n);
    cudaFree(d_o);
    return 0;
}
