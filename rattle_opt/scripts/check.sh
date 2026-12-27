#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bazel test --jobs=2 //base:cutlass_base_test //opt:cutlass_opt_test //:cutlass_bridge
bazel build --jobs=2 //:libcutlass_rattle.so
mkdir -p build
cuda=${CUDA_HOME:-/opt/cuda}
g++ -O3 -std=c++17 -I../include -Iinclude -I"$cuda/include" -I"$cuda/include/cccl" \
  harness/test_and_bench_ffi.cpp -Lbazel-bin -Wl,-rpath,"$PWD/bazel-bin" -lcutlass_rattle -o build/ffi
build/ffi
