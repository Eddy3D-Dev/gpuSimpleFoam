#!/bin/sh
# build.sh OUT: libgpuSimple.so for the CPU, for tests on a machine without a GPU.
# This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh OUT}
python3 "$here/cu2cpp.py" "$here/../../src/gpuSimpleFoam" "$out/gen"
${CXX:-g++} -O3 -march=${MARCH:-x86-64-v3} -ffp-contract=off -ftls-model=initial-exec -std=c++17 \
    -fopenmp -fPIC -shared -w -I"$here/include" -I"$out/gen" \
    "$out/gen/gpuSimple.cpp" "$here/cushim.cpp" -o "$out/libgpuSimple.so"
echo "Built $out/libgpuSimple.so"
