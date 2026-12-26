// gsPrelude.metal: put in front of every generated MSL library. Hand-written
// versions of the CUDA built-ins and of upstream's shared-memory reductions.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
using namespace metal;

typedef float gsReal;

// CUDA's implicit variables; every kernel takes them, so a kernel body can be
// copied as it is. gsm_tg is the threadgroup memory of the reductions below
// (threadgroup variables may only be declared in a kernel).
#define GSM_KERNEL_PARAMS                                                      \
    uint3 blockIdx [[threadgroup_position_in_grid]],                           \
    uint3 threadIdx [[thread_position_in_threadgroup]],                        \
    uint3 blockDim [[threads_per_threadgroup]],                                \
    uint3 gridDim [[threadgroups_per_grid]],                                   \
    uint gsm_lane [[thread_index_in_simdgroup]],                               \
    uint gsm_simd [[simdgroup_index_in_threadgroup]]

#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

inline void atomicAdd(device float* p, const float v)
{
#ifdef GSM_CAS_ATOMICS
    device atomic_uint* a = reinterpret_cast<device atomic_uint*>(p);
    uint o = atomic_load_explicit(a, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(a, &o, as_type<uint>(as_type<float>(o) + v), memory_order_relaxed, memory_order_relaxed)) {}
#else
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(p), v, memory_order_relaxed);
#endif
}

inline void atomicAdd(device int* p, const int v)
{
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

//- CUDA gives a lane past the end its own value back; MSL leaves it undefined
template<class T> inline T gsmShuffleDown(const T v, const uint o, const uint lane)
{
    return simd_shuffle(v, ushort(lane + o < 32 ? lane + o : lane));
}
#define __shfl_down_sync(mask, v, o) gsmShuffleDown(v, o, gsm_lane)

#define __dmul_rn(a, b) ((a)*(b))
#define __dsub_rn(a, b) ((a) - (b))
#define __double2float_rn(a) (a)

#define warpSum(v) simd_sum(v)

//- Sum v over the block and add it to *target
inline void gsmBlockAdd
(
    const gsReal v, device gsReal* target, threadgroup gsReal* tg,
    const uint lane, const uint simd
)
{
    const gsReal s = simd_sum(v);
    if (lane == 0) tg[simd] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0)
    {
        const gsReal b = simd_sum(lane < 8 ? tg[lane] : 0.0f);
        if (lane == 0) atomicAdd(target, b);
    }
    // the next reduction of the same kernel reuses tg
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#define blockAdd(v, target) gsmBlockAdd(v, target, gsm_tg, gsm_lane, gsm_simd)
#define blockAdd2(a, b, acc)                                                   \
    do { blockAdd(a, acc); blockAdd(b, (acc) + 1); } while (0)
