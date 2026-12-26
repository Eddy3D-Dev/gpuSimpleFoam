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

#define __dadd_rn(a, b) ((a) + (b))
#define nan(tag) gsReal(NAN)
inline gsReal cbrt(const gsReal x) { return sign(x)*pow(abs(x), gsReal(1)/3); }
#define __shfl_sync(mask, v, lane) simd_shuffle(v, ushort(lane))

// Upstream keeps the maximum of non-negative values as an atomic maximum of
// their bit patterns; a gsReal's bits are 32 (the translator narrows the
// integers of such functions)
inline int __double_as_longlong(const gsReal v) { return as_type<int>(v); }
inline gsReal __longlong_as_double(const int v) { return as_type<gsReal>(v); }
inline gsReal __longlong_as_double(const uint v) { return as_type<gsReal>(v); }
inline void atomicMax(device uint* p, const uint v)
{
    atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline uint atomicCAS(device uint* p, uint expected, const uint v)
{
    atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(p), &expected, v, memory_order_relaxed, memory_order_relaxed);
    return expected;
}

#define warpSum(v) simd_sum(v)

// The block reductions: the translator passes the kernel's threadgroup array
// gsm_tg and the thread's place in its block

//- Sum v over the block and add it to *target
inline void gsm_blockAdd
(
    threadgroup gsReal* tg, const uint lane, const uint simd,
    const gsReal v, device gsReal* target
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

inline void gsm_blockAdd2
(
    threadgroup gsReal* tg, const uint lane, const uint simd,
    const gsReal a, const gsReal b, device gsReal* acc
)
{
    gsm_blockAdd(tg, lane, simd, a, acc);
    gsm_blockAdd(tg, lane, simd, b, acc + 1);
}

//- Value j to acc[idx[j]]
template<int N> inline void gsm_blockAddN
(
    threadgroup gsReal* tg, const uint lane, const uint simd,
    thread gsReal* v, device gsReal* acc, thread const int* idx
)
{
    for (int j = 0; j < N; j++) gsm_blockAdd(tg, lane, simd, v[j], acc + idx[j]);
}
