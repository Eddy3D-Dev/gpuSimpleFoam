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

// The columns of a SELL row: ints, or, if the address has bit 0 set
// (gsmShortCols), shorts that hold column - row
inline bool gsmIsShort(device const int* c) { return reinterpret_cast<ulong>(c) & 1ul; }
struct gsmCols16
{
    device const short* c;
    int row;
    gsmCols16(device const int* p, const int i) : c(reinterpret_cast<device const short*>(reinterpret_cast<ulong>(p) & ~1ul)), row(i) {}
    int operator[](const int k) const thread { return row + c[k]; }
};

#define warpSum(v) simd_sum(v)

// 48-bit double-float (unevaluated sum hi + lo) for deterministic reductions
// and mixed-precision outer Krylov residuals/inner products.
struct gsdd
{
    float hi;
    float lo;
    gsdd() = default;
    constexpr gsdd(const float h, const float l = 0.0f) : hi(h), lo(l) {}
    explicit operator float() const thread { return hi + lo; }
    explicit operator float() const device { return hi + lo; }
    explicit operator float() const constant { return hi + lo; }
};

inline gsdd gsmTwoSum(const float a, const float b)
{
    const float s = a + b;
    const float bb = s - a;
    return gsdd(s, (a - (s - bb)) + (b - bb));
}

inline gsdd gsmTwoProd(const float a, const float b)
{
    const float p = a * b;
    return gsdd(p, fma(a, b, -p));
}

inline gsdd operator+(const gsdd a, const gsdd b)
{
    const gsdd s = gsmTwoSum(a.hi, b.hi);
    return gsmTwoSum(s.hi, s.lo + a.lo + b.lo);
}

inline gsdd operator-(const gsdd a) { return gsdd(-a.hi, -a.lo); }
inline gsdd operator-(const gsdd a, const gsdd b) { return a + (-b); }

inline gsdd operator*(const gsdd a, const gsdd b)
{
    const gsdd p = gsmTwoProd(a.hi, b.hi);
    return gsmTwoSum(p.hi, p.lo + a.hi * b.lo + a.lo * b.hi);
}

inline gsdd operator/(const gsdd a, const gsdd b)
{
    const float q1 = a.hi / b.hi;
    const gsdd r = a - gsdd(q1) * b;
    const float q2 = r.hi / b.hi;
    return gsmTwoSum(q1, q2);
}

inline thread gsdd& operator+=(thread gsdd& a, const gsdd b) { a = a + b; return a; }
inline thread gsdd& operator-=(thread gsdd& a, const gsdd b) { a = a - b; return a; }
inline thread gsdd& operator*=(thread gsdd& a, const gsdd b) { a = a * b; return a; }
inline device gsdd& operator+=(device gsdd& a, const gsdd b) { a = a + b; return a; }
inline device gsdd& operator-=(device gsdd& a, const gsdd b) { a = a - b; return a; }
inline device gsdd& operator*=(device gsdd& a, const gsdd b) { a = a * b; return a; }
inline gsdd fabs(const gsdd a) { return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? -a : a; }
inline bool isfinite(const gsdd a) { return isfinite(a.hi) && isfinite(a.lo); }

//- a + b without the renormalisation at the end: lo collects the rounding
//  errors. For a sum that is renormalised once, when it is complete (Ogita,
//  Rump and Oishi's Sum2: as accurate as the full additions, half the work).
inline gsdd gsmAddLazy(const gsdd a, const gsdd b)
{
    const gsdd s = gsmTwoSum(a.hi, b.hi);
    return gsdd(s.hi, s.lo + (a.lo + b.lo));
}

//- The sum over the 32 lanes of a SIMD group, on lane 0; not renormalised
inline gsdd gsmSimdSumLazy(gsdd v, const uint lane)
{
    for (uint o = 16; o > 0; o >>= 1)
    {
        const float oh = gsmShuffleDown(v.hi, o, lane);
        const float ol = gsmShuffleDown(v.lo, o, lane);
        if (lane + o < 32) v = gsmAddLazy(v, gsdd(oh, ol));
    }
    return v;
}

constant uint GSM_RED_SLOTS = 32;
constant uint GSM_RED_BLOCKS = 65536;

//- For each reduction of a kernel, its slot: the address of its target (0: not used)
//  and the sums of the blocks (hi, lo), which gsmReduceFinish adds up
struct GsmRedBuf
{
    ulong targets[GSM_RED_SLOTS];
    float2 partials[GSM_RED_SLOTS*GSM_RED_BLOCKS];
};

// The block reductions: the translator passes the kernel's threadgroup array
// gsm_tg and the thread's place in its block (plus gsm_red for deterministic
// two-stage cross-block accumulation in 48-bit double-float).

//- Legacy 5-argument form kept for hand-written runtime self-tests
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

//- The 48-bit sum of v over the 256 threads of a block, valid on lane 0 of
//  SIMD group 0. Every thread stores its value; SIMD group 0 alone adds the
//  8 values of each lane and then its 32 lanes. The arithmetic of a kernel
//  is what binds this GPU, and a shuffle tree in all 8 SIMD groups (as CUDA
//  does it) takes four to five times as long.
//  tg has 512 entries: consecutive reductions use different halves, so the
//  stores of the next one cannot overtake the reads of this one.
inline gsdd gsmBlockSumDD
(
    threadgroup float2* tg, const uint slot, const uint lane, const uint simd, const gsdd v
)
{
    threadgroup float2* t = tg + 256*(slot & 1u);
    t[32*simd + lane] = float2(v.hi, v.lo);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gsdd s(0.0f, 0.0f);
    if (simd == 0)
    {
        for (uint g = 0; g < 8; g++)
        {
            const float2 w = t[lane + 32*g];
            s = gsmAddLazy(s, gsdd(w.x, w.y));
        }
        s = gsmSimdSumLazy(s, lane);
        s = gsmTwoSum(s.hi, s.lo);
    }
    return s;
}

//- Add a sum to its target: a gsdd if the address is tagged with bit 0
inline void gsmRedApply(const ulong raw, const gsdd total)
{
    if (raw & 1ul)
    {
        device gsdd* dst = reinterpret_cast<device gsdd*>(raw & ~1ul);
        *dst = *dst + total;
    }
    else if (raw != 0)
    {
        // the reductions of a kernel end at the same time, and two may have the same target
        device atomic_uint* dst = reinterpret_cast<device atomic_uint*>(raw);
        uint o = atomic_load_explicit(dst, memory_order_relaxed);
        while (!atomic_compare_exchange_weak_explicit(dst, &o, as_type<uint>(float(gsdd(as_type<float>(o), 0.0f) + total)), memory_order_relaxed, memory_order_relaxed)) {}
    }
}

//- Leave a block's sum for gsmReduceFinish
inline void gsmRedStore(device GsmRedBuf& red, const uint slot, const uint bid, const gsdd b, const ulong target)
{
    red.partials[slot*GSM_RED_BLOCKS + bid] = float2(b.hi, b.lo);
    if (bid == 0) red.targets[slot] = target;
}

inline void gsm_blockAddDetDD
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    const gsdd v, const ulong taggedTarget, device gsReal* fallbackTarget
)
{
    const uint slot = rslot++;
    const gsdd b = gsmBlockSumDD(tg, slot, lane, simd, v);
    if (simd == 0 && lane == 0)
    {
        if (grid == 1) gsmRedApply(taggedTarget, b);     // its sum is the total
        else if (grid <= GSM_RED_BLOCKS && slot < GSM_RED_SLOTS) gsmRedStore(red, slot, bid, b, taggedTarget);
        else if (fallbackTarget) atomicAdd(fallbackTarget, float(b));
    }
}

inline void gsm_blockAddDD
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    const gsdd v, device gsdd* target
)
{
    gsm_blockAddDetDD(tg, red, rslot, bid, grid, lane, simd, v,
                      reinterpret_cast<ulong>(target) | 1ul, nullptr);
}

inline void gsm_blockAddDet
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    const gsReal v, device gsReal* target
)
{
    gsm_blockAddDetDD(tg, red, rslot, bid, grid, lane, simd, gsdd(v, 0.0f),
                      reinterpret_cast<ulong>(target), target);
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

//- N sums with one barrier: SIMD group g adds up the sums g, g + 8, ..., each in
//  the order of gsmBlockSumDD. tg has 128 N entries at least, for N plain values
//  of each thread.
template<int N> inline void gsm_blockAddNDet
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    thread const gsReal* v, device gsReal* acc, thread const int* idx
)
{
    // one block adds to its targets itself, and two may be the same
    if (N == 1 || grid == 1 || grid > GSM_RED_BLOCKS || rslot + N > GSM_RED_SLOTS)
    {
        for (int j = 0; j < N; j++)
        {
            gsm_blockAddDet(tg, red, rslot, bid, grid, lane, simd, v[j], acc + idx[j]);
        }
        return;
    }
    const uint slot = rslot;
    rslot += N;
    // the reads of an earlier reduction
    if (slot > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* t = reinterpret_cast<threadgroup float*>(tg);
    for (int j = 0; j < N; j++) t[256*j + 32*simd + lane] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = simd; j < N; j += 8)
    {
        gsdd s(0.0f, 0.0f);
        for (uint g = 0; g < 8; g++) s = gsmAddLazy(s, gsdd(t[256*j + 32*g + lane], 0.0f));
        s = gsmSimdSumLazy(s, lane);
        s = gsmTwoSum(s.hi, s.lo);
        if (lane == 0) gsmRedStore(red, slot + j, bid, s, reinterpret_cast<ulong>(acc + idx[j]));
    }
}

template<int N> inline void gsm_warpAddNDet
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    thread const gsReal* v, device gsReal* acc
)
{
    int idx[N];
    for (int j = 0; j < N; j++) idx[j] = j;
    gsm_blockAddNDet<N>(tg, red, rslot, bid, grid, lane, simd, v, acc, idx);
}

inline void gsm_blockAdd2Det
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    const gsReal a, const gsReal b, device gsReal* acc
)
{
    const gsReal v[2] = {a, b};
    gsm_warpAddNDet<2>(tg, red, rslot, bid, grid, lane, simd, v, acc);
}

//- Jacobi stopping test (gsCore.cuh) with single-precision floor stagnation
//  detection (PLAN.md 3.4): when target lies below the 24-bit float residual
//  cancellation floor, num flatlines instead of reaching target; accept once
//  sweeps j-4, j-2 and j near the float floor stay within 0.5% of each other.
template<class JStopT, class AccPtr>
inline int jStop
(
    const JStopT js, AccPtr acc, const int w, const int k, const int i
)
{
    if (i == 0) return 0;
    const gsReal st = js.state[k];
    if ((st > 0 && st < i) || (st < 0 && -st < i)) return 2;
    const int j = i - 1;
    const gsReal num0 = acc[3*k], num = acc[w*j + 3*k], den = acc[w*j + 3*k + 1];
    if (js.guard && !(isfinite(num) && isfinite(den))) return 3;
    const gsReal r0 = num0/(acc[3*k + 1] + 1e-20f);
    const gsReal rj = num/(den + 1e-20f);
    const gsReal target = js.tol < js.relTol*r0 ? js.relTol*r0 : js.tol;
    bool stag = false;
#if !defined(GSM_JACOBI_STAG) || GSM_JACOBI_STAG
    if (j >= 6 && rj < 1e-4f && num <= num0)
    {
        const gsReal n1 = acc[w*(j - 1) + 3*k];
        const gsReal n2 = acc[w*(j - 2) + 3*k];
        const gsReal n4 = acc[w*(j - 4) + 3*k];
        const gsReal band = 5e-3f * num;
        stag = n1 <= 1.05f * num && fabs(num - n2) <= band && fabs(num - n4) <= band;
    }
#endif
    if (js.guard < 2) return (rj <= target || stag || j == js.maxSweep) ? 1 : 0;
    if (rj <= target || stag || (j == js.maxSweep && num <= num0)) return 1;
    return (j == js.maxSweep || num > 1e3f*num0) ? 3 : 0;
}
