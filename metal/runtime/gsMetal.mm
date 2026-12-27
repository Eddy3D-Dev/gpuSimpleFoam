// gsMetal.mm: see gsMetal.h. The only file that talks to Metal.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gsMetal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct gsmStream {};
struct gsmEvent { std::chrono::steady_clock::time_point t; };

struct gsmOp
{
    __strong id<MTLComputePipelineState> pso;
    long grid, block;
    std::vector<char> args;
    const char* name;
};
struct gsmGraph { std::vector<gsmOp> ops; };

namespace
{

const size_t kArenaBytes = size_t(256) << 20;
const size_t kAlign = 256;
// setBytes: takes at most this much
const size_t kMaxArgs = 4096;
// hand finished work to the GPU while the host still encodes
const int kCommitEvery = 64;
const size_t kRedSlots = 32;
const size_t kRedBlocks = 65536;
const size_t kRedBufBytes = 16 + kRedSlots*8 + kRedSlots*kRedBlocks*8;

const char* kFillCopySource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
struct Fill { device uchar* dst; ulong bytes; uint value; };
kernel void gsmFill4(constant Fill& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint3 t [[thread_position_in_threadgroup]])
{
    const ulong i = ulong(g.x)*256 + t.x;
    if (i < a.bytes/4) reinterpret_cast<device uint*>(a.dst)[i] = a.value*0x01010101u;
}
kernel void gsmFill1(constant Fill& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint3 t [[thread_position_in_threadgroup]])
{
    const ulong i = ulong(g.x)*256 + t.x;
    if (i < a.bytes) a.dst[i] = uchar(a.value);
}
struct Copy { device uchar* dst; device const uchar* src; ulong bytes; };
kernel void gsmCopy4(constant Copy& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint3 t [[thread_position_in_threadgroup]])
{
    const ulong i = ulong(g.x)*256 + t.x;
    if (i < a.bytes/4) reinterpret_cast<device uint*>(a.dst)[i] = reinterpret_cast<device const uint*>(a.src)[i];
}
kernel void gsmCopy1(constant Copy& a [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]], uint3 t [[thread_position_in_threadgroup]])
{
    const ulong i = ulong(g.x)*256 + t.x;
    if (i < a.bytes) a.dst[i] = a.src[i];
}
// target[i] += value[item[q]] for q in start[i]..start[i+1], in that order
struct GatherAdd { device const int *start, *item; device const float* value; device float* target; int n, pad; };
kernel void gsmGatherAdd(constant GatherAdd& a [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (int(i) >= a.n) return;
    float s = a.target[i];
    for (int q = a.start[i]; q < a.start[i + 1]; q++) s += a.value[a.item[q]];
    a.target[i] = s;
}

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

template<class T> inline T gsmShufDown(const T v, const uint o, const uint lane)
{
    return simd_shuffle(v, ushort(lane + o < 32 ? lane + o : lane));
}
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
        const float oh = gsmShufDown(v.hi, o, lane);
        const float ol = gsmShufDown(v.lo, o, lane);
        if (lane + o < 32) v = gsmAddLazy(v, gsdd(oh, ol));
    }
    return v;
}

constant uint GSM_RED_SLOTS = 32;
constant uint GSM_RED_BLOCKS = 65536;
struct GsmRedBuf
{
    uint nSlots;
    uint grid;
    ulong targets[GSM_RED_SLOTS];
    float2 partials[GSM_RED_SLOTS * GSM_RED_BLOCKS];
};
struct RedFinish { ulong unused; };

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
        device float* dst = reinterpret_cast<device float*>(raw);
        *dst = float(gsdd(*dst, 0.0f) + total);
    }
}

// Adds the blocks' 48-bit partial sums to their targets, slot by slot (so
// duplicate targets are race-free) and in a fixed order. One block of 256:
// 32 threads take four times as long over the 4101 blocks of a 1M-cell mesh.
kernel void gsmReduceFinish
(
    constant RedFinish& A [[buffer(0)]],
    device GsmRedBuf& red [[buffer(1)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
)
{
    (void)A;
    threadgroup float2 tg[512];
    const uint nSlots = min(red.nSlots, GSM_RED_SLOTS);
    const uint grid = min(red.grid, GSM_RED_BLOCKS);
    for (uint s = 0; s < nSlots; s++)
    {
        gsdd acc(0.0f, 0.0f);
        const uint base = s * GSM_RED_BLOCKS;
        for (uint b = tid.x; b < grid; b += 256)
        {
            const float2 p = red.partials[base + b];
            acc = gsmAddLazy(acc, gsdd(p.x, p.y));
        }
        const gsdd total = gsmBlockSumDD(tg, s, lane, simd, acc);
        if (tid.x == 0) gsmRedApply(red.targets[s], total);
    }
    if (tid.x == 0) red.nSlots = 0;
}

inline void gsm_blockAddDD
(
    threadgroup float2* tg, device GsmRedBuf& red, thread uint& rslot,
    const uint bid, const uint grid, const uint lane, const uint simd,
    const gsdd v, device gsdd* target
)
{
    const uint slot = rslot++;
    const gsdd b = gsmBlockSumDD(tg, slot, lane, simd, v);
    if (simd == 0 && lane == 0)
    {
        const ulong tagged = reinterpret_cast<ulong>(target) | 1ul;
        if (grid == 1) gsmRedApply(tagged, b);
        else if (grid <= GSM_RED_BLOCKS && slot < GSM_RED_SLOTS)
        {
            red.partials[slot * GSM_RED_BLOCKS + bid] = float2(b.hi, b.lo);
            if (bid == 0)
            {
                red.targets[slot] = tagged;
                red.nSlots = slot + 1;
            }
        }
    }
}

#define GSM_KRYLOV_PARAMS \
    device GsmRedBuf& gsm_red [[buffer(1)]], \
    uint3 blockIdx [[threadgroup_position_in_grid]], \
    uint3 threadIdx [[thread_position_in_threadgroup]], \
    uint3 blockDim [[threads_per_threadgroup]], \
    uint3 gridDim [[threadgroups_per_grid]], \
    uint gsm_lane [[thread_index_in_simdgroup]], \
    uint gsm_simd [[simdgroup_index_in_threadgroup]]

// The columns of a SELL row: ints, or, if the address has bit 0 set
// (gsmShortCols), shorts that hold column - row. As in the prelude.
inline bool gsmIsShort(device const int* c) { return reinterpret_cast<ulong>(c) & 1ul; }
struct gsmCols16
{
    device const short* c;
    int row;
    gsmCols16(device const int* p, const int i) : c(reinterpret_cast<device const short*>(reinterpret_cast<ulong>(p) & ~1ul)), row(i) {}
    int operator[](const int k) const thread { return row + c[k]; }
};
#define GSM_SELL_4(body) \
    { const int k = b_ + 32*j_; body } { const int k = b_ + 32*(j_ + 1); body } \
    { const int k = b_ + 32*(j_ + 2); body } { const int k = b_ + 32*(j_ + 3); body }
// written out so that the loads of the entries overlap (UNROLL in cu2metal.py)
#define GSM_SELL_LOOP(body) \
    { \
        int j_ = 0; \
        for (; j_ + 4 <= w_; j_ += 4) { GSM_SELL_4(body) } \
        if (j_ + 2 <= w_) { { const int k = b_ + 32*j_; body } { const int k = b_ + 32*(j_ + 1); body } j_ += 2; } \
        if (j_ < w_) { const int k = b_ + 32*j_; body } \
    }
#define GSM_SELL_ROW(i, ss, sc, body) \
    { \
        const int s_ = (i) >> 5; \
        const int b_ = ss[s_] + ((i) & 31); \
        const int w_ = (ss[s_ + 1] - ss[s_]) >> 5; \
        if (gsmIsShort(sc)) { const gsmCols16 col(sc, i); GSM_SELL_LOOP(body) } \
        else { device const int* col = sc; GSM_SELL_LOOP(body) } \
    }

struct DdFromF { device gsdd* dst; device const float* src; int n; int pad; };
kernel void kDdFromF(constant DdFromF& A [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (int(i) < A.n) A.dst[i] = gsdd(A.src[i], 0.0f);
}

struct DdCgRes
{
    device const int* ss; device const int* sc; device const float* v;
    device const float* b; device const gsdd* x;
    device gsdd* r; device float* f; device gsdd* scalars;
    int n; int pad;
};
kernel void kDdCgRes(constant DdCgRes& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    gsdd a(0.0f);
    if (i < A.n)
    {
        gsdd s(A.b[i], 0.0f);
        GSM_SELL_ROW(i, A.ss, A.sc, s -= gsdd(A.v[k]) * A.x[col[k]];)
        A.r[i] = s;
        A.f[i] = float(s);
        a = fabs(s);
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, a, A.scalars + 3);
}

struct DdCgAp
{
    device const int* ss; device const int* sc; device const float* v;
    device const gsdd* p; device gsdd* Ap; device gsdd* scalars;
    int n; int pad;
};
kernel void kDdCgAp(constant DdCgAp& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    gsdd a(0.0f);
    if (i < A.n)
    {
        gsdd s(0.0f);
        GSM_SELL_ROW(i, A.ss, A.sc, s += gsdd(A.v[k]) * A.p[col[k]];)
        A.Ap[i] = s;
        a = A.p[i] * s;
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, a, A.scalars + 1);
}

struct DdCgUpdate
{
    device const gsdd* p; device const gsdd* Ap;
    device gsdd* x; device gsdd* r; device float* f; device gsdd* scalars;
    int n; int pad;
};
kernel void kDdCgUpdate(constant DdCgUpdate& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    const gsdd den = A.scalars[1];
    const gsdd alpha = (den.hi != 0.0f || den.lo != 0.0f) ? A.scalars[0] / den : gsdd(0.0f);
    gsdd a(0.0f);
    if (i < A.n)
    {
        A.x[i] += alpha * A.p[i];
        const gsdd ri = A.r[i] - alpha * A.Ap[i];
        A.r[i] = ri;
        A.f[i] = float(ri);
        a = fabs(ri);
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, a, A.scalars + 3);
}

struct DdCgZ
{
    device const float* zf; device const gsdd* r; device const gsdd* Ap;
    device gsdd* p; device gsdd* scalars;
    int n; int setP; int slot; int hasAp;
};
kernel void kDdCgZ(constant DdCgZ& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    gsdd a(0.0f), o(0.0f);
    if (i < A.n)
    {
        const gsdd zi(A.zf[i], 0.0f);
        if (A.setP) A.p[i] = zi;
        a = A.r[i] * zi;
        if (A.hasAp) o = A.Ap[i] * zi;
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, a, A.scalars + A.slot);
    if (A.hasAp) gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, o, A.scalars + 5);
}

struct DdCgP
{
    device const float* zf; device gsdd* p; device const gsdd* scalars;
    int n; int pad;
};
kernel void kDdCgP(constant DdCgP& A [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (int(i) >= A.n) return;
    const gsdd den = A.scalars[1];
    const gsdd beta = (den.hi != 0.0f || den.lo != 0.0f) ? (-A.scalars[5]) / den : gsdd(0.0f);
    A.p[i] = gsdd(A.zf[i], 0.0f) + beta * A.p[i];
}

struct DdCgRoll { device gsdd* scalars; };
kernel void kDdCgRoll(constant DdCgRoll& A [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (i > 0) return;
    A.scalars[0] = A.scalars[2];
    A.scalars[1] = gsdd(0.0f);
    A.scalars[2] = gsdd(0.0f);
    A.scalars[4] = A.scalars[3];
    A.scalars[5] = gsdd(0.0f);
}

struct DdWriteRes
{
    device const int* ss; device const int* sc; device const float* v;
    device const float* b; device const gsdd* xdd; device float* xout;
    device gsdd* scalars;
    int n; int mode;
};
kernel void kDdWriteRes(constant DdWriteRes& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    if (A.mode == 0)
    {
        const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
        if (i < A.n) A.xout[i] = float(A.xdd[i]);
        return;
    }
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    gsdd a(0.0f);
    if (i < A.n)
    {
        gsdd s(A.b[i], 0.0f);
        GSM_SELL_ROW(i, A.ss, A.sc, s -= gsmTwoProd(A.v[k], A.xout[col[k]]);)
        a = fabs(s);
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, a, A.scalars + 6);
}

// 4x4 block-CSR GCR kernels in 48-bit gsdd
struct DdBInit
{
    device const int* rowPtr; device const int* col; device const float* v;
    device const float* b; device const float* x;
    device gsdd* r; device gsdd* r0; device gsdd* e; device gsdd* scalars;
    int n; int pad;
};
kernel void kDdBInit(constant DdBInit& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int i = t >> 2;
    const int p = t & 3;
    gsdd sq(0.0f);
    if (i < A.n)
    {
        gsdd s(0.0f);
        for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
        {
            device const float* a = A.v + 16*ulong(k) + 4*p;
            device const float* xj = A.x + 4*ulong(A.col[k]);
            s += gsmTwoProd(a[0], xj[0]) + gsmTwoProd(a[1], xj[1])
               + gsmTwoProd(a[2], xj[2]) + gsmTwoProd(a[3], xj[3]);
        }
        const gsdd rt = gsdd(A.b[t], 0.0f) - s;
        A.r[t] = rt;
        A.r0[t] = rt;
        A.e[t] = gsdd(0.0f);
        sq = rt * rt;
    }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, sq, A.scalars);
}

struct DdBSpmv
{
    device const int* rowPtr; device const int* col; device const float* v;
    device const gsdd* x; device gsdd* y;
    int n; int pad;
};
kernel void kDdBSpmv(constant DdBSpmv& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    const int i = int(t) >> 2;
    const int p = int(t) & 3;
    if (i >= A.n) return;
    gsdd s(0.0f);
    for (int k = A.rowPtr[i]; k < A.rowPtr[i + 1]; k++)
    {
        device const float* a = A.v + 16*ulong(k) + 4*p;
        device const gsdd* xj = A.x + 4*ulong(A.col[k]);
        s += gsdd(a[0])*xj[0] + gsdd(a[1])*xj[1] + gsdd(a[2])*xj[2] + gsdd(a[3])*xj[3];
    }
    A.y[t] = s;
}

struct DdBAxpy { device const gsdd* r; device const gsdd* v; device gsdd* out; gsdd a; int n4; int pad; };
kernel void kDdBAxpy(constant DdBAxpy& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) < A.n4) A.out[t] = A.r[t] + A.a * A.v[t];
}

struct DdToScaledF { device const gsdd* a; device float* b; gsdd s; int n4; int pad; };
kernel void kDdToScaledF(constant DdToScaledF& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) < A.n4) A.b[t] = float(A.s * A.a[t]);
}

struct DdFromScaledF { device const float* a; device gsdd* b; gsdd s; int n4; int pad; };
kernel void kDdFromScaledF(constant DdFromScaledF& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) < A.n4) A.b[t] = A.s * gsdd(A.a[t], 0.0f);
}

struct DdDot { device const gsdd* a; device const gsdd* b; device gsdd* scalars; int n4; int doBB; };
kernel void kDdDot(constant DdDot& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    gsdd ab(0.0f), bb(0.0f);
    if (t < A.n4) { ab = A.a[t] * A.b[t]; if (A.doBB) bb = A.b[t] * A.b[t]; }
    gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, ab, A.scalars);
    if (A.doBB) gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, bb, A.scalars + 1);
}

struct DdMultiDot { device const gsdd* w; device const gsdd* Wb; device gsdd* scalars; int n4; int k; };
kernel void kDdMultiDot(constant DdMultiDot& A [[buffer(0)]], GSM_KRYLOV_PARAMS)
{
    threadgroup float2 tg[512];
    uint rslot = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) { gsm_red.nSlots = 0; gsm_red.grid = gridDim.x; }
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    for (int j = 0; j < A.k; j++)
    {
        const gsdd v = t < A.n4 ? A.w[t] * A.Wb[ulong(j)*ulong(A.n4) + ulong(t)] : gsdd(0.0f);
        gsm_blockAddDD(tg, gsm_red, rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, v, A.scalars + j);
    }
}

struct DdOrtho
{
    device const gsdd* Wb; device const gsdd* Zb; device const gsdd* scalars;
    device gsdd* w; device gsdd* z;
    int n4; int k;
};
kernel void kDdOrtho(constant DdOrtho& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) >= A.n4) return;
    gsdd aw = A.w[t], az = A.z[t];
    for (int j = 0; j < A.k; j++)
    {
        const ulong idx = ulong(j)*ulong(A.n4) + ulong(t);
        aw -= A.scalars[j] * A.Wb[idx];
        az -= A.scalars[j] * A.Zb[idx];
    }
    A.w[t] = aw;
    A.z[t] = az;
}

struct DdGcrUpdate
{
    device gsdd* w; device gsdd* z; device gsdd* e; device gsdd* r;
    gsdd a; gsdd s;
    int n4; int pad;
};
kernel void kDdGcrUpdate(constant DdGcrUpdate& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) >= A.n4) return;
    A.e[t] += A.a * A.z[t];
    A.r[t] -= A.a * A.w[t];
    A.w[t] *= A.s;
    A.z[t] *= A.s;
}

struct DdBAddOut { device const gsdd* e; device float* x; int n4; int pad; };
kernel void kDdBAddOut(constant DdBAddOut& A [[buffer(0)]], uint t [[thread_position_in_grid]])
{
    if (int(t) < A.n4) A.x[t] = float(gsdd(A.x[t], 0.0f) + A.e[t]);
}
)MSL";
struct FillArgs { uint64_t dst, bytes; uint32_t value; };
struct CopyArgs { uint64_t dst, src, bytes; };
struct RedFinishArgs { uint64_t unused; };
struct GatherAddArgs { const int *start, *item; const float* value; float* target; int n, pad; };
struct gsddHost { float hi, lo; };
static inline gsddHost toDd(const double v) { const float h = float(v); return {h, float(v - double(h))}; }
static inline double fromDd(const gsddHost d) { return double(d.hi) + double(d.lo); }

struct DdFromFArgs { gsddHost* dst; const float* src; int n, pad; };
struct DdCgResArgs { const int *ss, *sc; const float *v, *b; const gsddHost* x; gsddHost* r; float* f; gsddHost* scalars; int n, pad; };
struct DdCgApArgs { const int *ss, *sc; const float* v; const gsddHost* p; gsddHost *Ap, *scalars; int n, pad; };
struct DdCgUpdateArgs { const gsddHost *p, *Ap; gsddHost *x, *r; float* f; gsddHost* scalars; int n, pad; };
struct DdCgZArgs { const float* zf; const gsddHost *r, *Ap; gsddHost *p, *scalars; int n, setP, slot, hasAp; };
struct DdCgPArgs { const float* zf; gsddHost* p; const gsddHost* scalars; int n, pad; };
struct DdCgRollArgs { gsddHost* scalars; };
struct DdWriteResArgs { const int *ss, *sc; const float *v, *b; const gsddHost* xdd; float* xout; gsddHost* scalars; int n, mode; };

struct DdBInitArgs { const int *rowPtr, *col; const float *v, *b, *x; gsddHost *r, *r0, *e, *scalars; int n, pad; };
struct DdBSpmvArgs { const int *rowPtr, *col; const float* v; const gsddHost* x; gsddHost* y; int n, pad; };
struct DdBAxpyArgs { const gsddHost *r, *v; gsddHost* out; gsddHost a; int n4, pad; };
struct DdToScaledFArgs { const gsddHost* a; float* b; gsddHost s; int n4, pad; };
struct DdFromScaledFArgs { const float* a; gsddHost* b; gsddHost s; int n4, pad; };
struct DdDotArgs { const gsddHost *a, *b; gsddHost* scalars; int n4, doBB; };
struct DdMultiDotArgs { const gsddHost *w, *Wb; gsddHost* scalars; int n4, k; };
struct DdOrthoArgs { const gsddHost *Wb, *Zb, *scalars; gsddHost *w, *z; int n4, k; };
struct DdGcrUpdateArgs { gsddHost *w, *z, *e, *r; gsddHost a, s; int n4, pad; };
struct DdBAddOutArgs { const gsddHost* e; float* x; int n4, pad; };

gsmLibrary fillCopyLib = {"gsMetal", kFillCopySource, nullptr};
gsmKernel fill4 = {&fillCopyLib, "gsmFill4", sizeof(FillArgs), nullptr, false};
gsmKernel fill1 = {&fillCopyLib, "gsmFill1", sizeof(FillArgs), nullptr, false};
gsmKernel copy4 = {&fillCopyLib, "gsmCopy4", sizeof(CopyArgs), nullptr, false};
gsmKernel copy1 = {&fillCopyLib, "gsmCopy1", sizeof(CopyArgs), nullptr, false};
gsmKernel redFinish = {&fillCopyLib, "gsmReduceFinish", sizeof(RedFinishArgs), nullptr, false};
gsmKernel gatherAdd = {&fillCopyLib, "gsmGatherAdd", sizeof(GatherAddArgs), nullptr, false};

gsmKernel kFromF = {&fillCopyLib, "kDdFromF", sizeof(DdFromFArgs), nullptr, false};
gsmKernel kCgResDD = {&fillCopyLib, "kDdCgRes", sizeof(DdCgResArgs), nullptr, true};
gsmKernel kCgApDD = {&fillCopyLib, "kDdCgAp", sizeof(DdCgApArgs), nullptr, true};
gsmKernel kCgUpdateDD = {&fillCopyLib, "kDdCgUpdate", sizeof(DdCgUpdateArgs), nullptr, true};
gsmKernel kCgZDD = {&fillCopyLib, "kDdCgZ", sizeof(DdCgZArgs), nullptr, true};
gsmKernel kCgPDD = {&fillCopyLib, "kDdCgP", sizeof(DdCgPArgs), nullptr, false};
gsmKernel kCgRollDD = {&fillCopyLib, "kDdCgRoll", sizeof(DdCgRollArgs), nullptr, false};
gsmKernel kWriteResDD = {&fillCopyLib, "kDdWriteRes", sizeof(DdWriteResArgs), nullptr, false};
gsmKernel kCheckResDD = {&fillCopyLib, "kDdWriteRes", sizeof(DdWriteResArgs), nullptr, true};

gsmKernel kBInitDD = {&fillCopyLib, "kDdBInit", sizeof(DdBInitArgs), nullptr, true};
gsmKernel kBSpmvDD = {&fillCopyLib, "kDdBSpmv", sizeof(DdBSpmvArgs), nullptr, false};
gsmKernel kBAxpyDD = {&fillCopyLib, "kDdBAxpy", sizeof(DdBAxpyArgs), nullptr, false};
gsmKernel kToScaledFDD = {&fillCopyLib, "kDdToScaledF", sizeof(DdToScaledFArgs), nullptr, false};
gsmKernel kFromScaledFDD = {&fillCopyLib, "kDdFromScaledF", sizeof(DdFromScaledFArgs), nullptr, false};
gsmKernel kDotDD = {&fillCopyLib, "kDdDot", sizeof(DdDotArgs), nullptr, true};
gsmKernel kMultiDotDD = {&fillCopyLib, "kDdMultiDot", sizeof(DdMultiDotArgs), nullptr, true};
gsmKernel kOrthoDD = {&fillCopyLib, "kDdOrtho", sizeof(DdOrthoArgs), nullptr, false};
gsmKernel kGcrUpdateDD = {&fillCopyLib, "kDdGcrUpdate", sizeof(DdGcrUpdateArgs), nullptr, false};
gsmKernel kBAddOutDD = {&fillCopyLib, "kDdBAddOut", sizeof(DdBAddOutArgs), nullptr, false};

//- A scatter map turned around, for GS_REPRODUCIBLE: the entries of each target
//  in index order; for a restriction also a slot per row and the map row -> row
struct InOrder { int nTarget; int *start, *item, *self; float* slot; };

struct Arena
{
    __strong id<MTLBuffer> buf;
    uint64_t base;
    char* host;
    size_t size;
    std::map<size_t, size_t> freeRanges;    // offset -> length
    std::map<size_t, size_t> used;
};

struct Runtime
{
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> redBuf;
    id<MTLCommandBuffer> cb;                // open, or nil
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> last;              // last committed, not waited for
    id<MTLComputePipelineState> bound;
    std::vector<__strong id<MTLCommandBuffer>> inFlight;
    std::map<uint64_t, Arena> arenas;       // by GPU base address
    int inEncoder = 0;
    gsmGraph* capture = nullptr;
    gsmCounters n = {0, 0, 0, 0};
    std::string failure;                    // of a command buffer; sticky
    // GS_METAL_PROF: see gsmProfTick
    int prof = 0;
    long ticks = 0, profFrom = 0;
    double busy = 0, waiting = 0;           // GPU run time; host time in a wait
    struct KernelTime { long n = 0; double gpu = 0, threads = 0; };
    std::map<std::string, KernelTime> perKernel;
    const char* lastName = "";              // of the last launch
    std::map<std::string, std::pair<long, double>> waitsAfter;
    bool reproducible = false;              // GS_REPRODUCIBLE: see scatterInOrder
    std::map<const void*, InOrder> inOrder; // by the address of the map

    Runtime()
    {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::string("gsMetal: no Metal device");
        queue = [dev newCommandQueue];
        redBuf = [dev newBufferWithLength:kRedBufBytes options:MTLResourceStorageModeShared];
        if (!redBuf) throw std::string("gsMetal: failed to allocate reduction buffer");
        std::memset(redBuf.contents, 0, 16);
        const char* e = std::getenv("GS_METAL_PROF");
        prof = e ? std::atoi(e) : 0;
        e = std::getenv("GS_METAL_PROF_FROM");
        profFrom = e ? std::atol(e) : 0;
        if (prof) std::atexit(profTable);
        e = std::getenv("GS_REPRODUCIBLE");
        reproducible = e && std::atoi(e) != 0;
    }

    void open()
    {
        if (enc) return;
        cb = [queue commandBuffer];
        // serial dispatch: each launch sees the writes of the ones before it
        enc = [cb computeCommandEncoder];
        for (auto& a : arenas)
        {
            [enc useResource:a.second.buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
        [enc setBuffer:redBuf offset:0 atIndex:1];
        bound = nil;
        inEncoder = 0;
    }

    void commit()
    {
        if (!enc) return;
        [enc endEncoding];
        [cb commit];
        inFlight.push_back(cb);
        last = cb;
        enc = nil;
        cb = nil;
        n.commits++;
    }

    bool sync()
    {
        @autoreleasepool
        {
            commit();
            if (last)
            {
                const auto w0 = std::chrono::steady_clock::now();
                [last waitUntilCompleted];
                n.waits++;
                const double w = std::chrono::duration<double>
                    (std::chrono::steady_clock::now() - w0).count();
                waiting += w;
                if (prof == 1 && ticks >= profFrom)
                {
                    auto& a = waitsAfter[lastName];
                    a.first++;
                    a.second += w;
                }
                for (id<MTLCommandBuffer> c : inFlight)
                {
                    busy += c.GPUEndTime - c.GPUStartTime;
                    if (c.error && failure.empty())
                    {
                        failure = std::string("gsMetal: GPU error: ")
                            + c.error.localizedDescription.UTF8String;
                    }
                }
                inFlight.clear();
                last = nil;
            }
        }
        return failure.empty();
    }

    void dispatch(const gsmOp& op)
    {
        open();
        if (bound != op.pso)
        {
            [enc setComputePipelineState:op.pso];
            bound = op.pso;
        }
        [enc setBytes:op.args.data() length:op.args.size() atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(op.grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(op.block, 1, 1)];
        n.launches++;
        lastName = op.name;
        if (prof >= 2)
        {
            commit();
            id<MTLCommandBuffer> c = last;
            sync();
            KernelTime& k = perKernel[std::string(op.name) + (prof >= 3 ? "@" + std::to_string(op.grid) : "")];
            k.n++;
            k.gpu += c.GPUEndTime - c.GPUStartTime;
            k.threads += double(op.grid)*double(op.block);
            return;
        }
        if (++inEncoder >= kCommitEvery) commit();
    }

    static void profTable();

    //- The arena holding a device address, or null
    Arena* find(const void* p)
    {
        const uint64_t a = reinterpret_cast<uint64_t>(p);
        auto it = arenas.upper_bound(a);
        if (it == arenas.begin()) return nullptr;
        --it;
        return a < it->second.base + it->second.size ? &it->second : nullptr;
    }

    //- Host address of [p, p + bytes), or null
    void* host(const void* p, const size_t bytes)
    {
        Arena* a = find(p);
        if (!a) return nullptr;
        const uint64_t off = reinterpret_cast<uint64_t>(p) - a->base;
        return off + bytes <= a->size ? a->host + off : nullptr;
    }
};

//- Never destroyed: OpenFOAM's registry frees GPU memory at exit
Runtime& rt()
{
    static Runtime* r = new Runtime();
    return *r;
}

id<MTLLibrary> library(gsmLibrary& lib)
{
    if (!lib.impl)
    {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_2;      // what macOS 15 ships
        o.mathMode = MTLMathModeSafe;                   // isfinite must work
        const char* of14Ddt = std::getenv("GS_OF14_DIVDEVTAU");
        const int cellDdt = (of14Ddt && std::atoi(of14Ddt) != 0) ? 0 : 1;
        const char* noJStag = std::getenv("GS_NO_JACOBI_STAG");
        const int jacobiStag = (noJStag && std::atoi(noJStag) != 0) ? 0 : 1;
        o.preprocessorMacros = @{
            @"GSM_CELL_DIVDEVTAU" : @(cellDdt),
            @"GSM_JACOBI_STAG" : @(jacobiStag)
        };
        NSError* e = nil;
        id<MTLLibrary> l =
            [rt().dev newLibraryWithSource:@(lib.source) options:o error:&e];
        if (!l)
        {
            throw std::string("gsMetal: ") + lib.name + " does not compile: "
                + e.localizedDescription.UTF8String;
        }
        lib.impl = (__bridge_retained void*)l;
    }
    return (__bridge id<MTLLibrary>)lib.impl;
}

id<MTLComputePipelineState> pipeline(gsmKernel& k)
{
    if (!k.impl)
    {
        id<MTLFunction> f = [library(*k.lib) newFunctionWithName:@(k.name)];
        if (!f) throw std::string("gsMetal: no kernel ") + k.name + " in " + k.lib->name;
        NSError* e = nil;
        MTLComputePipelineReflection* refl = nil;
        id<MTLComputePipelineState> p =
            [rt().dev newComputePipelineStateWithFunction:f
                options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                reflection:&refl error:&e];
        if (!p)
        {
            throw std::string("gsMetal: pipeline ") + k.name + ": "
                + e.localizedDescription.UTF8String;
        }
        // The reductions rely on 32-wide SIMD groups
        if (p.threadExecutionWidth != 32)
        {
            throw std::string("gsMetal: SIMD width is not 32 for ") + k.name;
        }
        // The host and MSL argument structs must have the same size
        for (id<MTLBinding> b in refl.bindings)
        {
            if (b.type == MTLBindingTypeBuffer && b.index == 0)
            {
                const size_t s = ((id<MTLBufferBinding>)b).bufferDataSize;
                if (s != k.argBytes)
                {
                    throw std::string("gsMetal: ") + k.name + " takes "
                        + std::to_string(s) + " bytes of arguments, the host passes "
                        + std::to_string(k.argBytes);
                }
            }
        }
        k.impl = (__bridge_retained void*)p;
    }
    return (__bridge id<MTLComputePipelineState>)k.impl;
}

const InOrder& inOrderOf(const int* map, const int n, const bool restriction)
{
    Runtime& r = rt();
    const auto it = r.inOrder.find(map);
    if (it != r.inOrder.end()) return it->second;
    r.sync();                               // the map may still be being written
    const int* m = gsmHostPtr(map);
    InOrder v = {n ? *std::max_element(m, m + n) + 1 : 0, nullptr, nullptr, nullptr, nullptr};
    auto make = [](auto*& p, const size_t count)
    {
        if (gsmMalloc(reinterpret_cast<void**>(&p), count*4) != cudaSuccess)
            throw std::string("gsMetal: out of memory (GS_REPRODUCIBLE)");
    };
    make(v.start, size_t(v.nTarget) + 1);
    make(v.item, n);
    int *start = gsmHostPtr(v.start), *item = gsmHostPtr(v.item);
    for (int i = 0; i < n; i++) start[m[i] + 1]++;
    for (int t = 0; t < v.nTarget; t++) start[t + 1] += start[t];
    std::vector<int> at(start, start + v.nTarget);
    for (int i = 0; i < n; i++) item[at[m[i]]++] = i;
    if (restriction)
    {
        make(v.self, n);
        make(v.slot, n);
        for (int i = 0; i < n; i++) gsmHostPtr(v.self)[i] = i;
    }
    return r.inOrder[map] = v;
}

//- GS_REPRODUCIBLE=1: the scalar AMG's two scatters, whose atomic float
//  additions otherwise come in whatever order the GPU runs them, add the terms
//  of each target in index order, so that two runs give the same bits. For
//  checking that a change leaves the results alone; not for speed. True if it
//  took care of the launch.
bool scatterInOrder(gsmKernel& k, const long grid, const long block, const void* args)
{
    struct Galerkin { int nnz; const float* fine; const int* map; float* coarse; };
    struct Restrict { int n; const int *ss, *sc; const float *v, *b, *x; const int* agg; float* bc; };
    static bool inside = false;
    if (inside) return false;
    GatherAddArgs g = {};
    if (!std::strcmp(k.name, "kGalerkin") && k.argBytes == sizeof(Galerkin))
    {
        const Galerkin& a = *static_cast<const Galerkin*>(args);
        const InOrder& v = inOrderOf(a.map, a.nnz, false);
        g = {v.start, v.item, a.fine, a.coarse, v.nTarget, 0};
    }
    else if (!std::strcmp(k.name, "kResRestrict") && k.argBytes == sizeof(Restrict))
    {
        // the kernel itself, each row's residual into a slot of its own
        Restrict a = *static_cast<const Restrict*>(args);
        const InOrder& v = inOrderOf(a.agg, a.n, true);
        g = {v.start, v.item, v.slot, a.bc, v.nTarget, 0};
        a.agg = v.self;
        a.bc = v.slot;
        cudaMemset(v.slot, 0, size_t(a.n)*4);
        inside = true;
        gsmLaunch(k, grid, block, &a);
        inside = false;
    }
    else return false;
    gsmLaunch(gatherAdd, (g.n + 255)/256, 256, &g);
    return true;
}

} // namespace


void gsmLaunch(gsmKernel& k, const long grid, const long block, const void* args)
{
    if (grid <= 0) return;
    if (rt().reproducible && scatterInOrder(k, grid, block, args)) return;
    @autoreleasepool
    {
        gsmOp op;
        op.pso = pipeline(k);
        op.grid = grid;
        op.block = block;
        op.name = k.name;
        if (k.reduces && block != 256)
        {
            throw std::string("gsMetal: the block reductions need blocks of 256 threads: ") + k.name;
        }
        if (k.argBytes > kMaxArgs || block > long(op.pso.maxTotalThreadsPerThreadgroup))
        {
            throw std::string("gsMetal: arguments or block too large for ") + k.name;
        }
        op.args.assign
        (
            static_cast<const char*>(args), static_cast<const char*>(args) + k.argBytes
        );
        if (rt().capture) rt().capture->ops.push_back(op);
        else rt().dispatch(op);
        // a single block adds its sum to the target itself
        if (k.reduces && grid > 1)
        {
            const RedFinishArgs rf = {0};
            gsmLaunch(redFinish, 1, 256, &rf);
        }
    }
}


void gsmCompileAll(gsmLibrary& lib)
{
    @autoreleasepool { library(lib); }
}


void* gsmHostPtrRaw(const void* p)
{
    return rt().host(p, 0);
}


gsmCounters gsmStats()
{
    return rt().n;
}


void Runtime::profTable()
{
    Runtime& r = rt();
    std::vector<std::pair<std::string, KernelTime>> v(r.perKernel.begin(), r.perKernel.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b)
    {
        return a.second.gpu > b.second.gpu;
    });
    std::printf("gsmProfKernels over %ld calls\n", std::max(1L, r.ticks - r.profFrom));
    for (const auto& k : v)
    {
        std::printf
        (
            "gsmProfKernel %-28s launches %8ld  gpu %9.3f ms  %8.1f us each  %10.0f threads each\n",
            k.first.c_str(), k.second.n, 1e3*k.second.gpu,
            1e6*k.second.gpu/k.second.n, k.second.threads/k.second.n
        );
    }
    for (const auto& w : r.waitsAfter)
    {
        std::printf
        (
            "gsmProfWait after %-28s waits %8ld  host %9.3f ms\n",
            w.first.c_str(), w.second.first, 1e3*w.second.second
        );
    }
}


void gsmProfTick(const char* label)
{
    Runtime& r = rt();
    if (!r.prof) return;
    using clock = std::chrono::steady_clock;
    static const clock::time_point t0 = clock::now();
    // no wait here: a run without the profile has none either. The GPU time of
    // work still queued is added at the next wait.
    if (++r.ticks == r.profFrom) r.perKernel.clear();
    std::printf
    (
        "gsmProf %s %ld wall %.6f launches %ld commits %ld waits %ld busy %.6f waiting %.6f\n",
        label, r.ticks, std::chrono::duration<double>(clock::now() - t0).count(),
        r.n.launches, r.n.commits, r.n.waits, r.busy, r.waiting
    );
}


const char* cudaGetErrorString(const cudaError_t e)
{
    switch (e)
    {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid value (not a device address, or out of range)";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNotSupported: return "not supported by the Metal runtime";
        case cudaErrorLaunchFailure: return rt().failure.c_str();
    }
    return "unknown error";
}


cudaError_t cudaGetLastError()
{
    return rt().failure.empty() ? cudaSuccess : cudaErrorLaunchFailure;
}


cudaError_t gsmMalloc(void** p, size_t bytes)
{
    *p = nullptr;
    Runtime& r = rt();
    bytes = (std::max<size_t>(bytes, 1) + kAlign - 1)/kAlign*kAlign;
    auto take = [&](Arena& a) -> bool
    {
        for (auto it = a.freeRanges.begin(); it != a.freeRanges.end(); ++it)
        {
            if (it->second < bytes) continue;
            const size_t off = it->first, len = it->second;
            a.freeRanges.erase(it);
            if (len > bytes) a.freeRanges[off + bytes] = len - bytes;
            a.used[off] = bytes;
            *p = reinterpret_cast<void*>(a.base + off);
            r.n.bytesAllocated += bytes;
            return true;
        }
        return false;
    };
    // cudaFree waited for the GPU, so a free range has no pending users
    for (auto& a : r.arenas)
    {
        if (take(a.second))
        {
            std::memset(r.host(*p, bytes), 0, bytes);
            return cudaSuccess;
        }
    }
    @autoreleasepool
    {
        // the open encoder does not know the new arena
        r.commit();
        const size_t size = std::max(bytes, kArenaBytes);
        id<MTLBuffer> b = [r.dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) return cudaErrorMemoryAllocation;
        Arena a;
        a.buf = b;
        a.base = b.gpuAddress;
        a.host = static_cast<char*>(b.contents);
        a.size = size;
        a.freeRanges[0] = size;
        take(r.arenas[a.base] = a);
    }
    return cudaSuccess;
}


int* gsmShortCols(int* sc, const int* ss, const int n)
{
    rt().sync();
    int* c = gsmHostPtr(sc);
    const int *s = gsmHostPtr(ss), nS = (n + 31)/32;
    const char* e = std::getenv("GS_NO_SHORT_COLS");
    if (e && std::atoi(e) != 0) return sc;
    // entry k of slice q belongs to row 32 q + k % 32; the rows past n have none
    auto offset = [&](const int q, const int k) { return 32*q + (k & 31) < n ? c[k] - (32*q + (k & 31)) : 0; };
    for (int q = 0; q < nS; q++)
        for (int k = s[q]; k < s[q + 1]; k++)
            if (std::abs(offset(q, k)) > 32767) return sc;
    // in place: a short is written at or before the int it is read from
    for (int q = 0; q < nS; q++)
        for (int k = s[q]; k < s[q + 1]; k++)
        {
            const short v = short(offset(q, k));
            std::memcpy(reinterpret_cast<char*>(c) + 2*size_t(k), &v, 2);
        }
    return reinterpret_cast<int*>(reinterpret_cast<uint64_t>(sc) | 1);
}


cudaError_t cudaFree(void* p)
{
    p = reinterpret_cast<void*>(reinterpret_cast<uint64_t>(p) & ~uint64_t(1));     // gsmShortCols
    if (!p) return cudaSuccess;
    Runtime& r = rt();
    Arena* a = r.find(p);
    if (!a) return cudaErrorInvalidValue;
    size_t off = reinterpret_cast<uint64_t>(p) - a->base;
    auto u = a->used.find(off);
    if (u == a->used.end()) return cudaErrorInvalidValue;
    const auto turned = r.inOrder.find(p);
    if (turned != r.inOrder.end())
    {
        const InOrder v = turned->second;
        r.inOrder.erase(turned);
        for (void* q : {(void*)v.start, (void*)v.item, (void*)v.self, (void*)v.slot}) cudaFree(q);
    }
    const bool ok = r.sync();
    size_t len = u->second;
    r.n.bytesAllocated -= len;
    a->used.erase(u);
    auto next = a->freeRanges.lower_bound(off);
    if (next != a->freeRanges.end() && next->first == off + len)
    {
        len += next->second;
        next = a->freeRanges.erase(next);
    }
    if (next != a->freeRanges.begin())
    {
        auto prev = std::prev(next);
        if (prev->first + prev->second == off)
        {
            off = prev->first;
            len += prev->second;
        }
    }
    a->freeRanges[off] = len;
    if (a->used.empty()) r.arenas.erase(a->base);
    return ok ? cudaSuccess : cudaErrorLaunchFailure;
}


cudaError_t gsmMallocHost(void** p, const size_t bytes)
{
    *p = std::malloc(std::max<size_t>(bytes, 1));
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}


cudaError_t cudaFreeHost(void* p)
{
    std::free(p);
    return cudaSuccess;
}


cudaError_t cudaMemset(void* dst, const int value, const size_t bytes)
{
    if (!bytes) return cudaSuccess;
    if (!rt().host(dst, bytes)) return cudaErrorInvalidValue;
    const uint64_t d = reinterpret_cast<uint64_t>(dst);
    const FillArgs a = {d, bytes, uint32_t(value) & 0xffu};
    const bool words = !((d | bytes) & 3);
    gsmLaunch(words ? fill4 : fill1, ((words ? bytes/4 : bytes) + 255)/256, 256, &a);
    return cudaSuccess;
}


cudaError_t cudaMemcpy
(
    void* dst, const void* src, const size_t bytes, const cudaMemcpyKind kind
)
{
    if (!bytes) return cudaSuccess;
    Runtime& r = rt();
    if (kind == cudaMemcpyDefault) return cudaErrorNotSupported;
    const bool toDev = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice;
    const bool fromDev = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
    void* hd = toDev ? r.host(dst, bytes) : dst;
    const void* hs = fromDev ? r.host(src, bytes) : src;
    if (!hd || !hs) return cudaErrorInvalidValue;
    if (toDev && fromDev)
    {
        const CopyArgs a =
            {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), bytes};
        const bool words = !((a.dst | a.src | bytes) & 3);
        gsmLaunch(words ? copy4 : copy1, ((words ? bytes/4 : bytes) + 255)/256, 256, &a);
        return cudaSuccess;
    }
    // a recorded graph cannot hold a host copy
    if (r.capture) return cudaErrorNotSupported;
    if ((toDev || fromDev) && !r.sync()) return cudaErrorLaunchFailure;
    std::memcpy(hd, hs, bytes);
    return cudaSuccess;
}


cudaError_t cudaDeviceSynchronize()
{
    if (rt().capture) return cudaErrorNotSupported;
    return rt().sync() ? cudaSuccess : cudaErrorLaunchFailure;
}


bool gsmPhaseTiming()
{
    const char* e = std::getenv("GS_PHASE_TIMING");
    return (e && std::atoi(e) != 0) || std::getenv("GS_DEBUG");
}


cudaError_t cudaStreamCreate(cudaStream_t* s)
{
    *s = new gsmStream();
    return cudaSuccess;
}


cudaError_t cudaStreamDestroy(cudaStream_t s)
{
    delete s;
    return cudaSuccess;
}


cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode)
{
    if (rt().capture) return cudaErrorInvalidValue;
    rt().capture = new gsmGraph();
    return cudaSuccess;
}


cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g)
{
    *g = rt().capture;
    rt().capture = nullptr;
    return *g ? cudaSuccess : cudaErrorInvalidValue;
}


cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned)
{
    *e = new gsmGraph(*g);
    return cudaSuccess;
}


cudaError_t cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t)
{
    if (rt().capture) return cudaErrorNotSupported;
    @autoreleasepool
    {
        for (const gsmOp& op : g->ops) rt().dispatch(op);
        rt().commit();
    }
    return cudaGetLastError();
}


cudaError_t cudaGraphDestroy(cudaGraph_t g)
{
    delete g;
    return cudaSuccess;
}


cudaError_t cudaGraphExecDestroy(cudaGraphExec_t g)
{
    delete g;
    return cudaSuccess;
}


cudaError_t cudaEventCreate(cudaEvent_t* e)
{
    *e = new gsmEvent();
    return cudaSuccess;
}


cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t)
{
    const cudaError_t s = cudaDeviceSynchronize();
    e->t = std::chrono::steady_clock::now();
    return s;
}


cudaError_t cudaEventSynchronize(cudaEvent_t)
{
    return cudaDeviceSynchronize();
}


cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b)
{
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
    return cudaSuccess;
}


cudaError_t cudaEventDestroy(cudaEvent_t e)
{
    delete e;
    return cudaSuccess;
}


// -------------------------------------------- mixed-precision (48-bit) Krylov

bool gsmUseFloatKrylov()
{
    const char* e = std::getenv("GS_FLOAT_KRYLOV");
    return e && std::atoi(e) != 0;
}

namespace
{
    inline void ckDd(const cudaError_t e, const char* what)
    {
        if (e != cudaSuccess) throw std::string("gsMetal Krylov: ") + what + ": " + cudaGetErrorString(e);
    }
    inline long nbDd(const long n) { return (n + 255) / 256; }
}

struct gsmAmgDD
{
    int n = 0;
    gsddHost *x = nullptr, *r = nullptr, *p = nullptr, *Ap = nullptr, *sc = nullptr;
    float* vcycOut = nullptr;
    cudaGraphExec_t vcycGraph = nullptr;
    cudaGraphExec_t iterGraph = nullptr;
};

void gsmAmgFreeDD(gsmAmgDD*& st)
{
    if (!st) return;
    if (st->vcycGraph) cudaGraphExecDestroy(st->vcycGraph);
    if (st->iterGraph) cudaGraphExecDestroy(st->iterGraph);
    cudaFree(st->x);
    cudaFree(st->r);
    cudaFree(st->p);
    cudaFree(st->Ap);
    cudaFree(st->sc);
    delete st;
    st = nullptr;
}

gsmKrylovResult gsmAmgSolveDD
(
    gsmAmgDD*& st, const int n, const int* ss, const int* sc, const gsReal* vds,
    float* vcycB, float* const* vcycXPtr,
    const gsReal* b, gsReal* x, const double tolL1, const int maxIter, const int batch,
    void (*runVcycle)(void*), void* ctx
)
{
    if (!st || st->n != n)
    {
        gsmAmgFreeDD(st);
        st = new gsmAmgDD();
        st->n = n;
        ckDd(cudaMalloc(&st->x, size_t(n)*sizeof(gsddHost)), "alloc x");
        ckDd(cudaMalloc(&st->r, size_t(n)*sizeof(gsddHost)), "alloc r");
        ckDd(cudaMalloc(&st->p, size_t(n)*sizeof(gsddHost)), "alloc p");
        ckDd(cudaMalloc(&st->Ap, size_t(n)*sizeof(gsddHost)), "alloc Ap");
        ckDd(cudaMalloc(&st->sc, 8*sizeof(gsddHost)), "alloc sc");
    }

    const long grid = nbDd(n);
    const DdFromFArgs aFrom = {st->x, x, n, 0};
    gsmLaunch(kFromF, grid, 256, &aFrom);
    ckDd(cudaMemset(st->sc, 0, 8*sizeof(gsddHost)), "zero sc");
    const DdCgResArgs aRes = {ss, sc, vds, b, st->x, st->r, vcycB, st->sc, n, 0};
    gsmLaunch(kCgResDD, grid, 256, &aRes);

    gsddHost hSc[8] = {};
    ckDd(cudaMemcpy(hSc, st->sc, 8*sizeof(gsddHost), cudaMemcpyDeviceToHost), "read r0");

    gsmKrylovResult res = {0, 0.0, 0.0, false, true};
    res.r0 = res.r = fromDd(hSc[3]);
    if (!std::isfinite(res.r0))
    {
        res.finite = false;
        return res;
    }
    if (res.r0 <= tolL1)
    {
        // Nothing to do, and "not converged" tells upstream's pass loop so. It asks
        // again only while its own residual of this x, evaluated in float, is above
        // its target; x is as it was, so every further pass would end here as well,
        // at two readbacks each (up to four more passes per pressure solve).
        return res;
    }

    if (!st->vcycGraph)
    {
        cudaGraph_t g = nullptr;
        ckDd(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal), "capture vcycle");
        runVcycle(ctx);
        ckDd(cudaStreamEndCapture(nullptr, &g), "end capture vcycle");
        ckDd(cudaGraphInstantiate(&st->vcycGraph, g, 0), "inst vcycle");
        ckDd(cudaGraphDestroy(g), "destroy vcycle graph");
        st->vcycOut = *vcycXPtr;
    }

    ckDd(cudaGraphLaunch(st->vcycGraph, nullptr), "launch first vcycle");
    const DdCgZArgs aZ0 = {st->vcycOut, st->r, nullptr, st->p, st->sc, n, 1, 0, 0};
    gsmLaunch(kCgZDD, grid, 256, &aZ0);

    if (!st->iterGraph)
    {
        cudaGraph_t g = nullptr;
        ckDd(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal), "capture cg iter");
        const DdCgApArgs aAp = {ss, sc, vds, st->p, st->Ap, st->sc, n, 0};
        gsmLaunch(kCgApDD, grid, 256, &aAp);
        ckDd(cudaMemset(st->sc + 3, 0, sizeof(gsddHost)), "zero sc3");
        const DdCgUpdateArgs aUp = {st->p, st->Ap, st->x, st->r, vcycB, st->sc, n, 0};
        gsmLaunch(kCgUpdateDD, grid, 256, &aUp);
        for (const gsmOp& op : st->vcycGraph->ops) rt().capture->ops.push_back(op);
        const DdCgZArgs aZ = {st->vcycOut, st->r, st->Ap, st->p, st->sc, n, 0, 2, 1};
        gsmLaunch(kCgZDD, grid, 256, &aZ);
        const DdCgPArgs aP = {st->vcycOut, st->p, st->sc, n, 0};
        gsmLaunch(kCgPDD, grid, 256, &aP);
        const DdCgRollArgs aRoll = {st->sc};
        gsmLaunch(kCgRollDD, 1, 1, &aRoll);
        ckDd(cudaStreamEndCapture(nullptr, &g), "end capture cg iter");
        ckDd(cudaGraphInstantiate(&st->iterGraph, g, 0), "inst cg iter");
        ckDd(cudaGraphDestroy(g), "destroy cg iter graph");
    }

    double rDd = res.r0;
    while (res.iters < maxIter)
    {
        const int launches = std::max(1, std::min(batch, maxIter - res.iters));
        for (int k = 0; k < launches; k++)
        {
            ckDd(cudaGraphLaunch(st->iterGraph, nullptr), "launch cg iter");
        }
        res.iters += launches;
        ckDd(cudaMemcpy(hSc, st->sc, 8*sizeof(gsddHost), cudaMemcpyDeviceToHost), "read r");
        rDd = fromDd(hSc[4]);
        if (!std::isfinite(rDd))
        {
            res.finite = false;
            return res;
        }
        if (rDd <= tolL1)
        {
            break;
        }
    }

    const DdWriteResArgs aW = {ss, sc, vds, b, st->x, x, st->sc, n, 0};
    gsmLaunch(kWriteResDD, grid, 256, &aW);
    ckDd(cudaMemset(st->sc + 6, 0, sizeof(gsddHost)), "zero sc6");
    const DdWriteResArgs aC = {ss, sc, vds, b, st->x, x, st->sc, n, 1};
    gsmLaunch(kCheckResDD, grid, 256, &aC);
    ckDd(cudaMemcpy(hSc + 6, st->sc + 6, sizeof(gsddHost), cudaMemcpyDeviceToHost), "read rFloat");
    const double rFloat = fromDd(hSc[6]);
    res.r = rFloat;
    if (!std::isfinite(rFloat))
    {
        res.finite = false;
        return res;
    }
    res.converged = (rDd <= tolL1) && (rFloat <= tolL1 || rFloat < 0.5 * res.r0);
    return res;
}

struct gsmBamgDD
{
    int n = 0, restart = 0;
    gsddHost *r = nullptr, *r0 = nullptr, *e = nullptr, *t = nullptr;
    gsddHost *Wb = nullptr, *Zb = nullptr, *sc = nullptr;
    float* vcycOut = nullptr;
    cudaGraphExec_t vcycGraph = nullptr;
};

void gsmBamgFreeDD(gsmBamgDD*& st)
{
    if (!st) return;
    if (st->vcycGraph) cudaGraphExecDestroy(st->vcycGraph);
    cudaFree(st->r);
    cudaFree(st->r0);
    cudaFree(st->e);
    cudaFree(st->t);
    cudaFree(st->Wb);
    cudaFree(st->Zb);
    cudaFree(st->sc);
    delete st;
    st = nullptr;
}

gsmKrylovResult gsmBamgSolveGcrDD
(
    gsmBamgDD*& st, const int n, const int* rowPtr, const int* col, const gsReal* vd,
    float* vcycB, float* const* vcycXPtr,
    const gsReal* b, gsReal* x, const double relTol, const int maxIter,
    const int restart, const int stallRestarts, const double stallFactor,
    void (*runVcycle)(void*), void* ctx
)
{
    const int n4 = 4 * n;
    const int m = std::max(restart, 1);
    if (!st || st->n != n || st->restart != m)
    {
        gsmBamgFreeDD(st);
        st = new gsmBamgDD();
        st->n = n;
        st->restart = m;
        ckDd(cudaMalloc(&st->r, size_t(n4)*sizeof(gsddHost)), "alloc r");
        ckDd(cudaMalloc(&st->r0, size_t(n4)*sizeof(gsddHost)), "alloc r0");
        ckDd(cudaMalloc(&st->e, size_t(n4)*sizeof(gsddHost)), "alloc e");
        ckDd(cudaMalloc(&st->t, size_t(n4)*sizeof(gsddHost)), "alloc t");
        ckDd(cudaMalloc(&st->Wb, size_t(n4)*size_t(m)*sizeof(gsddHost)), "alloc Wb");
        ckDd(cudaMalloc(&st->Zb, size_t(n4)*size_t(m)*sizeof(gsddHost)), "alloc Zb");
        ckDd(cudaMalloc(&st->sc, size_t(std::max(m, 4))*sizeof(gsddHost)), "alloc sc");
    }

    const long g = nbDd(n4);
    ckDd(cudaMemset(st->sc, 0, sizeof(gsddHost)), "zero sc0");
    const DdBInitArgs aInit = {rowPtr, col, vd, b, x, st->r, st->r0, st->e, st->sc, n, 0};
    gsmLaunch(kBInitDD, g, 256, &aInit);
    gsddHost h0 = {};
    ckDd(cudaMemcpy(&h0, st->sc, sizeof(gsddHost), cudaMemcpyDeviceToHost), "read binit");

    gsmKrylovResult res = {0, 0.0, 0.0, false, true};
    double rr = std::max(fromDd(h0), 0.0);
    res.r0 = res.r = std::sqrt(rr);
    if (!std::isfinite(res.r0)) { res.finite = false; return res; }
    if (res.r0 == 0.0) { res.converged = true; return res; }

    if (!st->vcycGraph)
    {
        cudaGraph_t gr = nullptr;
        ckDd(cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeThreadLocal), "capture bamg vcycle");
        runVcycle(ctx);
        ckDd(cudaStreamEndCapture(nullptr, &gr), "end capture bamg vcycle");
        ckDd(cudaGraphInstantiate(&st->vcycGraph, gr, 0), "inst bamg vcycle");
        ckDd(cudaGraphDestroy(gr), "destroy bamg vcycle");
        st->vcycOut = *vcycXPtr;
    }

    auto trueResidual = [&]()
    {
        const DdBSpmvArgs aSp = {rowPtr, col, vd, st->e, st->t, n, 0};
        gsmLaunch(kBSpmvDD, g, 256, &aSp);
        const DdBAxpyArgs aAx = {st->r0, st->t, st->r, toDd(-1.0), n4, 0};
        gsmLaunch(kBAxpyDD, g, 256, &aAx);
        ckDd(cudaMemset(st->sc, 0, sizeof(gsddHost)), "zero sc tr");
        const DdDotArgs aDot = {st->r, st->r, st->sc, n4, 0};
        gsmLaunch(kDotDD, g, 256, &aDot);
        gsddHost hd = {};
        ckDd(cudaMemcpy(&hd, st->sc, sizeof(gsddHost), cudaMemcpyDeviceToHost), "read tr");
        rr = std::max(fromDd(hd), 0.0);
    };

    int k = 0;
    std::vector<double> atRestart;
    double lastClaim = 1e300;
    int noProgress = 0;
    for (int it = 1; it <= maxIter; it++)
    {
        if (k == m)
        {
            k = 0;
            trueResidual();
            res.r = std::sqrt(rr);
            if (res.r <= relTol * res.r0) { res.converged = true; break; }
            atRestart.push_back(res.r);
            const size_t ns = atRestart.size(), w = size_t(stallRestarts);
            if (w > 0 && ns > w && res.r > stallFactor * atRestart[ns - 1 - w]) break;
        }
        gsddHost* wVec = st->Wb + size_t(k)*size_t(n4);
        gsddHost* zVec = st->Zb + size_t(k)*size_t(n4);
        const double normR = std::sqrt(rr);
        const double scale = (normR > 0.0 && std::isfinite(normR)) ? std::sqrt(double(n4)) / normR : 1.0;
        const DdToScaledFArgs aToF = {st->r, vcycB, toDd(scale), n4, 0};
        gsmLaunch(kToScaledFDD, g, 256, &aToF);
        ckDd(cudaGraphLaunch(st->vcycGraph, nullptr), "launch bamg vcycle");
        const DdFromScaledFArgs aToD = {st->vcycOut, zVec, toDd(1.0 / scale), n4, 0};
        gsmLaunch(kFromScaledFDD, g, 256, &aToD);

        const DdBSpmvArgs aSp = {rowPtr, col, vd, zVec, wVec, n, 0};
        gsmLaunch(kBSpmvDD, g, 256, &aSp);
        if (k > 0)
        {
            ckDd(cudaMemset(st->sc, 0, size_t(k)*sizeof(gsddHost)), "zero multidot");
            const DdMultiDotArgs aMd = {wVec, st->Wb, st->sc, n4, k};
            gsmLaunch(kMultiDotDD, g, 256, &aMd);
            const DdOrthoArgs aOr = {st->Wb, st->Zb, st->sc, wVec, zVec, n4, k};
            gsmLaunch(kOrthoDD, g, 256, &aOr);
        }
        ckDd(cudaMemset(st->sc, 0, 2*sizeof(gsddHost)), "zero dot2");
        const DdDotArgs aDot = {st->r, wVec, st->sc, n4, 1};
        gsmLaunch(kDotDD, g, 256, &aDot);
        gsddHost h2[2] = {};
        ckDd(cudaMemcpy(h2, st->sc, 2*sizeof(gsddHost), cudaMemcpyDeviceToHost), "read dot2");
        const double wr = fromDd(h2[0]), ww = fromDd(h2[1]);
        if (!(ww > 0.0) || !std::isfinite(ww)) { res.finite = std::isfinite(ww); break; }
        const double a = wr / ww;
        const DdGcrUpdateArgs aUp = {wVec, zVec, st->e, st->r, toDd(a), toDd(1.0 / std::sqrt(ww)), n4, 0};
        gsmLaunch(kGcrUpdateDD, g, 256, &aUp);
        rr = std::max(rr - wr * (wr / ww), 0.0);
        res.iters = it;
        res.r = std::sqrt(rr);
        k++;
        if (res.r <= relTol * res.r0)
        {
            trueResidual();
            res.r = std::sqrt(rr);
            if (res.r <= relTol * res.r0) { res.converged = true; break; }
            k = 0;
            noProgress = res.r > 0.9 * lastClaim ? noProgress + 1 : 0;
            lastClaim = std::min(lastClaim, res.r);
            if (stallRestarts > 0 && noProgress >= 3) break;
        }
        if (!std::isfinite(res.r)) { res.finite = false; break; }
    }

    const DdBAddOutArgs aOut = {st->e, x, n4, 0};
    gsmLaunch(kBAddOutDD, g, 256, &aOut);
    return res;
}
