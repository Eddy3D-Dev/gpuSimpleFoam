/*---------------------------------------------------------------------------*\
  The part of CUDA that libgpuSimple uses, on the CPU, for tests without a GPU.

  A launch runs its blocks one after another (or on OpenMP threads), and a
  block's threads one after another. A thread that reaches a barrier is
  suspended on its own stack until the threads it waits for are there, so
  __syncthreads and the warp shuffles do what they do on a card. Memory is
  malloc'ed, every stream is synchronous, and a captured graph is the list of
  its calls. The toolkit it stands for is older than 12.4 (no conditional nodes),
  so the Jacobi solves sweep in batches.

  What it cannot show: races between threads that do not synchronise, a
  card's rounding (fused multiply-adds), speed, or memory limits.

  This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
\*---------------------------------------------------------------------------*/
#ifndef cushim_cuda_runtime_h
#define cushim_cuda_runtime_h

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CUDART_VERSION 12000
#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static thread_local

using std::isfinite;
using std::max;
using std::min;

struct cushimDim { int x = 0, y = 0, z = 0; };
extern thread_local cushimDim blockIdx, threadIdx, blockDim, gridDim;
struct float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

namespace cushim
{
//- Runs body() once for every thread of every block
void launchImpl(int grid, int block, void (*body)(void*), void* arg);
//- Wait for the unfinished threads of the block, or of the warp
void barrier(bool warp);
//- Two slots per lane, used in turn: a lane reads one shuffle's value after
//  another lane has written the next one's
extern thread_local double* warpSlots;
extern thread_local unsigned char* warpTurn;

//- A clock on which any wait is over at once
inline unsigned long long globaltimer() { static unsigned long long t = 0; return t += 1000000000000000000ull; }

//- The graph being captured, or null: its calls are kept instead of made
extern std::vector<std::function<void()>>* capture;

//- Every argument is evaluated once and copied, as in a launch
template<class F, class... A> void launch(const int grid, const int block, F f, A... a)
{
    const auto go = [=]
    {
        auto body = [&] { f(a...); };
        launchImpl(grid, block, [](void* p) { (*static_cast<decltype(body)*>(p))(); }, &body);
    };
    if (capture) capture->push_back(go);
    else go();
}

template<class T> T shuffle(const T v, const int from)
{
    static_assert(sizeof(T) <= sizeof(double), "one slot per lane");
    const int t = threadIdx.x;
    double* w = warpSlots + 2*(t & ~31) + (warpTurn[t] ^= 1)*32;
    std::memcpy(w + (t & 31), &v, sizeof(T));
    barrier(true);
    T r;
    std::memcpy(&r, w + from, sizeof(T));
    return r;
}
}

inline void __syncthreads() { cushim::barrier(false); }
template<class T> T __shfl_down_sync(unsigned, const T v, const int o)
{
    const int l = threadIdx.x & 31;
    return cushim::shuffle(v, l + o < 32 ? l + o : l);
}
template<class T> T __shfl_sync(unsigned, const T v, const int from) { return cushim::shuffle(v, from & 31); }

template<class T, class Op> T cushimAtomic(T* p, Op op)
{
    T old, now;
    __atomic_load(p, &old, __ATOMIC_RELAXED);
    do { now = op(old); } while (!__atomic_compare_exchange(p, &old, &now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return old;
}
template<class T, class U> T atomicAdd(T* p, const U v) { return cushimAtomic(p, [=](T o) { return T(o + v); }); }
template<class T, class U> T atomicMax(T* p, const U v) { return cushimAtomic(p, [=](T o) { return std::max(o, T(v)); }); }
template<class T, class U> T atomicMin(T* p, const U v) { return cushimAtomic(p, [=](T o) { return std::min(o, T(v)); }); }
template<class T, class U> T atomicExch(T* p, const U v) { return cushimAtomic(p, [=](T) { return T(v); }); }
template<class T, class C, class U> T atomicCAS(T* p, const C cmp, const U v)
{
    T old = T(cmp), now = T(v);
    __atomic_compare_exchange(p, &old, &now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return old;
}

inline double __dmul_rn(const double a, const double b) { return a*b; }
inline double __dadd_rn(const double a, const double b) { return a + b; }
inline double __dsub_rn(const double a, const double b) { return a - b; }
inline float __double2float_rn(const double a) { return float(a); }
inline long long __double_as_longlong(const double d) { long long l; std::memcpy(&l, &d, 8); return l; }
inline double __longlong_as_double(const long long l) { double d; std::memcpy(&d, &l, 8); return d; }

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
typedef struct cushimStream* cudaStream_t;
typedef std::vector<std::function<void()>>*cudaGraph_t, *cudaGraphExec_t;
typedef std::chrono::steady_clock::time_point* cudaEvent_t;
enum { cudaHostAllocMapped = 2, cudaStreamNonBlocking = 1 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeThreadLocal };

inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "out of memory"; }
template<class T> cudaError_t cudaMalloc(T** p, const size_t n)
{
    *p = static_cast<T*>(std::aligned_alloc(64, (n + 64)/64*64));
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
template<class T> cudaError_t cudaMallocHost(T** p, const size_t n) { return cudaMalloc(p, n); }
template<class T> cudaError_t cudaHostAlloc(T** p, const size_t n, unsigned) { return cudaMalloc(p, n); }
template<class T> cudaError_t cudaHostGetDevicePointer(T** d, void* h, unsigned) { *d = static_cast<T*>(h); return cudaSuccess; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { return cudaFree(p); }
inline cudaError_t cudaMemcpy(void* d, const void* s, const size_t n, cudaMemcpyKind) { std::memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, const size_t n, cudaMemcpyKind k, cudaStream_t = nullptr) 
{
    if (cushim::capture) cushim::capture->push_back([=] { cudaMemcpy(d, s, n, k); });
    else cudaMemcpy(d, s, n, k);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* d, const int v, const size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, const int v, const size_t n, cudaStream_t = nullptr)
{
    if (cushim::capture) cushim::capture->push_back([=] { cudaMemset(d, v, n); });
    else cudaMemset(d, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) { *ms = std::chrono::duration<float, std::milli>(*b - *a).count(); return cudaSuccess; }

inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode)
{
    cushim::capture = new std::vector<std::function<void()>>;
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g)
{
    *g = cushim::capture;
    cushim::capture = nullptr;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned)
{
    *e = new std::vector<std::function<void()>>(*g);
    return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t g) { delete g; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t)
{
    for (const auto& call : *g) call();
    return cudaSuccess;
}

#endif
