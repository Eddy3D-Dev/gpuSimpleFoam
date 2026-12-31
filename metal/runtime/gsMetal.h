// gsMetal.h: the part of the CUDA runtime that gpuSimpleFoam uses, on Metal.
//
// Device pointers are GPU virtual addresses, so host code may do arithmetic on
// them and copy them into structs, but must not dereference them; gsmHostPtr()
// gives the shared-memory address of the same byte. Every stream maps to one
// serial queue. Not thread-safe: one host thread drives the GPU.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#ifndef gsMetal_h
#define gsMetal_h

#include <functional>
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <cstring>

typedef float gsReal;

// ------------------------------------------------------------------ kernels

//- One upstream file's kernels: MSL source, compiled on first use
struct gsmLibrary
{
    const char* name;
    const char* source;
    void* impl;
};

//- One kernel, looked up on first launch
struct gsmKernel
{
    gsmLibrary* lib;
    const char* name;
    size_t argBytes;
    void* impl;
    bool reduces;
    int cols = -1;              // where the arguments hold a SELL matrix's columns (gsmShortCols)
    void* ofFormat[3] = {};     // then impl for each further format of them
};

//- Queue grid threadgroups of block threads; throws std::string on failure
void gsmLaunch(gsmKernel& k, long grid, long block, const void* args);

//- Compile every kernel of a library now; throws std::string on failure
void gsmCompileAll(gsmLibrary& lib);

//- Shared-memory address of a device address (null if it is not one)
void* gsmHostPtrRaw(const void* devicePtr);
template<class T> T* gsmHostPtr(T* p)
{
    return static_cast<T*>(gsmHostPtrRaw(p));
}

struct gsmCounters { long launches, commits, waits; size_t bytesAllocated; };
gsmCounters gsmStats();

//- Profile, when GS_METAL_PROF is set: 1 prints a line of running totals per
//  call (GPU time as of the last wait) and, at exit, the waits for the GPU by
//  the kernel launched before each; 2 runs every launch in a command buffer
//  of its own and prints the GPU time per kernel at exit instead; 3 splits
//  that table by grid size as well. The tables count from call
//  GS_METAL_PROF_FROM on.
void gsmProfTick(const char* label);

// kFoo_Args is generated next to the host code, with a static kernel()
#define GS_LAUNCH(kernelName, grid, block, stream, ...)                        \
    do                                                                         \
    {                                                                          \
        (void)(stream);                                                        \
        const kernelName##_Args gsmA_ = kernelName##_Args::make(__VA_ARGS__);                       \
        gsmLaunch(kernelName##_Args::kernel(), (grid), (block), &gsmA_);       \
    } while (0)

// ------------------------------------------------------------- CUDA runtime

enum cudaError_t
{
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotSupported = 801,
    cudaErrorLaunchFailure = 719
};
enum cudaMemcpyKind
{
    cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost,
    cudaMemcpyDeviceToDevice, cudaMemcpyDefault
};
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal };

typedef struct gsmStream* cudaStream_t;
typedef struct gsmGraph* cudaGraph_t;
typedef struct gsmGraph* cudaGraphExec_t;
typedef struct gsmEvent* cudaEvent_t;

const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetLastError();

cudaError_t gsmMalloc(void** p, size_t bytes);
template<class T> cudaError_t cudaMalloc(T** p, const size_t bytes)
{
    void* v = nullptr;
    const cudaError_t e = gsmMalloc(&v, bytes);
    *p = static_cast<T*>(v);
    return e;
}
cudaError_t cudaFree(void*);

cudaError_t gsmMallocHost(void** p, size_t bytes);
template<class T> cudaError_t cudaMallocHost(T** p, const size_t bytes)
{
    void* v = nullptr;
    const cudaError_t e = gsmMallocHost(&v, bytes);
    *p = static_cast<T*>(v);
    return e;
}
cudaError_t cudaFreeHost(void*);

// Mapped host memory serves upstream's keep-warm kernel only, which is empty
// here (cu2metal.py STUB_KERNELS): there is no device address to hand out.
enum { cudaStreamNonBlocking = 0, cudaHostAllocMapped = 0 };
template<class T> cudaError_t cudaHostAlloc(T** p, const size_t bytes, unsigned)
{
    return cudaMallocHost(p, bytes);
}
template<class T> cudaError_t cudaHostGetDevicePointer(T** device, T*, unsigned)
{
    *device = nullptr;
    return cudaSuccess;
}

// std::max and std::min of the generated host code, where one argument became
// gsReal and the other stayed a double literal
template<class A, class B> inline typename std::common_type<A, B>::type gsmMax(const A& a, const B& b)
{
    return a < b ? b : a;
}
template<class A, class B> inline typename std::common_type<A, B>::type gsmMin(const A& a, const B& b)
{
    return b < a ? b : a;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind);
cudaError_t cudaMemset(void* dst, int value, size_t bytes);
inline cudaError_t cudaMemcpyAsync
(
    void* dst, const void* src, const size_t bytes, const cudaMemcpyKind kind,
    cudaStream_t = nullptr
)
{
    return cudaMemcpy(dst, src, bytes, kind);
}
inline cudaError_t cudaMemsetAsync
(
    void* dst, const int value, const size_t bytes, cudaStream_t = nullptr
)
{
    return cudaMemset(dst, value, bytes);
}

cudaError_t cudaDeviceSynchronize();
cudaError_t cudaStreamCreate(cudaStream_t*);
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
cudaError_t cudaStreamDestroy(cudaStream_t);
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaDeviceSynchronize(); }

//- Whether gsIterate waits for the GPU at the end of each of its phases, as
//  upstream does for the phase times it reports: only with GS_PHASE_TIMING=1,
//  or with upstream's GS_DEBUG, which prints times of its own. Without these
//  waits (about 0.2 ms each) a phase's time misses the work still queued at
//  its end and includes what the phase before left queued.
bool gsmPhaseTiming();

//- Marks a place in the queue. gsmReadAtMark copies to the host as cudaMemcpy does, but
//  waits only for what was launched before the last mark: what was launched since runs
//  on while the host reads and decides. That work must leave alone what is read.
void gsmMark();
cudaError_t gsmReadAtMark(void* host, const void* device, size_t bytes);

//- Marks a place too. The function returned waits until the GPU is there (false: it
//  failed) and may be called while another thread goes on driving the GPU.
std::function<bool()> gsmMarkToWaitFor();

//- The columns sc of a SELL-32 matrix (ss: the starts of its slices, sm: the place of
//  each CSR entry) as 16-bit offsets from the row, if they all fit: 6 instead of 8
//  bytes to read per entry. If most rows are of one length and padding is left to
//  save, the rows of each 256 are also sorted by their length, longest first: a slice
//  is as wide as its longest row. ss and sm follow; gsmRow in the prelude finds a
//  thread's row. Returns sc, with bit 0 set if it now holds shorts and bit 1 if the rows
//  are sorted; cudaFree takes any.
int* gsmShortCols(int* sc, int* ss, int* sm, const int* rowPtr, int n);

// Graphs: a recorded list of launches, fills and device copies
cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
cudaError_t cudaGraphDestroy(cudaGraph_t);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t);

// Events: recording one waits for the queue and reads the host clock
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);

// -------------------------------------------- mixed-precision (48-bit) Krylov

struct gsmAmgDD;
struct gsmBamgDD;
struct gsmKrylovResult
{
    int iters;
    double r0, r;
    bool converged, finite;
};

bool gsmUseFloatKrylov();

void gsmAmgFreeDD(gsmAmgDD*& st);
//- started: gsmAmgStartDD was called for this b and x, and nothing marked since.
//  rate: the change of ln(residual) per batch in the last solve of this kind, 0 if
//  unknown; updated here. As many batches as it says are needed go to the GPU at once;
//  those after the one that converges change nothing.
//  after: launches what the caller wants to know of x, calls gsmMark(), and may then
//  launch what the GPU can do while the host reads. Called whenever x was written.
gsmKrylovResult gsmAmgSolveDD
(
    gsmAmgDD*& st, int n, const int* ss, const int* sc, const gsReal* vds,
    float* vcycB, float* const* vcycXPtr,
    const gsReal* b, gsReal* x, float tolL1, int maxIter, int batch,
    void (*runVcycle)(void*), void* ctx,
    bool started = false, float* rate = nullptr, const std::function<void()>& after = nullptr
);
//- Launches the residual that gsmAmgSolveDD starts from and a mark, so that one wait
//  covers it and whatever was launched before; then the first batch, ahead iterations,
//  unless this is the first solve. If x turns out to need none, they are dropped.
void gsmAmgStartDD
(
    gsmAmgDD*& st, int n, const int* ss, const int* sc, const gsReal* vds,
    float* vcycB, const gsReal* b, const gsReal* x, int ahead = 0
);
//- Did the last solve converge, and would another one of the same system, to tolL1,
//  find anything to do?
bool gsmAmgAgainDD(const gsmAmgDD* st, float tolL1);

void gsmBamgFreeDD(gsmBamgDD*& st);
gsmKrylovResult gsmBamgSolveGcrDD
(
    gsmBamgDD*& st, int n, const int* rowPtr, const int* col, const gsReal* vd,
    float* vcycB, float* const* vcycXPtr,
    const gsReal* b, gsReal* x, double relTol, int maxIter,
    int restart, int stallRestarts, double stallFactor,
    void (*runVcycle)(void*), void* ctx
);

#endif
