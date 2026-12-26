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

const char* kFillCopySource = R"MSL(
#include <metal_stdlib>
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
)MSL";
struct FillArgs { uint64_t dst, bytes; uint32_t value; };
struct CopyArgs { uint64_t dst, src, bytes; };

gsmLibrary fillCopyLib = {"gsMetal", kFillCopySource, nullptr};
gsmKernel fill4 = {&fillCopyLib, "gsmFill4", sizeof(FillArgs), nullptr};
gsmKernel fill1 = {&fillCopyLib, "gsmFill1", sizeof(FillArgs), nullptr};
gsmKernel copy4 = {&fillCopyLib, "gsmCopy4", sizeof(CopyArgs), nullptr};
gsmKernel copy1 = {&fillCopyLib, "gsmCopy1", sizeof(CopyArgs), nullptr};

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

    Runtime()
    {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::string("gsMetal: no Metal device");
        queue = [dev newCommandQueue];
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
                [last waitUntilCompleted];
                n.waits++;
                for (id<MTLCommandBuffer> c : inFlight)
                {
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
        if (++inEncoder >= kCommitEvery) commit();
    }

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

} // namespace


void gsmLaunch(gsmKernel& k, const long grid, const long block, const void* args)
{
    if (grid <= 0) return;
    @autoreleasepool
    {
        gsmOp op;
        op.pso = pipeline(k);
        op.grid = grid;
        op.block = block;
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


cudaError_t cudaFree(void* p)
{
    if (!p) return cudaSuccess;
    Runtime& r = rt();
    Arena* a = r.find(p);
    if (!a) return cudaErrorInvalidValue;
    size_t off = reinterpret_cast<uint64_t>(p) - a->base;
    auto u = a->used.find(off);
    if (u == a->used.end()) return cudaErrorInvalidValue;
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
