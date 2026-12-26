#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
static id<MTLLibrary> tryCompile(id<MTLDevice> d, const char* name, NSString* body) {
    NSString* src = [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:body];
    NSError* e = nil; MTLCompileOptions* o = [MTLCompileOptions new];
    id<MTLLibrary> l = [d newLibraryWithSource:src options:o error:&e];
    printf("%-34s %s\n", name, l ? "COMPILES" : [[[e localizedDescription] componentsSeparatedByString:@"\n"][0] UTF8String]);
    return l;
}
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    printf("device: %s  unified=%d  metal3=%d\n", [[d name] UTF8String], (int)[d hasUnifiedMemory], (int)[d supportsFamily:MTLGPUFamilyMetal3]);
    printf("maxBufferLength: %.1f GB  recommendedMaxWorkingSet: %.1f GB\n", [d maxBufferLength]/1e9, [d recommendedMaxWorkingSetSize]/1e9);
    tryCompile(d, "native double", @"kernel void k(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { double t = 1.0; x[i] = float(t); }");
    tryCompile(d, "#define double float", @"#define double float\nkernel void k(device double* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { double t = 2.0*x[i]; x[i] = double(t) + 1.0; }");
    tryCompile(d, "atomic_float fetch_add", @"kernel void k(device atomic_float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { atomic_fetch_add_explicit(a, 1.0f, memory_order_relaxed); }");
    tryCompile(d, "atomic_uint CAS float add", @"kernel void k(device atomic_uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { uint o = atomic_load_explicit(a, memory_order_relaxed); while (!atomic_compare_exchange_weak_explicit(a, &o, as_type<uint>(as_type<float>(o) + 1.0f), memory_order_relaxed, memory_order_relaxed)) {} }");
    tryCompile(d, "pointer cast from byte base", @"kernel void k(device uchar* base [[buffer(0)]], uint i [[thread_position_in_grid]]) { device float* x = (device float*)(base + 64); x[i] = 1.0f; }");
    tryCompile(d, "reinterpret_cast pointer", @"kernel void k(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { const float4 a = reinterpret_cast<const device float4*>(v)[i]; v[i] = a.x; }");
    tryCompile(d, "template + reference + size_t", @"template<class T> T sq(const T& a) { return a*a; }\nkernel void k(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[size_t(i)] = sq(v[i]); }");
    tryCompile(d, "long long 64-bit int", @"kernel void k(device long* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] = long(i) << 40; }");
    tryCompile(d, "threadgroup mem + barrier + simd", @"kernel void k(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { threadgroup float s[8]; float a = simd_shuffle_down(v[i], 1); if (t < 8) s[t] = a; threadgroup_barrier(mem_flags::mem_threadgroup); v[i] = s[0]; }");
    // CUDA-style: struct of raw device pointers handed to the kernel through one argument buffer (gpuAddress)
    id<MTLLibrary> lib = tryCompile(d, "struct-of-pointers args", @"#define double float\nstruct DMesh { int n; device double* x; device double* y; };\nstruct Args { DMesh m; float a; device atomic_uint* cnt; };\nkernel void kAxpy(const device Args& A [[buffer(0)]], uint gid [[thread_position_in_grid]]) { const int i = int(gid); if (i >= A.m.n) return; double t = 2.0*A.m.x[i]; A.m.y[i] += A.a*t; atomic_fetch_add_explicit(A.cnt, 1u, memory_order_relaxed); }");
    if (!lib) return 1;
    NSError* e = nil;
    id<MTLComputePipelineState> ps = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"kAxpy"] error:&e];
    if (!ps) { printf("pipeline: %s\n", [[e localizedDescription] UTF8String]); return 1; }
    const int n = 1000000;
    id<MTLBuffer> arena = [d newBufferWithLength:n*8+64 options:MTLResourceStorageModeShared]; // x and y sub-allocated from one arena
    id<MTLBuffer> cnt = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
    float* x = (float*)[arena contents]; float* y = x + n;
    for (int i = 0; i < n; i++) { x[i] = float(i); y[i] = 1.0f; }
    struct HArgs { int n; int pad; uint64_t x, y; float a; int pad2; uint64_t cnt; } h = { n, 0, [arena gpuAddress], [arena gpuAddress] + uint64_t(n)*4, 0.5f, 0, [cnt gpuAddress] };
    id<MTLBuffer> args = [d newBufferWithBytes:&h length:sizeof h options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [d newCommandQueue];
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    const int reps = 200;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps]; [enc setBuffer:args offset:0 atIndex:0];
    [enc useResource:arena usage:MTLResourceUsageRead|MTLResourceUsageWrite]; [enc useResource:cnt usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    for (int r = 0; r < reps; r++) [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    double dt = CFAbsoluteTimeGetCurrent() - t0;
    if ([cb error]) { printf("run error: %s\n", [[[cb error] localizedDescription] UTF8String]); return 1; }
    printf("struct-of-pointers kernel ran: y[10]=%g (expect %g), count=%u (expect %u)\n", y[10], 1.0f + reps*0.5f*2.0f*10, *(unsigned*)[cnt contents], (unsigned)(n*reps));
    printf("%d dispatches of 1M-element axpy in one command buffer: %.2f ms total, %.1f us each, ~%.0f GB/s\n", reps, dt*1e3, dt*1e6/reps, reps*12.0*n/dt/1e9);
    // host round trip cost: one tiny command buffer, commit + wait
    t0 = CFAbsoluteTimeGetCurrent();
    for (int r = 0; r < 200; r++) { id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [c computeCommandEncoder]; [en setComputePipelineState:ps]; [en setBuffer:args offset:0 atIndex:0]; [en useResource:arena usage:MTLResourceUsageRead|MTLResourceUsageWrite]; [en useResource:cnt usage:MTLResourceUsageRead|MTLResourceUsageWrite]; [en dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [c commit]; [c waitUntilCompleted]; }
    printf("commit+wait round trip (tiny kernel): %.0f us each\n", (CFAbsoluteTimeGetCurrent() - t0)*1e6/200);
} return 0; }
