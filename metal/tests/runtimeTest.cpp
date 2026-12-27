// runtimeTest: self-test of metal/runtime without OpenFOAM or the translator.
//   runtimeTest path/to/gsPrelude.metal
#include "gsMetal.h"
#include "../frontend/gpuSimpleFoam/firstBest.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <mach/mach.h>
#include <sstream>
#include <string>
#include <vector>

static const char* body = R"MSL(
struct Mesh { int n; device const gsReal* x; device gsReal* y; };
struct Axpy { Mesh m; float a; device gsReal* sum; };
kernel void kAxpy(constant Axpy& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    threadgroup gsReal gsm_tg[8];
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    gsReal v = 0;
    if (i < A.m.n) { A.m.y[i] += A.a*A.m.x[i]; v = A.m.y[i]; }
    gsm_blockAdd(gsm_tg, gsm_lane, gsm_simd, v, A.sum);
}
struct Op { int n; device int* v; int mul; int add; };
kernel void kMulAdd(constant Op& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < A.n) A.v[i] = A.v[i]*A.mul + A.add;
}
struct Lanes { device int* bad; };
kernel void kLanes(constant Lanes& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    if (gsm_lane != (threadIdx.x & 31) || gsm_simd != (threadIdx.x >> 5)) atomicAdd(A.bad, 1);
    const int d = __shfl_down_sync(0xffffffff, int(threadIdx.x), 16);
    if (d != int(gsm_lane < 16 ? threadIdx.x + 16 : threadIdx.x)) atomicAdd(A.bad, 1);
}
struct Hot { int n; device gsReal* s; };
kernel void kHot(constant Hot& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < A.n) atomicAdd(&A.s[i & 3], 1.0f);
}
struct Fin { device gsReal* v; device int* r; };
kernel void kFinite(constant Fin& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    A.r[0] = isfinite(A.v[0]) ? 1 : 0; A.r[1] = isfinite(A.v[1]) ? 1 : 0; A.r[2] = isfinite(A.v[2]) ? 1 : 0;
    A.r[3] = tanh(1e4f*A.v[0]) == 1 ? 1 : 0;
}
struct DetCancel { int n; device gsReal* sum; };
kernel void kDetCancel(constant DetCancel& A [[buffer(0)]], device GsmRedBuf& gsm_red [[buffer(1)]], GSM_KERNEL_PARAMS)
{
    threadgroup float2 gsm_tg[512];
    uint gsm_rslot = 0;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    gsReal v = 0;
    if (i < A.n) v = ((i & 1) ? -1.0f : 1.0f) + 1e-7f * float((i % 17) + 1);
    gsm_blockAddDet(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, v, A.sum);
}
struct Det3 { int n, skip; device gsReal* sum; };
kernel void kDet3(constant Det3& A [[buffer(0)]], device GsmRedBuf& gsm_red [[buffer(1)]], GSM_KERNEL_PARAMS)
{
    threadgroup float2 gsm_tg[128*9];
    uint gsm_rslot = 0;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    gsReal v[3] = {0, 0, 0}, w[9];
    int iw[9];
    for (int j = 0; j < 9; j++) { w[j] = i < A.n ? 0.125f*float((j + 1)*((i + j) % 7)) : 0.0f; iw[j] = 11 - j; }
    if (i < A.n) { v[0] = 1.0f + 1e-7f*float(i % 13); v[1] = float(i % 5) - 2.0f; v[2] = 0.25f*float(i % 3); }
    const int idx[3] = {0, A.skip ? -1 : 1, 2};
    gsm_blockAddNDet<3>(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, v, A.sum, idx);
    gsm_blockAddNDet<9>(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, w, A.sum, iw);
    gsm_blockAddDet(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, i < A.n ? float(i % 2) : 0.0f, A.sum + 12);
}
)MSL";

static gsmLibrary lib = {"test", nullptr, nullptr};
#define ARGS(k) template<class... A> static k##_Args make(A... a) { return k##_Args{a...}; } static gsmKernel& kernel() { static gsmKernel g = {&lib, #k, sizeof(k##_Args), nullptr}; return g; }
struct Mesh { int n; const gsReal* x; gsReal* y; };
struct kAxpy_Args { Mesh m; float a; gsReal* sum; ARGS(kAxpy) };
struct kMulAdd_Args { int n; int* v; int mul, add; ARGS(kMulAdd) };
struct kLanes_Args { int* bad; ARGS(kLanes) };
struct kHot_Args { int n; gsReal* s; ARGS(kHot) };
struct kFinite_Args { gsReal* v; int* r; ARGS(kFinite) };
struct kDetCancel_Args
{
    int n; gsReal* sum;
    static kDetCancel_Args make(int n, gsReal* sum) { return {n, sum}; }
    static gsmKernel& kernel() { static gsmKernel g = {&lib, "kDetCancel", sizeof(kDetCancel_Args), nullptr, true}; return g; }
};
struct kDet3_Args
{
    int n, skip; gsReal* sum;
    static kDet3_Args make(int n, gsReal* sum, int skip = 0) { return {n, skip, sum}; }
    static gsmKernel& kernel() { static gsmKernel g = {&lib, "kDet3", sizeof(kDet3_Args), nullptr, true}; return g; }
};

static int failures = 0;
static void check(const bool ok, const std::string& what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failures++;
}
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("FAIL  %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static double footprintMB()
{
    task_vm_info_data_t i;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&i), &c);
    return i.phys_footprint/1e6;
}

int main(int argc, char** argv) try
{
    std::ifstream f(argc > 1 ? argv[1] : "");
    if (!f) { std::fprintf(stderr, "usage: runtimeTest gsPrelude.metal\n"); return 2; }
    std::stringstream ss;
    ss << f.rdbuf() << body;
    const std::string src = ss.str();
    lib.source = src.c_str();
    gsmCompileAll(lib);
    check(true, "library compiles at the pinned language version, atomic_float included");

    {
        const int n = 1000003;
        std::vector<gsReal> x(n), y(n), out(n);
        double sum = 0;
        for (int i = 0; i < n; i++) { x[i] = std::sin(0.01f*i); y[i] = 0.5f + (i % 7); }
        gsReal *dx, *dy, *ds;
        CK(cudaMalloc(&dx, n*sizeof(gsReal)));
        CK(cudaMalloc(&dy, n*sizeof(gsReal)));
        CK(cudaMalloc(&ds, sizeof(gsReal)));
        CK(cudaMemcpy(dx, x.data(), n*sizeof(gsReal), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dy, y.data(), n*sizeof(gsReal), cudaMemcpyHostToDevice));
        CK(cudaMemset(ds, 0, sizeof(gsReal)));
        GS_LAUNCH(kAxpy, (n + 255)/256, 256, 0, Mesh{n, dx, dy}, 2.5f, ds);
        CK(cudaMemcpy(out.data(), dy, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
        gsReal s = 0;
        CK(cudaMemcpy(&s, ds, sizeof(gsReal), cudaMemcpyDeviceToHost));
        double err = 0;
        for (int i = 0; i < n; i++)
        {
            const double e = double(y[i]) + 2.5*double(x[i]);
            sum += e;
            err = std::max(err, std::fabs(e - out[i]));
        }
        check(err < 1e-6, "struct-of-pointers axpy, 1M: max error " + std::to_string(err));
        check(std::fabs(s/sum - 1) < 1e-5, "block reduction, 1M: relative error " + std::to_string(s/sum - 1));
        check(*gsmHostPtr(ds) == s, "gsmHostPtr sees the device value");
        CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(ds));
        check(gsmStats().bytesAllocated == 0, "all device memory returned");
        check(cudaFree(dx) != cudaSuccess && cudaMemset(x.data(), 0, 4) != cudaSuccess,
            "a stale and a host pointer are refused");
    }
    {
        int* bad;
        CK(cudaMalloc(&bad, sizeof(int)));
        GS_LAUNCH(kLanes, 100, 256, 0, bad);
        CK(cudaDeviceSynchronize());
        check(*gsmHostPtr(bad) == 0, "SIMD width 32, lanes in thread order, CUDA shuffle semantics");
        gsReal* s;
        CK(cudaMalloc(&s, 4*sizeof(gsReal)));
        GS_LAUNCH(kHot, 4000, 256, 0, 1000000, s);
        CK(cudaDeviceSynchronize());
        const gsReal* h = gsmHostPtr(s);
        check(h[0] == 250000 && h[1] == 250000 && h[2] == 250000 && h[3] == 250000,
            "1M contended atomic float adds lose none");
        gsReal* v = gsmHostPtr(s);
        v[0] = 1; v[1] = INFINITY; v[2] = NAN;
        int* r;
        CK(cudaMalloc(&r, 4*sizeof(int)));
        GS_LAUNCH(kFinite, 1, 1, 0, s, r);
        CK(cudaDeviceSynchronize());
        const int* q = gsmHostPtr(r);
        check(q[0] == 1 && q[1] == 0 && q[2] == 0, "isfinite is not optimised away");
        check(q[3] == 1, "tanh of a large value is 1");
        CK(cudaFree(bad)); CK(cudaFree(s)); CK(cudaFree(r));

        const int nc = 1000000;
        double exact = 0;
        for (int i = 0; i < nc; i++) exact += double(((i & 1) ? -1.0f : 1.0f) + 1e-7f * float((i % 17) + 1));
        gsReal* dc;
        CK(cudaMalloc(&dc, sizeof(gsReal)));
        gsReal runs[3] = {};
        for (int r0 = 0; r0 < 3; r0++)
        {
            CK(cudaMemset(dc, 0, sizeof(gsReal)));
            GS_LAUNCH(kDetCancel, (nc + 255)/256, 256, 0, nc, dc);
            CK(cudaMemcpy(&runs[r0], dc, sizeof(gsReal), cudaMemcpyDeviceToHost));
        }
        const double relDet = std::fabs(double(runs[0]) - exact) / std::fabs(exact);
        check(relDet < 1e-6 && runs[0] == runs[1] && runs[1] == runs[2],
            "deterministic 48-bit two-stage reduction (cancelled 1M sum): rel err " + std::to_string(relDet));
        CK(cudaFree(dc));

        // three, nine and one reductions in a row in the same threadgroup memory, in
        // one block, on both sides of the 256-block finishing threshold,
        // and across more than one unrolled batch of 2048 partials
        gsReal* d3;
        CK(cudaMalloc(&d3, 13*sizeof(gsReal)));
        for (const int n3 : {200, 257, 256*256, 256*256 + 1, 1000003})
        {
            // Leave slot 1 empty in each finishing kernel. Slot 9 must still be summed.
            const bool skip = n3 == 257 || n3 == 256*256 + 1;
            double ex[13] = {};
            for (int i = 0; i < n3; i++)
            {
                ex[0] += double(1.0f + 1e-7f*float(i % 13));
                if (!skip) ex[1] += double(float(i % 5) - 2.0f);
                ex[2] += double(0.25f*float(i % 3));
                for (int j = 0; j < 9; j++) ex[11 - j] += 0.125*((j + 1)*((i + j) % 7));
                ex[12] += i % 2;
            }
            gsReal got[2][13];
            long launches = 0;
            for (int r0 = 0; r0 < 2; r0++)
            {
                CK(cudaMemset(d3, 0, 13*sizeof(gsReal)));
                const long l0 = gsmStats().launches;
                GS_LAUNCH(kDet3, (n3 + 255)/256, 256, 0, n3, d3, skip);
                launches = gsmStats().launches - l0;
                CK(cudaMemcpy(got[r0], d3, 13*sizeof(gsReal), cudaMemcpyDeviceToHost));
            }
            double worst = 0;
            bool same = true;
            for (int j = 0; j < 13; j++)
            {
                worst = std::fmax(worst, std::fabs(double(got[0][j]) - ex[j])/std::fmax(1.0, std::fabs(ex[j])));
                same = same && got[0][j] == got[1][j];
            }
            check(worst < 1e-6 && same && launches == (n3 > 256 ? 2 : 1),
                "thirteen 48-bit reductions in " + std::to_string((n3 + 255)/256) + " block(s), "
                + std::to_string(launches) + " launch(es): rel err " + std::to_string(worst));
        }
        CK(cudaFree(d3));

        // launches of all sizes, back to back
        const int sizes[] = {1000003, 700, 37000, 4100, 205000}, nRep = 600;
        CK(cudaMalloc(&d3, 5*nRep*13*sizeof(gsReal)));
        for (int r0 = 0; r0 < 5*nRep; r0++) GS_LAUNCH(kDet3, (sizes[r0 % 5] + 255)/256, 256, 0, sizes[r0 % 5], d3 + 13*r0);
        CK(cudaDeviceSynchronize());
        int wrong = 0;
        for (int r0 = 5; r0 < 5*nRep; r0++) wrong += std::memcmp(gsmHostPtr(d3) + 13*r0, gsmHostPtr(d3) + 13*(r0 % 5), 13*sizeof(gsReal)) != 0;
        check(wrong == 0, std::to_string(5*nRep) + " launches of 13 reductions each: " + std::to_string(wrong) + " differ from the first of their size");
        CK(cudaFree(d3));
    }
    {
        // order matters: v = ((v*3 + 1)*5 + 2) after a fill, three dispatches
        const int n = 100000;
        int *v, *w;
        CK(cudaMalloc(&v, n*sizeof(int)));
        CK(cudaMalloc(&w, n*sizeof(int)));
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t g;
        cudaGraphExec_t e;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        GS_LAUNCH(kMulAdd, (n + 255)/256, 256, st, n, v, 3, 1);
        GS_LAUNCH(kMulAdd, (n + 255)/256, 256, st, n, v, 5, 2);
        CK(cudaMemcpyAsync(w, v, n*sizeof(int), cudaMemcpyDeviceToDevice, st));
        check(cudaDeviceSynchronize() == cudaErrorNotSupported, "synchronising inside a capture is refused");
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
        CK(cudaDeviceSynchronize());
        check(gsmHostPtr(w)[n - 1] == 0, "capture records without running");
        for (int r = 0; r < 5; r++) CK(cudaGraphLaunch(e, st));
        CK(cudaDeviceSynchronize());
        int ref = 0;
        for (int r = 0; r < 5; r++) ref = (ref*3 + 1)*5 + 2;
        bool ok = true;
        for (int i = 0; i < n; i++) ok = ok && gsmHostPtr(w)[i] == ref;
        check(ok, "3-op graph replayed 5 times in order: " + std::to_string(gsmHostPtr(w)[0]));
        CK(cudaMemset(v, 0xff, 7));
        CK(cudaDeviceSynchronize());
        const unsigned char* b = reinterpret_cast<unsigned char*>(gsmHostPtr(v));
        check(b[6] == 0xff && b[7] == (unsigned(ref) >> 24), "unaligned memset stops at its last byte");
        CK(cudaGraphExecDestroy(e));

        for (int r = 0; r < 1000; r++) GS_LAUNCH(kMulAdd, 1, 256, st, 256, v, 1, 0);
        CK(cudaDeviceSynchronize());
        const double m0 = footprintMB();
        for (int r = 0; r < 10000; r++)
        {
            GS_LAUNCH(kMulAdd, 1, 256, st, 256, v, 1, 1);
            if (r % 100 == 99) CK(cudaDeviceSynchronize());
        }
        const double grown = footprintMB() - m0;
        check(grown < 5, "10,000 launches grow the footprint by " + std::to_string(grown) + " MB");
        CK(cudaFree(v)); CK(cudaFree(w));
        CK(cudaStreamDestroy(st));
    }
    {
        // 300 rows of 1 to 13 entries: 16-bit columns if all fit, and then every 256 rows
        // sorted by length if most have the same, with each entry where the map says
        const int n = 300, nS = 10;
        for (const bool alike : {true, false})
        for (const int far : {32767, -32768, 40000})
        {
            std::vector<int> r(1, 0);
            for (int i = 0; i < n; i++) r.push_back(r.back() + (alike && i % 4 ? 7 : 1 + (i*7) % 13));
            int *rowPtr, *ss, *sc, *sm;
            CK(cudaMalloc(&rowPtr, (n + 1)*4)); CK(cudaMalloc(&ss, (nS + 1)*4)); CK(cudaMalloc(&sm, r[n]*4));
            std::copy(r.begin(), r.end(), gsmHostPtr(rowPtr));
            int *s = gsmHostPtr(ss), *m = gsmHostPtr(sm);
            s[0] = 0;
            for (int q = 0; q < nS; q++)
            {
                int w = 0;
                for (int i = 32*q; i < std::min(n, 32*q + 32); i++) w = std::max(w, r[i + 1] - r[i]);
                s[q + 1] = s[q] + 32*w;
            }
            const int before = s[nS];
            CK(cudaMalloc(&sc, size_t(before)*4));
            const auto col = [&](const int i, const int j) { return i + (i == 77 && j == 0 ? far : 3*j - 5); };
            for (int i = 0; i < n; i++)
                for (int j = 0; j < r[i + 1] - r[i]; j++)
                    gsmHostPtr(sc)[m[r[i] + j] = s[i/32] + 32*j + i % 32] = col(i, j);
            int* c = gsmShortCols(sc, ss, sm, rowPtr, n);
            const bool isShort = reinterpret_cast<uint64_t>(c) & 1, sorted = reinterpret_cast<uint64_t>(c) & 2;
            bool ok = isShort == (far >= -32767 && far <= 32767) && sorted == (isShort && alike) && (sorted ? s[nS] < 0.8*before : s[nS] == before);
            const unsigned char* const at = reinterpret_cast<const unsigned char*>(gsmHostPtr(sc));
            const short* const cols = reinterpret_cast<const short*>(at + (sorted ? 512 : 0));      // 300 rows: two times 256 bytes
            for (int p = n; p < 512 && sorted; p++) ok = ok && at[p] == p % 256;      // read, too, by threads without a row
            for (int i = 0; i < n && ok; i++)
                for (int j = 0; j < r[i + 1] - r[i] && ok; j++)
                {
                    const int k = m[r[i] + j], q = int(std::upper_bound(s, s + nS + 1, k) - s) - 1;
                    const int row = sorted ? 256*(q/8) + at[32*q + k % 32] : 32*q + k % 32;
                    ok = row == i && (k - s[q])/32 == j && (isShort ? i + cols[k] : gsmHostPtr(sc)[k]) == col(i, j);
                }
            check(ok, "columns up to " + std::to_string(far) + " from the row are kept in " + (isShort ? "16 bits" : "32 bits") + (sorted ? ", the rows sorted: " : ": ")
                + std::to_string(before) + " -> " + std::to_string(s[nS]) + " entries");
            CK(cudaFree(c)); CK(cudaFree(ss)); CK(cudaFree(sm)); CK(cudaFree(rowPtr));
        }
    }
    {
        // reading at a mark waits for what was launched before it, not for the rest
        const int n = 1 << 24;
        int *v, *w;
        CK(cudaMalloc(&v, 1024));
        CK(cudaMalloc(&w, size_t(n)*4));
        CK(cudaMemset(v, 0, 1024));
        CK(cudaMemset(w, 0, size_t(n)*4));
        CK(cudaDeviceSynchronize());
        GS_LAUNCH(kMulAdd, 1, 256, 0, 256, v, 1, 7);
        gsmMark();
        const auto t0 = std::chrono::steady_clock::now();
        const auto ms = [&]{ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        for (int r = 0; r < 100; r++) GS_LAUNCH(kMulAdd, (n + 255)/256, 256, 0, n, w, 1, 1);
        int got = 0, last = 0;
        CK(gsmReadAtMark(&got, v + 255, 4));
        const double early = ms();
        CK(gsmReadAtMark(&got, v + 255, 4));
        CK(cudaMemcpy(&last, w + n - 1, 4, cudaMemcpyDeviceToHost));
        const double all = ms();
        char line[96];
        std::snprintf(line, sizeof line, "a read at a mark: %.1f ms, the work launched after it: %.1f ms", early, all);
        check(got == 7 && last == 100 && early < 0.5*all, line);

        // the same from another thread, while this one goes on launching
        GS_LAUNCH(kMulAdd, 1, 256, 0, 256, v, 1, 7);
        const int* const onHost = gsmHostPtr(v);
        auto other = std::async(std::launch::async, [onHost, there = gsmMarkToWaitFor()] { return there() ? onHost[255] : -1; });
        for (int r = 0; r < 100; r++) GS_LAUNCH(kMulAdd, (n + 255)/256, 256, 0, n, w, 1, 1);
        const bool first = other.wait_for(std::chrono::duration<double, std::milli>(0.5*all)) == std::future_status::ready;
        CK(cudaMemcpy(&last, w + n - 1, 4, cudaMemcpyDeviceToHost));
        check(other.get() == 14 && first && last == 200, "another thread waits for a mark while this one launches");
        CK(cudaFree(v));
        CK(cudaFree(w));
    }
    {
        int* v;
        CK(cudaMalloc(&v, 1024));
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int r = 0; r < 200; r++) { GS_LAUNCH(kMulAdd, 1, 256, 0, 256, v, 1, 1); CK(cudaDeviceSynchronize()); }
        cudaEventRecord(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        std::printf("info  launch + synchronise round trip: %.0f us\n", ms*1000/200);
        CK(cudaFree(v));
    }
    {
        // the function objects' search against OpenFOAM's loop: ties, both zeros, NaN, less than 8 cells, several blocks
        const double values[] = {-2, -1, -0.0, 0.0, 1, 2, 2, NAN};
        bool same = true;
        for (int t = 0; t < 20000; t++)
        {
            double v[3000];
            const int n = 1 + std::rand() % (t % 20 ? 40 : 3000);
            const int kinds = 1 + std::rand() % 8;      // few: the best value may come late or be the only one
            for (int i = 0; i < n; i++) v[i] = values[std::rand() % 50 ? std::rand() % kinds : std::rand() % 8];
            int least = 0, greatest = 0;
            for (int i = 0; i < n; i++)
            {
                if (v[i] < v[least]) least = i;
                if (v[i] > v[greatest]) greatest = i;
            }
            const auto value = [&](const int i) { return v[i]; };
            same = same && firstBest(n, value, std::less<double>()) == least
                && firstBest(n, value, std::greater<double>()) == greatest;
        }
        check(same, "firstBest finds the cells that OpenFOAM's loop finds");
    }
    std::printf("%s\n", failures ? "FAILED" : "all runtime tests passed");
    return failures != 0;
}
catch (const std::string& e)
{
    std::printf("FAIL  %s\n", e.c_str());
    return 1;
}
