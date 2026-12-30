// ddProbe: does double-float arithmetic (a value as an unevaluated sum of two
// floats) keep its extra digits on this GPU, and what does it cost?
//   ddProbe path/to/gsPrelude.metal
// The residual r = b - A x of a tridiagonal system, with the true r at 1e-10 of
// b, is computed on the GPU in float and in double-float and compared with the
// host's double.
#include "gsMetal.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const char* body = R"MSL(
struct dd { float hi, lo; };
inline dd twoSum(float a, float b) { float s = a + b; float bb = s - a; return dd{s, (a - (s - bb)) + (b - bb)}; }
inline dd operator+(dd a, dd b) { dd s = twoSum(a.hi, b.hi); return twoSum(s.hi, s.lo + a.lo + b.lo); }
inline dd operator-(dd a) { return dd{-a.hi, -a.lo}; }
inline dd operator*(float a, dd b) { float p = a*b.hi; return twoSum(p, fma(a, b.hi, -p) + a*b.lo); }
struct ResF { int n; device const float* x; device const float* b; device float* r; };
kernel void kResF(constant ResF& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i <= 0 || i >= A.n - 1) return;
    A.r[i] = A.b[i] - (2.0f*A.x[i] - A.x[i - 1] - A.x[i + 1]);
}
struct ResD { int n; device const dd* x; device const dd* b; device dd* r; };
kernel void kResD(constant ResD& A [[buffer(0)]], GSM_KERNEL_PARAMS)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i <= 0 || i >= A.n - 1) return;
    A.r[i] = A.b[i] + -(2.0f*A.x[i] + -A.x[i - 1] + -A.x[i + 1]);
}
)MSL";

static gsmLibrary lib = {"ddProbe", nullptr, nullptr};
#define ARGS(k) template<class... A> static k##_Args make(A... a) { return k##_Args{a...}; } static gsmKernel& kernel() { static gsmKernel g = {&lib, #k, sizeof(k##_Args), nullptr}; return g; }
struct dd { float hi, lo; };
struct kResF_Args { int n; const float* x; const float* b; float* r; ARGS(kResF) };
struct kResD_Args { int n; const dd* x; const dd* b; dd* r; ARGS(kResD) };
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("FAIL  %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static dd split(const double v) { const float h = float(v); return dd{h, float(v - double(h))}; }

int main(int argc, char** argv) try
{
    std::ifstream f(argc > 1 ? argv[1] : "");
    if (!f) { std::fprintf(stderr, "usage: ddProbe gsPrelude.metal\n"); return 2; }
    std::stringstream ss;
    ss << f.rdbuf() << body;
    const std::string src = ss.str();
    lib.source = src.c_str();
    gsmCompileAll(lib);

    const int n = 4000000;
    std::vector<double> x(n), b(n, 0), r(n, 0);
    for (int i = 0; i < n; i++) x[i] = 1 + std::sin(0.001*i);
    double bMax = 0;
    for (int i = 1; i < n - 1; i++)
    {
        // b and x as the GPU will hold them (48 bits), so that r below is what it should find
        const dd xi = split(x[i]), xm = split(x[i - 1]), xp = split(x[i + 1]);
        const double ax = 2*(double(xi.hi) + xi.lo) - (double(xm.hi) + xm.lo) - (double(xp.hi) + xp.lo);
        const dd bi = split(ax + 1e-10*std::cos(0.37*i));
        b[i] = double(bi.hi) + bi.lo;
        r[i] = b[i] - ax;
        bMax = std::max(bMax, std::fabs(x[i]));    // the scale of the terms that cancel
    }
    std::vector<float> xf(n), bf(n);
    std::vector<dd> xd(n), bd(n);
    for (int i = 0; i < n; i++) { xf[i] = float(x[i]); bf[i] = float(b[i]); xd[i] = split(x[i]); bd[i] = split(b[i]); }

    float *dxf, *dbf, *drf;
    dd *dxd, *dbd, *drd;
    CK(cudaMalloc(&dxf, n*sizeof(float))); CK(cudaMalloc(&dbf, n*sizeof(float))); CK(cudaMalloc(&drf, n*sizeof(float)));
    CK(cudaMalloc(&dxd, n*sizeof(dd))); CK(cudaMalloc(&dbd, n*sizeof(dd))); CK(cudaMalloc(&drd, n*sizeof(dd)));
    CK(cudaMemcpy(dxf, xf.data(), n*sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbf, bf.data(), n*sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxd, xd.data(), n*sizeof(dd), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbd, bd.data(), n*sizeof(dd), cudaMemcpyHostToDevice));
    CK(cudaMemset(drf, 0, n*sizeof(float))); CK(cudaMemset(drd, 0, n*sizeof(dd)));

    using clk = std::chrono::steady_clock;
    const int reps = 50, grid = (n + 255)/256;
    double tF = 0, tD = 0;
    float probe = 0;
    for (int pass = 0; pass < 2; pass++)        // the first pass warms up
    {
        auto t0 = clk::now();
        for (int k = 0; k < reps; k++) GS_LAUNCH(kResF, grid, 256, 0, n, dxf, dbf, drf);
        CK(cudaMemcpy(&probe, drf + n/2, sizeof(float), cudaMemcpyDeviceToHost));   // waits for the GPU
        auto t1 = clk::now();
        for (int k = 0; k < reps; k++) GS_LAUNCH(kResD, grid, 256, 0, n, dxd, dbd, drd);
        CK(cudaMemcpy(&probe, drd + n/2, sizeof(float), cudaMemcpyDeviceToHost));
        auto t2 = clk::now();
        tF = std::chrono::duration<double, std::milli>(t1 - t0).count()/reps;
        tD = std::chrono::duration<double, std::milli>(t2 - t1).count()/reps;
    }
    std::vector<float> rf(n);
    std::vector<dd> rd(n);
    CK(cudaMemcpy(rf.data(), drf, n*sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rd.data(), drd, n*sizeof(dd), cudaMemcpyDeviceToHost));
    double eF = 0, eD = 0, rMax = 0;
    for (int i = 1; i < n - 1; i++)
    {
        eF = std::max(eF, std::fabs(rf[i] - r[i]));
        eD = std::max(eD, std::fabs(double(rd[i].hi) + rd[i].lo - r[i]));
        rMax = std::max(rMax, std::fabs(r[i]));
    }
    std::printf("true residual / scale of the terms: %.1e\n", rMax/bMax);
    std::printf("float        : error / scale %.1e, %.3f ms per residual of %d rows\n", eF/bMax, tF, n);
    std::printf("double-float : error / scale %.1e, %.3f ms (%.1fx float)\n", eD/bMax, tD, tD/tF);
    const bool ok = eD/bMax < 1e-12 && eF/bMax > 1e-9;
    std::printf("%s  double-float resolves a residual that float cannot\n", ok ? "ok  " : "FAIL");
    return ok ? 0 : 1;
}
catch (const std::exception& e) { std::printf("FAIL  %s\n", e.what()); return 1; }
