// jstop: the device-side stopping test of the Jacobi solves (JStop, jStop,
// jacobiSolve) and its guards, on 1D three-point systems, in both of
// jacobiSolve's modes: the graph (CUDA 12.4 on) and the host-driven batches
// (GS_JACOBI_HOST=1, or a build with -DGS_NO_COND_GRAPH).
//
//   jstop          runs every case, prints one line each, exits 1 on a failure
//
// Cases
//   i    diagonally dominant: accepted; x and the sweep count equal between
//        the modes and the guards 0, 1, 2
//   ii   NaN in b: guards 1 and 2 stop at sweep 0 with x unchanged (bit for
//        bit); guard 0 accepts at maxSweep (#49's behaviour)
//   iii  the iterate overflows (|off| = 1e150 |diag|), so the residual first
//        stops being finite at sweep 3: guard 1 stops there, x unchanged
//   iv   not diagonally dominant, residual growing about 3x per sweep: guard 2
//        stops at the first sweep above 1e3 times sweep 0's; guard 1 runs to
//        maxSweep and accepts there
//   v    a residual that grows slowly (above sweep 0's at maxSweep, never
//        1e3 times it): guard 2 stops at maxSweep; guard 1 accepts there
// Every expected sweep is taken from a host replay of the same sweeps. The
// host side of each solve runs with the floating-point exceptions OpenFOAM
// traps (invalid, division by zero, overflow) enabled, as in the solvers.
//
// Build: nvcc -O3 -std=c++14 -arch=sm_89 -I../../src/gpuSimpleFoam \
//        -I$AMGX_DIR/include jstop.cu -o jstop
//        (add -DGS_NO_COND_GRAPH for the pre-12.4 code path)

#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fenv.h>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifdef _WIN32
// MSVC CRT: no setenv/unsetenv or feenableexcept/fedisableexcept
#include <float.h>
static int setenv(const char* name, const char* value, int)
{
    return _putenv_s(name, value);
}
static int unsetenv(const char* name)
{
    return _putenv_s(name, "");
}
static unsigned int fpMask(const int e)
{
    return (e & FE_INVALID ? _EM_INVALID : 0u)
         | (e & FE_DIVBYZERO ? _EM_ZERODIVIDE : 0u)
         | (e & FE_OVERFLOW ? _EM_OVERFLOW : 0u);
}
static int feenableexcept(const int e)
{
    unsigned int c;
    _controlfp_s(&c, 0, 0);
    return _controlfp_s(&c, c & ~fpMask(e), _MCW_EM);
}
static int fedisableexcept(const int e)
{
    unsigned int c;
    return _controlfp_s(&c, fpMask(e), fpMask(e));
}
#endif

#include "gpuSimple.h"
#include "gsCore.cuh"
#include "gsMesh.cuh"
#include "gsFlow.cuh"
#include "gsKEpsilon.cuh"
#include "gsKOmegaSST.cuh"

namespace
{

//- A 1D chain of n cells: off-diagonal a to each neighbour, diagonal d
struct Sys
{
    int n;
    double d, a;
    std::vector<double> b;
};

struct Dev
{
    DMesh m;
    double *offC, *diag, *rowSum, *b, *x, *acc;
    double* ring[3];
    std::vector<double> accHost;
};

Dev upload(const Sys& s, const int maxSweep)
{
    const int n = s.n;
    std::vector<int> start(n + 1, 0), nbr;
    std::vector<double> off, diag(n, s.d), rowSum(n);
    for (int c = 0; c < n; c++)
    {
        double sum = s.d;
        for (int q : {c - 1, c + 1})
        {
            if (q < 0 || q >= n) continue;
            nbr.push_back(q);
            off.push_back(s.a);
            sum += s.a;
        }
        start[c + 1] = int(nbr.size());
        rowSum[c] = sum;
    }
    Dev d;
    std::memset(&d.m, 0, sizeof(DMesh));
    d.m.nC = n;
    d.m.cfStart = dcopy(start.data(), start.size());
    d.m.cfNbr = dcopy(nbr.data(), nbr.size());
    d.offC = dcopy(off.data(), off.size());
    d.diag = dcopy(diag.data(), n);
    d.rowSum = dcopy(rowSum.data(), n);
    d.b = dcopy(s.b.data(), n);
    d.x = dalloc<double>(n);
    for (double*& r : d.ring) r = dalloc<double>(n);
    // the state slot, then 3 slots per sweep (as gsSolverImpl's accS)
    d.accHost.assign(1 + 3*size_t(maxSweep + 5), 0.0);
    d.acc = dalloc<double>(d.accHost.size());
    return d;
}

void release(Dev& d)
{
    cudaFree(d.m.cfStart);
    cudaFree(d.m.cfNbr);
    for (double* p : {d.offC, d.diag, d.rowSum, d.b, d.x, d.acc}) cudaFree(p);
    for (double* r : d.ring) cudaFree(r);
}

//- The host replay: the residual sums of sweeps 0 .. maxSweep from x = 0
//  (num, den), as kJacobiRes1 forms them
void replay
(
    const Sys& s, const int maxSweep, std::vector<double>& num, std::vector<double>& den
)
{
    const int n = s.n;
    std::vector<double> x(n, 0.0), xn(n);
    num.assign(maxSweep + 1, 0.0);
    den.assign(maxSweep + 1, 0.0);
    for (int j = 0; j <= maxSweep; j++)
    {
        double sx = 0;
        for (int c = 0; c < n; c++) sx += x[c];
        const double xRef = sx/n;
        for (int c = 0; c < n; c++)
        {
            double off = 0, rs = s.d;
            for (int q : {c - 1, c + 1})
            {
                if (q < 0 || q >= n) continue;
                off += s.a*x[q];
                rs += s.a;
            }
            const double Ax = s.d*x[c] + off, sA = rs*xRef;
            num[j] += std::fabs(s.b[c] - Ax);
            den[j] += std::fabs(Ax - sA) + std::fabs(s.b[c] - sA);
            xn[c] = (s.b[c] - off)/s.d;
        }
        x.swap(xn);
    }
}

//- What the guard should do on the replay: the accepted sweep (>= 0) or
//  -(1 + the stopping sweep)
int expected
(
    const std::vector<double>& num, const std::vector<double>& den,
    const double tol, const double relTol, const int maxSweep, const int guard
)
{
    const double r0 = num[0]/(den[0] + 1e-20);
    const double target = std::max(tol, relTol*r0);
    for (int j = 0; j <= maxSweep; j++)
    {
        const bool finite = std::isfinite(num[j]) && std::isfinite(den[j]);
        if (guard && !finite) return -(1 + j);
        const double rj = num[j]/(den[j] + 1e-20);
        if (guard < 2)
        {
            if (rj <= target || j == maxSweep) return j;
            continue;
        }
        if (rj <= target || (j == maxSweep && num[j] <= num[0])) return j;
        if (j == maxSweep || num[j] > 1e3*num[0]) return -(1 + j);
    }
    return -1000;
}

struct Result
{
    JOut out;
    std::vector<double> x;
};

//- One jacobiSolve of s from x0 (a fresh graph cache per call: the guard is
//  not in the cache key, a call site's guard is a constant)
Result solve
(
    Dev& d, const std::vector<double>& x0, const double tol, const double relTol,
    const int maxSweep, const int guard, const bool host
)
{
    if (host) setenv("GS_JACOBI_HOST", "1", 1);
    else unsetenv("GS_JACOBI_HOST");
    std::vector<JGraph> cache;
    cudaStream_t cs = nullptr;
    std::vector<double> jsum;
    Result res;
    GS_CUDA(cudaMemcpy(d.x, x0.data(), x0.size()*sizeof(double), cudaMemcpyHostToDevice));
    double* acc = d.acc + 1;
    const DMesh& m = d.m;
    const JStop js{tol, relTol, maxSweep, d.acc, guard};
    const JRing jr{{d.ring[0], d.ring[1], d.ring[2]}, nullptr};
    feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
    jacobiSolve
    (
        cache, cs, {d.acc, d.x, d.ring[0], d.ring[1], d.ring[2], d.offC, d.diag, d.rowSum, d.b},
        tol, relTol, maxSweep, 1, d.acc, d.accHost, 1, 3, jsum, res.out,
        [&](cudaStream_t s)
        {
            GS_CUDA(cudaMemsetAsync(d.acc, 0, d.accHost.size()*sizeof(double), s));
            kGatherS<<<blocks(m.nC), TPB, 0, s>>>(m.nC, d.x, d.ring[0], acc);
        },
        [&](cudaStream_t s, const int i, const double* ctl)
        {
            kJacobiRes1<<<blocks(m.nC), TPB, 0, s>>>
            (
                m, d.offC, d.diag, d.rowSum, d.ring[(i + 2) % 3], d.ring[i % 3],
                d.ring[(i + 1) % 3], d.b, acc, i, js, JRing{jr.r[0], jr.r[1], jr.r[2], ctl}
            );
        },
        [&](cudaStream_t s, const double* sum, const int last)
        {
            kJCopy<<<blocks(m.nC), TPB, 0, s>>>(m.nC, jr, 0, sum, last, d.x);
        }
    );
    fedisableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
    GS_CUDA(cudaDeviceSynchronize());
    res.x.resize(x0.size());
    GS_CUDA(cudaMemcpy(res.x.data(), d.x, x0.size()*sizeof(double), cudaMemcpyDeviceToHost));
    jacobiGraphsFree(cache, cs);
    return res;
}

int failures = 0;

void check(const bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "pass" : "FAIL", what.c_str());
    if (!ok) failures++;
}

//- The outcome as one number: the accepted sweep, or -(1 + the stopping sweep)
int outcome(const JOut& o)
{
    return o.bailed ? -(1 + o.stop[0]) : o.j[0];
}

bool sameBits(const std::vector<double>& a, const std::vector<double>& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(double)) == 0;
}

std::string tag(const char* c, const int guard, const bool host)
{
    return std::string(c) + " guard " + std::to_string(guard) + (host ? " host" : " graph");
}

//- A case: every guard in both modes against the replay; x is unchanged
//  where the solve stops, the replay's sweep count elsewhere
void runCase
(
    const char* name, const Sys& s, const double tol, const double relTol,
    const int maxSweep, const std::vector<int>& guards, std::vector<Result>* keep = nullptr
)
{
    Dev d = upload(s, maxSweep);
    std::vector<double> num, den;
    replay(s, maxSweep, num, den);
    const std::vector<double> x0(s.n, 0.0);
    for (const int guard : guards)
    {
        const int want = expected(num, den, tol, relTol, maxSweep, guard);
        for (const bool host : {false, true})
        {
            Result r = solve(d, x0, tol, relTol, maxSweep, guard, host);
            const int got = outcome(r.out);
            check
            (
                got == want,
                tag(name, guard, host) + ": " + std::to_string(got) + " (replay "
              + std::to_string(want) + ")"
            );
            if (r.out.bailed)
            {
                check(sameBits(r.x, x0), tag(name, guard, host) + ": x unchanged");
                check
                (
                    r.out.n0[0] == num[0] || std::isnan(num[0]),
                    tag(name, guard, host) + ": sweep 0's |b - Ax| reported"
                );
            }
            if (keep) keep->push_back(r);
        }
    }
    release(d);
}

} // anonymous namespace

int main()
{
    try
    {
        const int n = 1000;
        // i: diagonally dominant
        {
            Sys s{n, 4.0, -1.0, std::vector<double>(n, 1.0)};
            std::vector<Result> rs;
            runCase("i", s, 1e-10, 0, 200, {0, 1, 2}, &rs);
            bool same = true;
            for (const Result& r : rs)
            {
                same = same && sameBits(r.x, rs[0].x) && r.out.j[0] == rs[0].out.j[0];
            }
            check(same, "i: x and sweep count equal in both modes and every guard");
            check(rs[0].out.j[0] > 3 && rs[0].out.j[0] < 200, "i: converges before maxSweep");
        }
        // ii: NaN in b
        {
            Sys s{n, 4.0, -1.0, std::vector<double>(n, 1.0)};
            s.b[n/2] = std::nan("");
            runCase("ii", s, 1e-10, 0, 50, {0, 1, 2});
        }
        // iii: overflow, non-finite from sweep 3
        {
            Sys s{n, 1.0, -1e150, std::vector<double>(n, 1.0)};
            std::vector<double> num, den;
            replay(s, 10, num, den);
            int first = -1;
            for (int j = 0; j <= 10 && first < 0; j++)
            {
                if (!(std::isfinite(num[j]) && std::isfinite(den[j]))) first = j;
            }
            check(first == 3, "iii: the replay's first non-finite sweep is 3 (" + std::to_string(first) + ")");
            runCase("iii", s, 1e-10, 0, 10, {1});
        }
        // iv: growing about 3x per sweep
        {
            Sys s{n, 1.0, -1.5, std::vector<double>(n, 1.0)};
            runCase("iv", s, 1e-10, 0, 20, {1, 2});
        }
        // v: slowly growing
        {
            Sys s{n, 1.0, -0.51, std::vector<double>(n, 1.0)};
            std::vector<double> num, den;
            replay(s, 30, num, den);
            double mx = 0;
            for (double v : num) mx = std::max(mx, v/num[0]);
            check
            (
                num[30] > num[0] && mx < 1e3,
                "v: the replay ends above sweep 0's residual, below 1e3 times it"
            );
            runCase("v", s, 1e-14, 0, 30, {1, 2});
        }
    }
    catch (const std::string& e)
    {
        std::printf("FAIL exception: %s\n", e.c_str());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "all passed", failures);
    return failures ? 1 : 0;
}
