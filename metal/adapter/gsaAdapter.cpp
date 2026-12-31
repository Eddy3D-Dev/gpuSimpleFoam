// gsaAdapter.cpp: the gsa* part of upstream's gpuSimple.h (libgpuAMGSolvers)
// on the single-precision Metal solver.
//
// Every solve is in correction form: r = b - A x in double on the CPU, then
// A d = r in float on the GPU from d = 0, then x += d in double. Float
// precision so limits how far one call reduces the residual (relFloor), not
// the residual that repeated calls reach; gpuAMGSolver.C repeats the call
// until OpenFOAM's own criterion holds.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#include "gpuSimple.h"

#include <dispatch/dispatch.h>

#include "gsAmg.cuh"        // generated
#include "gpuSimple.cu"     // generated with --only: argument structs

#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#define GSA_CK(call) GSAMG_CUDA(call)

namespace
{

//- One float solve is not asked for more than this reduction
const double relFloor = 1e-5;

std::string adapterError_;

template<class T> void release(T*& p)
{
    cudaFree(p);
    p = nullptr;
}

template<class T> T* deviceCopy(const T* h, const size_t n)
{
    T* d;
    GSA_CK(cudaMalloc(&d, n*sizeof(T)));
    GSA_CK(cudaMemcpy(d, h, n*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template<class T> T* deviceAlloc(const size_t n)
{
    T* d;
    GSA_CK(cudaMalloc(&d, n*sizeof(T)));
    return d;
}

} // namespace


struct gsaMatrixImpl
{
    int n = 0, nnz = 0, nF = 0, nE = 0;
    std::vector<int> hRowPtr, hCol;
    //- row i's off-diagonal coefficients: rowStart[i] on, each its index in
    //  (upper, extra) and its column
    struct Entry { int coef, col; };
    std::vector<int> rowStart;
    std::vector<Entry> entries;
    std::vector<double> r, packed;
    static const int chunks = 64;
    double chunkSum[chunks], chunkMax[chunks];

    // on the device
    int *rowPtr = nullptr, *col = nullptr;
    int *diagPos = nullptr, *upperPos = nullptr, *lowerPos = nullptr, *extraPos = nullptr;
    gsReal *val = nullptr, *ldu = nullptr, *b = nullptr, *x = nullptr;
    gsamg::Solver* amg = nullptr;

    // GS_DEBUG=1: milliseconds per phase, all solves
    double tResidual = 0, tUpload = 0, tRefresh = 0, tSolve = 0, tUpdate = 0;
    long solves = 0, iterations = 0;

    ~gsaMatrixImpl()
    {
        delete amg;
        release(rowPtr); release(col);
        release(diagPos); release(upperPos); release(lowerPos); release(extraPos);
        release(val); release(ldu); release(b); release(x);
    }

    int solve
    (
        const double* diag, const double* upper, const double* extra,
        const double* bH, double* xH, const double tolL1, const int maxIter,
        int* iters, double* rL1
    )
    {
        typedef std::chrono::steady_clock clock;
        auto tick = clock::now();
        auto lap = [&](double& acc)
        {
            const auto now = clock::now();
            acc += std::chrono::duration<double, std::milli>(now - tick).count();
            tick = now;
        };
        if (!ldu) throw std::string("gsaSolveLdu before gsaSetLduMaps");

        // r = b - A x (an interface coefficient enters A with a minus sign),
        // by rows, so that chunks of rows can run in parallel
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c)
        {
            double s = 0, m = 0;
            const int end = int(long(n)*(c + 1)/chunks);
            for (int i = int(long(n)*c/chunks); i < end; i++)
            {
                double v = bH[i] - diag[i]*xH[i];
                for (int k = rowStart[i]; k < rowStart[i+1]; k++)
                {
                    const Entry e = entries[k];
                    v -= (e.coef < nF ? upper[e.coef] : -extra[e.coef - nF])*xH[e.col];
                }
                r[i] = v;
                const double a = std::fabs(v);
                s += a;
                m = std::max(m, a);
            }
            chunkSum[c] = s;
            chunkMax[c] = m;
        });
        double r1 = 0, rMax = 0;
        for (int c = 0; c < chunks; c++)
        {
            r1 += chunkSum[c];
            rMax = std::max(rMax, chunkMax[c]);
        }
        if (iters) *iters = 0;
        if (rL1) *rL1 = r1;
        if (!std::isfinite(r1)) return 2;
        if (r1 <= tolL1 || rMax == 0) return 0;
        lap(tResidual);

        // The GPU is idle here (every solve ends with a wait), so its shared
        // memory can be written in place. r is scaled to at most 1, so its
        // squares stay far from the float underflow.
        GSA_CK(cudaDeviceSynchronize());
        gsReal* hl = gsmHostPtr(ldu);
        for (int i = 0; i < n; i++) hl[i] = gsReal(diag[i]);
        for (int f = 0; f < nF; f++) hl[n + f] = gsReal(upper[f]);
        for (int e = 0; e < nE; e++) hl[n + nF + e] = gsReal(extra[e]);
        gsReal* hb = gsmHostPtr(b);
        const double scale = 1/rMax;
        for (int i = 0; i < n; i++) hb[i] = gsReal(r[i]*scale);
        lap(tUpload);

        GSA_CK(cudaMemset(val, 0, size_t(nnz)*sizeof(gsReal)));
        GSA_CK(cudaMemset(x, 0, size_t(n)*sizeof(gsReal)));
        GS_LAUNCH
        (
            kLduToCsr, gsamg::nb(std::max(n, std::max(nF, nE))), gsamg::TPB, 0,
            n, diagPos, ldu, nF, upperPos, lowerPos, ldu + n,
            nE, extraPos, ldu + n + nF, val
        );
        if (!amg)
        {
            amg = new gsamg::Solver();
            amg->setup(n, nnz, rowPtr, col, val);
        }
        else
        {
            amg->refresh();
        }
        lap(tRefresh);

        const double target = std::max(tolL1, relFloor*r1)*scale;
        const gsamg::Result res = amg->solve(b, x, gsReal(target), maxIter);
        GSA_CK(cudaDeviceSynchronize());
        lap(tSolve);
        if (iters) *iters = res.iters;
        if (rL1) *rL1 = double(res.r)/scale;
        if (!res.finite) return 2;
        const gsReal* hx = gsmHostPtr(x);
        for (int i = 0; i < n; i++) xH[i] += double(hx[i])*rMax;
        lap(tUpdate);

        solves++;
        iterations += res.iters;
        if (std::getenv("GS_DEBUG") && solves % 20 == 0)
        {
            const double k = 1.0/solves;
            const gsmCounters c = gsmStats();
            std::printf
            (
                "gsa timing, ms per solve over %ld: residual %.2f, upload %.2f, refresh %.2f, "
                "solve %.2f (%.1f its), update %.2f; %.1f waits, %.0f launches\n",
                solves, k*tResidual, k*tUpload, k*tRefresh, k*tSolve, k*iterations, k*tUpdate,
                k*c.waits, k*c.launches
            );
        }
        return 0;
    }
};


namespace
{
    //- OpenFOAM traps floating-point exceptions, and Apple's GPU driver raises
    //  some (a division in MTLCreateSystemDefaultDevice): no traps in here
    struct NoFpTraps
    {
        fenv_t saved;
        NoFpTraps() { fegetenv(&saved); fesetenv(FE_DFL_ENV); }
        ~NoFpTraps() { fesetenv(&saved); }
    };

    //- Run f, turning an exception into an error result
    template<class R, class F> R guarded(const R failure, F f)
    {
        const NoFpTraps noTraps;
        try
        {
            return f();
        }
        catch (const std::string& e) { adapterError_ = e; }
        catch (const std::exception& e) { adapterError_ = e.what(); }
        return failure;
    }
}


const char* gsaLastError(void)
{
    return adapterError_.c_str();
}


gsaMatrix gsaCreate(int n, int nnz, const int* rowPtr, const int* col)
{
    return guarded<gsaMatrix>(nullptr, [&]() -> gsaMatrix
    {
        static bool told = false;
        if (!told)
        {
            told = true;
            std::printf
            (
                "gpuAMG [approximated]: Metal has no double precision; the GPU solves for the "
                "correction in single precision, at most %g per pass, on a residual in double\n",
                relFloor
            );
        }
        std::unique_ptr<gsaMatrixImpl> a(new gsaMatrixImpl());
        a->n = n;
        a->nnz = nnz;
        a->hRowPtr.assign(rowPtr, rowPtr + n + 1);
        a->hCol.assign(col, col + nnz);
        a->r.resize(n);
        a->rowPtr = deviceCopy(rowPtr, size_t(n) + 1);
        a->col = deviceCopy(col, nnz);
        a->val = deviceAlloc<gsReal>(nnz);
        a->b = deviceAlloc<gsReal>(n);
        a->x = deviceAlloc<gsReal>(n);
        return a.release();
    });
}


int gsaSetLduMaps
(
    gsaMatrix a, int nCells, const int* diagPos,
    int nFaces, const int* upperPos, const int* lowerPos,
    int nExtra, const int* extraPos
)
{
    return guarded<int>(1, [&]() -> int
    {
        if (nCells != a->n) throw std::string("gsaSetLduMaps: the maps must cover the whole matrix");
        a->nF = nFaces;
        a->nE = nExtra;
        // the row of each off-diagonal coefficient, from its CSR position
        auto rowOf = [&](const int pos)
        {
            return int(std::upper_bound(a->hRowPtr.begin(), a->hRowPtr.end(), pos)
                - a->hRowPtr.begin()) - 1;
        };
        std::vector<int> row;
        std::vector<gsaMatrixImpl::Entry> all;
        for (int f = 0; f < nFaces; f++)
        {
            const int u = a->hCol[upperPos[f]], l = a->hCol[lowerPos[f]];
            row.push_back(l); all.push_back({f, u});
            row.push_back(u); all.push_back({f, l});
        }
        for (int e = 0; e < nExtra; e++)
        {
            row.push_back(rowOf(extraPos[e]));
            all.push_back({nFaces + e, a->hCol[extraPos[e]]});
        }
        a->rowStart.assign(nCells + 1, 0);
        for (const int i : row) a->rowStart[i + 1]++;
        for (int i = 0; i < nCells; i++) a->rowStart[i + 1] += a->rowStart[i];
        std::vector<int> fill(a->rowStart.begin(), a->rowStart.end() - 1);
        a->entries.resize(all.size());
        for (size_t k = 0; k < all.size(); k++) a->entries[fill[row[k]]++] = all[k];
        a->diagPos = deviceCopy(diagPos, nCells);
        a->upperPos = deviceCopy(upperPos, nFaces);
        a->lowerPos = deviceCopy(lowerPos, nFaces);
        a->extraPos = deviceCopy(extraPos, nExtra);
        a->ldu = deviceAlloc<gsReal>(size_t(nCells) + nFaces + nExtra);
        return 0;
    });
}


// keepWarmSeconds is ignored: it works around the clock ramp of NVIDIA cards
int gsaSolveLdu
(
    gsaMatrix a, const double* diag, const double* upper, const double* extra,
    const double* b, double* x,
    double tolL1, int maxIter, int* iters, double* rL1, double
)
{
    return guarded<int>(1, [&] { return a->solve(diag, upper, extra, b, x, tolL1, maxIter, iters, rL1); });
}


double* gsaPackedBuffer(gsaMatrix a)
{
    return guarded<double*>(nullptr, [&]
    {
        if (!a->ldu) throw std::string("gsaPackedBuffer: call gsaSetLduMaps first");
        a->packed.resize(3*size_t(a->n) + a->nF + a->nE);
        return a->packed.data();
    });
}


int gsaSolvePacked
(
    gsaMatrix a, double tolL1, int maxIter, int* iters, double* rL1, double
)
{
    return guarded<int>(1, [&]
    {
        if (a->packed.empty()) throw std::string("gsaSolvePacked before gsaPackedBuffer");
        double* d = a->packed.data();
        double* b = d + a->n + a->nF + a->nE;
        return a->solve(d, d + a->n, d + a->n + a->nF, b, b + a->n, tolL1, maxIter, iters, rL1);
    });
}


int gsaSolve
(
    gsaMatrix, const double*, const double*, double*, double, int, int*, double*, double
)
{
    adapterError_ = "gsaSolve (CSR values) is not available in the Metal build yet; use gsaSolveLdu";
    return 1;
}


void gsaDestroy(gsaMatrix a)
{
    const NoFpTraps noTraps;
    delete a;
}
