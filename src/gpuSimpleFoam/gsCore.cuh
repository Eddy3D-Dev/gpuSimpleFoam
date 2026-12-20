/*---------------------------------------------------------------------------*\
  gsCore.cuh - part of gpuSimple.cu, included once by it (one translation unit).
  The error check, device allocation and upload helpers, and the warp and
  block reductions every kernel uses.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#ifndef GS_GSCORE_CUH
#define GS_GSCORE_CUH

namespace
{


std::string lastError_;

#define GS_CUDA(call)                                                        \
    do {                                                                     \
        cudaError_t e_ = (call);                                             \
        if (e_ != cudaSuccess)                                               \
        {                                                                    \
            throw std::string(#call) + ": " + cudaGetErrorString(e_);        \
        }                                                                    \
    } while (0)

#define GS_AMGX(call)                                                        \
    do {                                                                     \
        AMGX_RC rc_ = (call);                                                \
        if (rc_ != AMGX_RC_OK)                                               \
        {                                                                    \
            char buf_[512];                                                  \
            AMGX_get_error_string(rc_, buf_, sizeof(buf_));                  \
            throw std::string("AmgX ") + #call + ": " + buf_;                \
        }                                                                    \
    } while (0)

// The pressure matrix is symmetric (a Laplacian; the reference cell only
// changes its diagonal), so CG preconditioned by classical AMG (PMIS, D2
// interpolation, one L1-Jacobi sweep each way).  On the 2.1M-cell duct this
// takes 7-9 iterations at ~10 ms each; aggregation (SIZE_2/4/8) with
// BiCGStab or CG needs 20-80 iterations and multicolour Gauss-Seidel costs
// more per iteration (README.md).
const char* const defaultPConfig =
    "config_version=2, exception_handling=1, "
    "solver(main)=PCG, "
    "main:convergence=RELATIVE_INI_CORE, main:norm=L2, "
    "main:monitor_residual=1, main:print_solve_stats=0, "
    "main:preconditioner(amg)=AMG, "
    "amg:algorithm=CLASSICAL, amg:selector=PMIS, amg:interpolator=D2, "
    "amg:smoother(sm)=JACOBI_L1, "
    "amg:presweeps=1, amg:postsweeps=1, amg:max_iters=1, "
    "amg:cycle=V, amg:max_levels=50, "
    "amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, "
    "amg:min_coarse_rows=32";

const int TPB = 256;

inline int blocks(const int n)
{
    return (n + TPB - 1)/TPB;
}

template<class T>
T* dalloc(const size_t n)
{
    T* p = nullptr;
    GS_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1)*sizeof(T)));
    GS_CUDA(cudaMemset(p, 0, std::max<size_t>(n, 1)*sizeof(T)));
    return p;
}

template<class T>
T* dcopy(const T* h, const size_t n)
{
    T* p = dalloc<T>(n);
    if (n)
    {
        GS_CUDA(cudaMemcpy(p, h, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    return p;
}


// ---------------------------------------------------------------- reductions

__device__ inline double warpSum(double v)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        v += __shfl_down_sync(0xffffffff, v, o);
    }
    return v;
}

//- Block-reduce up to 2 values and atomically add them to acc[0..1]
__device__ inline void blockAdd2(double a, double b, double* acc)
{
    __shared__ double sa[TPB/32];
    __shared__ double sb[TPB/32];
    a = warpSum(a);
    b = warpSum(b);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0)
    {
        sa[wid] = a;
        sb[wid] = b;
    }
    __syncthreads();
    if (wid == 0)
    {
        a = (lane < TPB/32) ? sa[lane] : 0.0;
        b = (lane < TPB/32) ? sb[lane] : 0.0;
        a = warpSum(a);
        b = warpSum(b);
        if (lane == 0)
        {
            atomicAdd(acc, a);
            atomicAdd(acc + 1, b);
        }
    }
}

// ------------------------------------------------- Jacobi solves that stop on
//                                                   the device

//- The stopping test of a Jacobi solve, made by the sweeps themselves.
//  Sweep i writes the residual of its input into its slots (w per sweep,
//  component k's at 3k: |b - Ax|, the normalisation and sum(x)); sweep i + 1
//  reads sweep i's and applies OpenFOAM's criterion, rj <= max(tol,
//  relTol*r0) or j == maxSweep, in the host's arithmetic. A component that
//  meets it is accepted at sweep i: sweep i + 1 copies that iterate forward
//  instead of sweeping it, records 1 + i in state[k] and every later sweep
//  leaves it alone, so sweeps past the stopping one change nothing and the
//  host can launch more than it needs without looking at the residuals.
struct JStop
{
    double tol, relTol;
    int maxSweep;
    double* state;   //!< per component: 0 while it sweeps, then 1 + its accepted sweep
};

//- What sweep i does with component k: 0 sweep it, 1 it was accepted at
//  sweep i - 1 (copy that iterate, xPrev), 2 it was accepted before (copy x;
//  or nothing, when every component is)
__device__ inline int jStop
(
    const JStop& js, const double* acc, const int w, const int k, const int i
)
{
    if (i == 0) return 0;
    const double st = js.state[k];
    if (st > 0 && st < i) return 2;
    const int j = i - 1;
    const double r0 = acc[3*k]/(acc[3*k + 1] + 1e-20);
    const double rj = acc[w*j + 3*k]/(acc[w*j + 3*k + 1] + 1e-20);
    const double target = js.tol < js.relTol*r0 ? js.relTol*r0 : js.tol;
    return (rj <= target || j == js.maxSweep) ? 1 : 0;
}

//- The host's side of a JStop solve. dBase holds P state slots (one per
//  component) and then the residual slots, w per sweep; host is its copy.
//  launch(i) launches sweep i (input ring[i], output ring[i + 1], xPrev
//  ring[i - 1]). The first batch is the last solve's sweeps and a few more;
//  the slots come back in one copy, and only if not every component was
//  accepted is a second (larger) batch launched. Returns the last sweep
//  that did any work: every component's accepted iterate is in its output.
template<class Launch>
int jacobiStopSweeps
(
    const double* dBase, std::vector<double>& host, const int P, const int w,
    const int maxSweep, const int prev, Launch launch
)
{
    int launched = 0;
    int nb = std::max(prev, 0) + 3;
    for (;;)
    {
        nb = std::min(nb, maxSweep + 2 - launched);
        if (nb <= 0)
        {
            throw std::string("Jacobi sweeps: no component was accepted at the last sweep");
        }
        for (int i = launched; i < launched + nb; i++) launch(i);
        launched += nb;
        const size_t n =
            std::min(host.size(), size_t(P) + size_t(w)*size_t(launched + 1));
        GS_CUDA(cudaMemcpy(host.data(), dBase, n*sizeof(double), cudaMemcpyDeviceToHost));
        int last = -1;
        bool all = true;
        for (int k = 0; k < P; k++)
        {
            if (host[k] > 0) last = std::max(last, int(host[k]) - 1);
            else all = false;
        }
        if (all) return last + 1;
        nb = std::max(2, launched);
    }
}

} // anonymous namespace

#endif
