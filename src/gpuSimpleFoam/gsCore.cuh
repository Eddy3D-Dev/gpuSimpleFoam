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
    "config_version=2, exception_handling=1, determinism_flag=1, "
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
//  guard (0 by default) makes the test also stop a solve without accepting
//  it: 1 where sweep j's residual is not finite; 2 also where the sweeps
//  diverge (above 1e3 times sweep 0's residual, or at maxSweep above it),
//  as gsSolverImpl::sweepS hands such a solve to BiCGStab. A stopped
//  component records -(1 + j) and the solve ends there with x untouched.
struct JStop
{
    double tol, relTol;
    int maxSweep;
    double* state;   //!< per component: 0 while it sweeps, then 1 + its accepted sweep (-(1 + j): stopped at j)
    int guard;       //!< 0 none; 1 a non-finite residual stops; 2 also divergence
};

//- A Jacobi solve's three iterates. In a solve's graph (jacobiGraph) ctl
//  is set: the sweep reads its index from ctl[0] and takes its input r[i],
//  output r[i + 1] and the input's predecessor r[i - 1] (mod 3) from r;
//  otherwise the launch's own arguments are used
struct JRing
{
    double* r[3];
    const double* ctl;
};

//- What sweep i does with component k: 0 sweep it, 1 it was accepted at
//  sweep i - 1 (copy that iterate, xPrev), 2 it was accepted or stopped
//  before (copy x; or nothing, when every component is), 3 the guard stops
//  it at sweep i - 1 (record that, leave its iterates alone)
__device__ inline int jStop
(
    const JStop& js, const double* acc, const int w, const int k, const int i
)
{
    if (i == 0) return 0;
    const double st = js.state[k];
    if ((st > 0 && st < i) || (st < 0 && -st < i)) return 2;
    const int j = i - 1;
    const double num0 = acc[3*k], num = acc[w*j + 3*k], den = acc[w*j + 3*k + 1];
    if (js.guard && !(isfinite(num) && isfinite(den))) return 3;
    const double r0 = num0/(acc[3*k + 1] + 1e-20);
    const double rj = num/(den + 1e-20);
    const double target = js.tol < js.relTol*r0 ? js.relTol*r0 : js.tol;
    if (js.guard < 2) return (rj <= target || j == js.maxSweep) ? 1 : 0;
    if (rj <= target || (j == js.maxSweep && num <= num0)) return 1;
    return (j == js.maxSweep || num > 1e3*num0) ? 3 : 0;
}

//- jStop of components k0 .. k0 + nk - 1 (nk <= P), and the mean of each
//  one's input (sum(x)/nC, 0 where it is not swept), for every thread of a
//  block: one thread works them out and shares them. They are the same for
//  every cell, and their FP64 divisions, made per cell, cost as much as the
//  sweep itself on cards with reduced double rate.
template<int P>
__device__ inline void jStopBlock
(
    const JStop& js, const double* acc, const int w, const int k0, const int nk,
    const int i, const int nC, int* mode, double* mean
)
{
    __shared__ int sMode[P];
    __shared__ double sMean[P];
    if (threadIdx.x == 0)
    {
        for (int k = 0; k < nk; k++)
        {
            sMode[k] = jStop(js, acc, w, k0 + k, i);
            sMean[k] = sMode[k] == 0 ? acc[w*i + 3*(k0 + k) + 2]/nC : 0.0;
        }
    }
    __syncthreads();
    for (int k = 0; k < nk; k++)
    {
        mode[k] = sMode[k];
        mean[k] = sMean[k];
    }
}

//- The host's side of a JStop solve. dBase holds P state slots (one per
//  component) and then the residual slots, w per sweep; host is its copy.
//  launch(i) launches sweep i (input ring[i], output ring[i + 1], xPrev
//  ring[i - 1]). The first batch is the last solve's sweeps and a few more;
//  the slots come back in one copy, and only if not every component was
//  accepted is a second (larger) batch launched. Returns the last sweep
//  that did any work: every component's accepted iterate is in its output.
//  bail: a component was stopped unaccepted (JStop guard); the solve ends.
template<class Launch>
int jacobiStopSweeps
(
    const double* dBase, std::vector<double>& host, const int P, const int w,
    const int maxSweep, const int prev, bool& bail, Launch launch
)
{
    bail = false;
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
            else if (host[k] < 0) bail = true;
            else all = false;
        }
        if (all || bail) return last + 1;
        nb = std::max(2, launched);
    }
}

// The whole solve as one graph (CUDA 12.4 on: conditional nodes): the
// set-up, then a WHILE node around one sweep and kJNext, which stops when
// every component has been accepted, then the copy-out; one launch and one
// copy back per solve, built once per call site.
#if CUDART_VERSION >= 12040 && !defined(GS_NO_COND_GRAPH)
#define GS_JACOBI_GRAPH 1

//- A solve's control and summary, 2 + 5P doubles: 0 the sweep, 1 the last
//  sweep that did work, then each component's state, then per component
//  the residual sums of sweep 0 and of its accepted sweep (4)
__global__ void kJStart(double* sum)
{
    sum[0] = 0;
    sum[1] = 0;
}

//- After sweep i = sum[0]: go on unless every component has been accepted
//  or one was stopped unaccepted (JStop guard); then write the summary
//  (sum[1] -1 for a stopped solve: kJCopy leaves x alone)
__global__ void kJNext
(
    const double* state, const int P, const double* acc, const int w,
    const int maxSweep, double* sum, cudaGraphConditionalHandle h
)
{
    const int i = int(sum[0]);
    bool all = true, bail = false;
    for (int k = 0; k < P; k++)
    {
        all = all && state[k] != 0;
        bail = bail || state[k] < 0;
    }
    const bool go = !all && !bail && i + 1 <= maxSweep + 1;
    sum[0] = i + 1;
    if (!go)
    {
        int last = -1;
        for (int k = 0; k < P; k++)
        {
            const int j = int(fabs(state[k])) - 1;
            if (state[k] > 0) last = j > last ? j : last;
            sum[2 + k] = state[k];
            double* s = sum + 2 + P + 4*k;
            s[0] = acc[3*k];
            s[1] = acc[3*k + 1];
            s[2] = j >= 0 ? acc[w*j + 3*k] : 0.0;
            s[3] = j >= 0 ? acc[w*j + 3*k + 1] : 0.0;
        }
        sum[1] = bail ? -1 : last + 1;
    }
    cudaGraphSetConditional(h, go ? 1u : 0u);
}

#endif

//- x = the accepted iterates: the output of the last sweep that did work,
//  r[last + 1] (mod 3), from offset off; last from sum[1] if sum is given
//  (negative: the solve was stopped unaccepted, x stays the start value)
__global__ void kJCopy
(
    const int n, const JRing jr, const size_t off, const double* sum, const int last,
    double* x
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int l = sum ? int(sum[1]) : last;
    if (l < 0) return;
    x[i] = jr.r[(l + 1) % 3][off + i];
}

//- A Jacobi call site's graph: its key (the buffers it was captured with)
//  and controls, the executable and its summary (device, 2 + 5P)
struct JGraph
{
    std::vector<const void*> key;
    double tol, relTol;
    int maxSweep;
    cudaGraphExec_t g;
    double* sum;
};

#ifdef GS_JACOBI_GRAPH
//- One Jacobi solve as a graph, built on first use and cached: pre(cs) (the
//  slots zeroed, the first iterate gathered), then WHILE { body(cs, sum)
//  (one sweep, its index from sum[0]); kJNext }, then tail(cs, sum) (the
//  copy-out). Launched on the legacy stream; the summary comes back into
//  host (2 + 5P). state, acc, w: the solve's JStop slots.
template<class Pre, class Body, class Tail>
void jacobiGraph
(
    std::vector<JGraph>& cache, cudaStream_t& cs, const std::vector<const void*>& key,
    const double tol, const double relTol, const int maxSweep,
    const double* state, const int P, const double* acc, const int w,
    std::vector<double>& host, Pre pre, Body body, Tail tail
)
{
    JGraph* jg = nullptr;
    for (JGraph& c : cache)
    {
        if (c.key == key && c.tol == tol && c.relTol == relTol && c.maxSweep == maxSweep)
        {
            jg = &c;
            break;
        }
    }
    if (!jg)
    {
        JGraph n{key, tol, relTol, maxSweep, nullptr, dalloc<double>(2 + 5*size_t(P))};
        if (!cs) GS_CUDA(cudaStreamCreate(&cs));
        const cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
        cudaGraph_t g;
        GS_CUDA(cudaGraphCreate(&g, 0));
        cudaGraphConditionalHandle h;
        GS_CUDA(cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault));
        GS_CUDA(cudaStreamBeginCaptureToGraph(cs, g, nullptr, nullptr, 0, mode));
        pre(cs);
        kJStart<<<1, 1, 0, cs>>>(n.sum);
        cudaStreamCaptureStatus st;
        cudaGraph_t cg = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t nDeps = 0;
        GS_CUDA(cudaStreamGetCaptureInfo(cs, &st, nullptr, &cg, &deps, &nDeps));
        cudaGraphNodeParams p = {};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = cudaGraphCondTypeWhile;
        p.conditional.size = 1;
        cudaGraphNode_t node;
        GS_CUDA(cudaGraphAddNode(&node, cg, deps, nDeps, &p));
        GS_CUDA(cudaStreamUpdateCaptureDependencies(cs, &node, 1, cudaStreamSetCaptureDependencies));
        cudaGraph_t bodyG = p.conditional.phGraph_out[0];
        tail(cs, static_cast<const double*>(n.sum));
        GS_CUDA(cudaStreamEndCapture(cs, &g));
        GS_CUDA(cudaStreamBeginCaptureToGraph(cs, bodyG, nullptr, nullptr, 0, mode));
        body(cs, static_cast<const double*>(n.sum));
        kJNext<<<1, 1, 0, cs>>>(state, P, acc, w, maxSweep, n.sum, h);
        GS_CUDA(cudaStreamEndCapture(cs, &bodyG));
        GS_CUDA(cudaGraphInstantiate(&n.g, g, 0));
        GS_CUDA(cudaGraphDestroy(g));
        cache.push_back(n);
        jg = &cache.back();
    }
    GS_CUDA(cudaGraphLaunch(jg->g, 0));
    host.resize(2 + 5*size_t(P));
    GS_CUDA(cudaMemcpy(host.data(), jg->sum, host.size()*sizeof(double), cudaMemcpyDeviceToHost));
    bool bail = false;
    for (int k = 0; k < P; k++) bail = bail || host[2 + k] < 0;
    for (int k = 0; k < P && !bail; k++)
    {
        if (host[2 + k] == 0)
        {
            throw std::string("Jacobi sweeps: no component was accepted at the last sweep");
        }
    }
}
#endif

//- A Jacobi solve's outcome per component: the accepted sweep and the
//  initial and final normalised residuals; bailed: a component was stopped
//  unaccepted (JStop guard), at sweep stop[k] (-1: not stopped), x is the
//  start value; n0, d0: sweep 0's |b - Ax| and normalisation
struct JOut
{
    int last = 0;
    bool bailed = false;
    std::vector<int> j, stop;
    std::vector<double> r0, rF, n0, d0;
};

//- One Jacobi solve that stops on the device (JStop or the like), whatever
//  the toolkit: as one graph (jacobiGraph) or, before CUDA 12.4, in batches
//  (jacobiStopSweeps). base: P state slots then the residual slots (w per
//  sweep, component k's at 3k), host its host copy; pre(cs) zeroes base and
//  gathers the first iterate; body(cs, i, ctl) launches sweep i (or, with
//  ctl, the graph's sweep); tail(cs, sum, last) copies the accepted
//  iterates out (the output of sweep last; in the graph sum[1]).
//- The normalised residual num/(den + 1e-20); in a stopped solve (JStop
//  guard) 0 where num or den is not finite: the host must not divide those
//  (inf/inf raises the floating-point exception OpenFOAM traps), and the
//  caller throws or restarts from n0, d0 there
inline double jRatio(const double num, const double den, const bool bailed)
{
    return !bailed || (std::isfinite(num) && std::isfinite(den)) ? num/(den + 1e-20) : 0.0;
}

template<class Pre, class Body, class Tail>
void jacobiSolve
(
    std::vector<JGraph>& cache, cudaStream_t& cs, const std::vector<const void*>& key,
    const double tol, const double relTol, const int maxSweep, const int prev,
    double* base, std::vector<double>& host, const int P, const int w,
    std::vector<double>& jsum, JOut& out, Pre pre, Body body, Tail tail
)
{
    out.j.assign(P, 0);
    out.stop.assign(P, -1);
    out.r0.assign(P, 0.0);
    out.rF.assign(P, 0.0);
    out.n0.assign(P, 0.0);
    out.d0.assign(P, 0.0);
    out.bailed = false;
#ifdef GS_JACOBI_GRAPH
    if (!std::getenv("GS_JACOBI_HOST"))
    {
        jacobiGraph
        (
            cache, cs, key, tol, relTol, maxSweep, base, P, base + P, w, jsum, pre,
            [&](cudaStream_t s, const double* sum) { body(s, 0, sum); },
            [&](cudaStream_t s, const double* sum) { tail(s, sum, 0); }
        );
        out.last = int(jsum[1]);
        for (int k = 0; k < P; k++) out.bailed = out.bailed || jsum[2 + k] < 0;
        for (int k = 0; k < P; k++)
        {
            const double* a = jsum.data() + 2 + P + 4*k;
            const double st = jsum[2 + k];
            out.j[k] = st > 0 ? int(st) - 1 : -1;
            if (st < 0) out.stop[k] = int(-st) - 1;
            out.r0[k] = jRatio(a[0], a[1], out.bailed);
            out.rF[k] = jRatio(a[2], a[3], out.bailed);
            out.n0[k] = a[0];
            out.d0[k] = a[1];
        }
        return;
    }
#endif
    pre(cudaStream_t(0));
    bool bail = false;
    out.last = jacobiStopSweeps
    (
        base, host, P, w, maxSweep, prev, bail,
        [&](const int i) { body(cudaStream_t(0), i, static_cast<const double*>(nullptr)); }
    );
    out.bailed = bail;
    if (!bail) tail(cudaStream_t(0), static_cast<const double*>(nullptr), out.last);
    const double* h = host.data() + P;
    for (int k = 0; k < P; k++)
    {
        const double st = host[k];
        const int j = st > 0 ? int(st) - 1 : st < 0 ? int(-st) - 1 : -1;
        out.j[k] = st > 0 ? j : -1;
        if (st < 0) out.stop[k] = j;
        out.r0[k] = jRatio(h[3*k], h[3*k + 1], bail);
        out.rF[k] = j >= 0 ? jRatio(h[size_t(w)*j + 3*k], h[size_t(w)*j + 3*k + 1], bail) : 0.0;
        out.n0[k] = h[3*k];
        out.d0[k] = h[3*k + 1];
    }
}

//- Free a JGraph cache
inline void jacobiGraphsFree(std::vector<JGraph>& cache, cudaStream_t& cs)
{
    for (JGraph& c : cache)
    {
        if (c.g) cudaGraphExecDestroy(c.g);
        cudaFree(c.sum);
    }
    cache.clear();
    if (cs) cudaStreamDestroy(cs);
    cs = nullptr;
}

} // anonymous namespace

#endif
