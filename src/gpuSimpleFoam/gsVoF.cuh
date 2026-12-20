/*---------------------------------------------------------------------------*\
  gsVoF.cuh - part of gpuSimple.cu, included once by it (one translation
  unit), after gsSolverImpl.  The volume-of-fluid phase fraction on the GPU:
  OpenFOAM 14's twoPhaseSolver::alphaSolve with the explicit MULES limiter
  (Gauss interfaceCompression vanLeer, Euler), the interface normal flux
  nHatf of interfaceProperties::calculateK, and its boundary conditions.

  Every sum over a cell's faces runs in OpenFOAM's order: the internal faces
  in ascending face index (cfFace), then the boundary faces in patch order
  (cbFace), so the arithmetic follows foamRun's face loops.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#pragma once

namespace gsv
{

//- Boundary conditions of alpha
enum { VZG = 0, VIO = 1, VFV = 2 };   // zeroGradient, inletOutlet, fixedValue

__device__ inline double pos0(const double x) { return x >= 0 ? 1.0 : 0.0; }
__device__ inline double sgn(const double x) { return x >= 0 ? 1.0 : -1.0; }

__device__ inline void atomicMaxD(double* a, const double v)
{
    unsigned long long* p = reinterpret_cast<unsigned long long*>(a);
    unsigned long long old = *p;
    while (__longlong_as_double(old) < v)
    {
        const unsigned long long assumed = old;
        old = atomicCAS(p, assumed, __double_as_longlong(v));
        if (old == assumed) break;
    }
}

//- The Courant numbers' parts (basicFluidSolver and twoPhaseVoFSolver
//  correctCoNum): sumPhi = fvc::surfaceSum(mag(phi)) in OpenFOAM's face
//  order; acc[0] max sumPhi/V, acc[1] max nearInterface sumPhi/V, acc[2] sum
//  sumPhi, acc[3] sum nearInterface sumPhi
__global__ void kVCourant(const DMesh m, const double* phi, const double* a, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        s += fabs(phi[e >= 0 ? e : ~e]);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++) s += fabs(phi[m.nF + m.cbFace[q]]);
    // interfaceProperties::nearInterface: pos0(alpha1 - 0.01) pos0(0.99 - alpha1)
    const double nearIfc = (a[c] - 0.01 >= 0 ? 1.0 : 0.0)*(0.99 - a[c] >= 0 ? 1.0 : 0.0);
    const double sa = nearIfc*s;
    atomicMaxD(acc, s/m.V[c]);
    atomicMaxD(acc + 1, sa/m.V[c]);
    atomicAdd(acc + 2, s);
    atomicAdd(acc + 3, sa);
}

__device__ inline void atomicMinD(double* a, const double v)
{
    unsigned long long* p = reinterpret_cast<unsigned long long*>(a);
    unsigned long long old = *p;
    while (__longlong_as_double(old) > v)
    {
        const unsigned long long assumed = old;
        old = atomicCAS(p, assumed, __double_as_longlong(v));
        if (old == assumed) break;
    }
}

//- alpha's boundary values (correctBoundaryConditions) and snGrad
//  inletOutlet is mixed: valueFraction 1 - pos0(phi), refGrad 0
__global__ void kVBC
(
    const DMesh m, const int* type, const double* ref, const double* phiB,
    const double* a, double* ab, double* sn, const int setValue = 1
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double pif = a[m.bCell[b]];
    const double dc = m.bDelta[b];
    const int t = type[b];
    if (t == VIO)
    {
        const double vf = 1.0 - pos0(phiB[b]);
        if (setValue) ab[b] = vf*ref[b] + (1.0 - vf)*(pif + 0.0/dc);
        sn[b] = vf*(ref[b] - pif)*dc + (1.0 - vf)*0.0;
    }
    else if (t == VFV)
    {
        if (setValue) ab[b] = ref[b];
        sn[b] = dc*(ab[b] - pif);
    }
    else
    {
        if (setValue) ab[b] = pif;
        sn[b] = 0;
    }
}

//- Gauss linear gradient, as gaussGrad::gradf: face values
//  w (P - N) + N, sums in face order, then divided by V
__global__ void kVGrad(const DMesh m, const double* x, const double* xb, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double xP = x[m.own[f]], xN = x[m.nei[f]];
        const double xf = m.w[f]*(xP - xN) + xN;
        const double a0 = m.Sf[3*f]*xf, a1 = m.Sf[3*f+1]*xf, a2 = m.Sf[3*f+2]*xf;
        if (e >= 0) { s0 += a0; s1 += a1; s2 += a2; }
        else        { s0 -= a0; s1 -= a1; s2 -= a2; }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        s0 += m.bSf[3*b]*xb[b]; s1 += m.bSf[3*b+1]*xb[b]; s2 += m.bSf[3*b+2]*xb[b];
    }
    const double V = m.V[c];
    g[3*c] = s0/V; g[3*c+1] = s1/V; g[3*c+2] = s2/V;
}

//- gaussGrad::correctBoundaryConditions: gb = g_P + n (snGrad - n.g_P)
__global__ void kVGradB(const DMesh m, const double* g, const double* sn, double* gb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    double n[3], gc[3];
    for (int j = 0; j < 3; j++)
    {
        n[j] = m.bSf[3*b+j]/m.bMagSf[b];
        gc[j] = g[3*c+j];
    }
    const double ng = n[0]*gc[0] + n[1]*gc[1] + n[2]*gc[2];
    const double d = sn[b] - ng;
    for (int j = 0; j < 3; j++) gb[3*b+j] = gc[j] + n[j]*d;
}

__device__ inline double nHatOf(const double g0, const double g1, const double g2,
    const double* S, const double deltaN)
{
    const double mag = sqrt(g0*g0 + g1*g1 + g2*g2);
    const double d = mag + deltaN;
    return (g0/d)*S[0] + (g1/d)*S[1] + (g2/d)*S[2];
}

//- interfaceProperties::calculateK's nHatf: grad(alpha) interpolated
//  linearly, over its magnitude plus deltaN, dotted with Sf (no contact
//  angle); faces [0, nF) internal, [nF, nF + nB) boundary
__global__ void kVNHat
(
    const DMesh m, const double* g, const double* gb, const double deltaN, double* nHatf
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m.nF + m.nB) return;
    if (i < m.nF)
    {
        const int P = m.own[i], N = m.nei[i];
        const double w = m.w[i];
        double gf[3];
        for (int j = 0; j < 3; j++) gf[j] = w*(g[3*P+j] - g[3*N+j]) + g[3*N+j];
        nHatf[i] = nHatOf(gf[0], gf[1], gf[2], m.Sf + 3*i, deltaN);
    }
    else
    {
        const int b = i - m.nF;
        nHatf[i] = nHatOf(gb[3*b], gb[3*b+1], gb[3*b+2], m.bSf + 3*b, deltaN);
    }
}

//- fvc::flux(phi, alpha, "Gauss interfaceCompression vanLeer cAlpha") and
//  the upwind flux phiBD = upwind(phi).flux(alpha); with phiCorr = flux -
//  phiBD (explicit MULES).  Boundary faces: alpha_b clipped to [0, 1], and
//  phiBD the flux itself (MULES::limit sets non-coupled patches so).
__global__ void kVFlux
(
    const DMesh m, const double* dC, const double cAlpha, const double* a,
    const double* ab, const double* g, const double* phi, const double* nHatf,
    double* aPhi, double* phiBD, double* phiCorr, const int explicitMode
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m.nF + m.nB) return;
    const double ph = phi[i];
    if (i < m.nF)
    {
        const int P = m.own[i], N = m.nei[i];
        const double aP = a[P], aN = a[N], w = m.w[i];
        // vanLeer, NVDTVD r with d = C_N - C_P
        const double gradf = aN - aP;
        const int cu = ph > 0 ? P : N;
        const double gradcf =
            dC[3*i]*g[3*cu] + dC[3*i+1]*g[3*cu+1] + dC[3*i+2]*g[3*cu+2];
        double r;
        if (fabs(gradcf) >= 1000*fabs(gradf))
        {
            r = 2*1000*sgn(gradcf)*sgn(gradf) - 1;
        }
        else
        {
            r = 2*(gradcf/gradf) - 1;
        }
        const double lim = (r + fabs(r))/(1 + fabs(r));
        const double wl = lim*w + (1.0 - lim)*pos0(ph);
        const double vl = wl*(aP - aN) + aN;
        const double vff = w*(aP - aN) + aN;
        const double vfc = cAlpha*sgn(ph)*vff*(1 - vff)*nHatf[i]/m.magSf[i];
        const double tv = fmin(fmax(vl + vfc, 0.0), 1.0);
        const double f = ph*tv;
        aPhi[i] = f;
        if (explicitMode)
        {
            const double wu = pos0(ph);
            const double bd = ph*(wu*(aP - aN) + aN);
            phiBD[i] = bd;
            phiCorr[i] = f - bd;
        }
    }
    else
    {
        const double tv = fmin(fmax(ab[i - m.nF], 0.0), 1.0);
        const double f = ph*tv;
        aPhi[i] = f;
        if (explicitMode)
        {
            phiBD[i] = f;
            phiCorr[i] = f - f;
        }
    }
}

//- MULES::limiter, the per-cell set-up: SuCorr, the bounds psiMaxn and
//  psiMinn (neighbours and fixesValue boundary values, within [0, 1]) as
//  room for in/outflow, the sums of +/- phiCorr, and the j = 0 lambdas.
//  explicitMode: MULES::limit (SuCorr from the old alpha and phiBD); else
//  MULES::limitCorr (SuCorr = V rDeltaT alpha).
__global__ void kVLimInit
(
    const DMesh m, const int explicitMode, const double rDeltaT, const double* a,
    const double* a0, const double* ab, const int* bFix, const double* phiBD,
    const double* phiCorr, double* psiMaxn, double* psiMinn, double* sumPhip,
    double* mSumPhim, double* lamM, double* lamP
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double V = m.V[c];
    double Su;
    if (explicitMode)
    {
        Su = V*(rDeltaT*a0[c]);
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int e = m.cfFace[q];
            if (e >= 0) Su -= phiBD[e]; else Su += phiBD[~e];
        }
        for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
        {
            Su -= phiBD[m.nF + m.cbFace[q]];
        }
    }
    else
    {
        Su = (V*rDeltaT)*a[c];
    }
    double mx = 0, mn = 1, sp = 0, sm = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double an = a[e >= 0 ? m.nei[f] : m.own[f]];
        mx = fmax(mx, an);
        mn = fmin(mn, an);
        const double pc = phiCorr[f];
        if (e >= 0)
        {
            if (pc > 0) sp += pc; else sm -= pc;
        }
        else
        {
            if (pc > 0) sm += pc; else sp -= pc;
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        if (bFix[b])
        {
            mx = fmax(mx, ab[b]);
            mn = fmin(mn, ab[b]);
        }
        const double pc = phiCorr[m.nF + b];
        if (pc > 0) sp += pc; else sm -= pc;
    }
    mx = fmin(mx, 1.0);
    mn = fmax(mn, 0.0);
    mx = V*(rDeltaT*mx) - Su;
    mn = Su - V*(rDeltaT*mn);
    psiMaxn[c] = mx;
    psiMinn[c] = mn;
    sumPhip[c] = sp;
    mSumPhim[c] = sm;
    // rootVSmall: sqrt(numeric_limits<double>::min()), as MULESlimiter.C adds it
    lamM[c] = fmax(fmin(mx/(sm + 1.4916681462400413e-154), 1.0), 0.0);
    lamP[c] = fmax(fmin(mn/(sp + 1.4916681462400413e-154), 1.0), 0.0);
}

//- MULES::limiter, iteration j > 0: the cell lambdas from the sums of
//  lambda*phiCorr. With a tolerance (lim, see gsVoFLimiter) the iteration
//  first looks at iteration j-1's largest change: below tol the limiter has
//  converged, lim[0] = j records the iterations it took and the rest of
//  them do nothing, as the host's loop broke off there. In the limiter's
//  graph (ctl) kVLimNext has made that test.
__global__ void kVLimCells
(
    const DMesh m, const double* lambda, const double* phiCorr,
    const double* psiMaxn, const double* psiMinn, const double* sumPhip,
    const double* mSumPhim, double* lamM, double* lamP,
    double* lim, const int j, const double tol, const double* ctl
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (lim && !ctl)
    {
        if (lim[0] != 0) return;
        if (lim[j] < tol)
        {
            if (c == 0) lim[0] = j;
            return;
        }
    }
    if (c >= m.nC) return;
    double slp = 0, mslm = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double lpc = lambda[f]*phiCorr[f];
        if (e >= 0)
        {
            if (lpc > 0) slp += lpc; else mslm -= lpc;
        }
        else
        {
            if (lpc > 0) mslm += lpc; else slp -= lpc;
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int i = m.nF + m.cbFace[q];
        const double lpc = lambda[i]*phiCorr[i];
        if (lpc > 0) slp += lpc; else mslm -= lpc;
    }
    lamM[c] = fmax(fmin((slp + psiMaxn[c])/(mSumPhim[c] + 1.4916681462400413e-154), 1.0), 0.0);
    lamP[c] = fmax(fmin((mslm + psiMinn[c])/(sumPhip[c] + 1.4916681462400413e-154), 1.0), 0.0);
}

//- MULES::limiter, the face lambdas, and the largest change weighted by
//  phiCorr's residual (acc, when tol > 0); nothing once the limiter has
//  converged (lim[0] != 0, kVLimCells). In the limiter's graph (ctl) the
//  iteration j and rDeltaT come from ctl[0..1] and acc is lim[1 + j].
__global__ void kVLimFaces
(
    const DMesh m, double rDeltaT, const double tol, const double* phiBD,
    const double* phiCorr, const double* lamM, const double* lamP, double* lambda,
    double* acc, double* lim, const double* ctl
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (ctl)
    {
        acc = lim + 1 + int(ctl[0]);
        rDeltaT = ctl[1];
    }
    else if (lim && lim[0] != 0) return;
    if (i >= m.nF + m.nB) return;
    const double pc = phiCorr[i];
    const double l0 = lambda[i];
    if (i < m.nF)
    {
        const int P = m.own[i], N = m.nei[i];
        const double l = pc > 0 ? fmin(lamP[P], lamM[N]) : fmin(lamM[P], lamP[N]);
        lambda[i] = l;
        if (tol > 0)
        {
            const double res = fabs(pc)/fmin(m.V[P]*rDeltaT, m.V[N]*rDeltaT);
            if (res > tol) atomicMaxD(acc, fabs(l - l0)*res);
        }
    }
    else
    {
        const int b = i - m.nF;
        if ((phiBD[i] + pc) > 2.220446049250313e-16*2.220446049250313e-16)   // small*small
        {
            const int c = m.bCell[b];
            const double l = pc > 0 ? lamP[c] : lamM[c];
            lambda[i] = l;
            if (tol > 0)
            {
                const double res = fabs(pc)/(m.V[c]*rDeltaT);
                if (res > tol) atomicMaxD(acc, fabs(l - l0)*res);
            }
        }
    }
}

//- The alpha step's report and limiter slots: zero, and rDeltaT in each
//  limiter call's ctl[1] (calls of nLim slots after 3, ctl at 1 + nIter)
__global__ void kVLimSlots
(
    double* s, const int n, const int nCalls, const int nLim, const int nIter,
    const double rDeltaT
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int k = (i - 3)/nLim, o = (i - 3) - k*nLim;
    s[i] = (i >= 3 && k < nCalls && o == 2 + nIter) ? rDeltaT : 0.0;
}

#if CUDART_VERSION >= 12040 && !defined(GS_NO_COND_GRAPH)
#define GSV_LIMITER_GRAPH 1
//- After limiter iteration j = ctl[0] (the limiter's graph): with a
//  tolerance, stop if its largest change is below it (lim[0] = j + 1, the
//  iterations taken, as the host's loop broke off); stop after nIter
__global__ void kVLimNext
(
    double* lim, double* ctl, const int nIter, const double tol,
    cudaGraphConditionalHandle h
)
{
    const int j = int(ctl[0]);
    bool go = j + 1 < nIter;
    if (tol > 0 && lim[1 + j] < tol)
    {
        lim[0] = j + 1;
        go = false;
    }
    ctl[0] = j + 1;
    cudaGraphSetConditional(h, go ? 1u : 0u);
}
#endif

//- explicit: psiPhi = phiBD + lambda*phiCorr; else phiCorr *= lambda
__global__ void kVLimApply
(
    const int n, const int explicitMode, const double* phiBD, const double* lambda,
    double* phiCorr, double* aPhi
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (explicitMode) aPhi[i] = phiBD[i] + lambda[i]*phiCorr[i];
    else phiCorr[i] = phiCorr[i]*lambda[i];
}

//- fvc::surfaceIntegrate of a face field (internal then boundary), / V
__device__ inline double surfInt(const DMesh& m, const int c, const double* x)
{
    double s = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0) s += x[e]; else s -= x[~e];
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++) s += x[m.nF + m.cbFace[q]];
    return s/m.V[c];
}

//- The semi-implicit predictor's matrix, fvm::ddt(alpha) (Euler) +
//  fvm::div(phi, alpha) (Gauss upwind): faces
__global__ void kVMatFaces
(
    const DMesh m, const int* type, const double* ref, const double* phi,
    double* lower, double* upper, double* ic, double* bc
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m.nF + m.nB) return;
    const double ph = phi[i];
    if (i < m.nF)
    {
        const double l = -pos0(ph)*ph;
        lower[i] = l;
        upper[i] = l + ph;
    }
    else
    {
        // internalCoeffs = phi valueInternalCoeffs, boundaryCoeffs =
        // -phi valueBoundaryCoeffs
        const int b = i - m.nF;
        double vic, vbc;
        const int t = type[b];
        if (t == VIO)
        {
            const double vf = 1.0 - pos0(ph);
            vic = 1.0*(1.0 - vf);
            vbc = vf*ref[b] + (1.0 - vf)*0.0/m.bDelta[b];
        }
        else if (t == VFV) { vic = 0; vbc = ref[b]; }
        else { vic = 1; vbc = 0; }
        ic[b] = ph*vic;
        bc[b] = -ph*vbc;
    }
}

//- ... cells: diag = rDeltaT V + negSumDiag + internalCoeffs, source =
//  rDeltaT alpha0 V + boundaryCoeffs, and sumA for the residual's norm
__global__ void kVMatCells
(
    const DMesh m, const double rDeltaT, const double* a0, const double* lower,
    const double* upper, const double* ic, const double* bc, double* diag,
    double* src, double* sumA
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double conv = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0) conv -= lower[e]; else conv -= upper[~e];
    }
    double d = rDeltaT*m.V[c] + conv;
    double s = (rDeltaT*a0[c])*m.V[c];
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        d += ic[b];
        s += bc[b];
    }
    diag[c] = d;
    src[c] = s;
    double sa = d;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0) sa += upper[e]; else sa += lower[~e];
    }
    sumA[c] = sa;
}

__global__ void kVSumX(const int n, const double* x, double* acc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(acc + 3, x[i]);
}

//- The predictor's stopping test (gsVoFSolve's), made on the device as JStop
//  makes OpenFOAM's: sweep i >= 1 reads sweep i - 1's residual and, if that
//  iterate is accepted, copies it forward (xPrev) and records 1 + i in
//  *state; later sweeps do nothing
struct VStop
{
    double tol, relTol;
    int minIter, maxIter;
    double* state;
};

//- One Jacobi sweep i of the predictor's matrix, with the sums of OpenFOAM's
//  normalised residual of its input x, in slots of 4 per sweep at acc + 4i:
//  |b - Ax|, |Ax - xRef sumA| + |b - xRef sumA| for xRef = sum(x)/nC, -,
//  sum(x); the output's sum goes to sweep i + 1's. The solve stops on the
//  device (VStop).
__global__ void kVJacobiStop
(
    const DMesh m, const double* diag, const double* lower, const double* upper,
    const double* src, const double* sumA, const double* xPrev, const double* x,
    double* xn, double* acc, int i, const VStop vs, const JRing jr
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (jr.ctl)
    {
        i = int(jr.ctl[0]);
        xPrev = jr.r[(i + 2) % 3];
        x = jr.r[i % 3];
        xn = jr.r[(i + 1) % 3];
    }
    if (i > 0)
    {
        const double st = *vs.state;
        if (st > 0 && st < i) return;
        const int j = i - 1;
        const double r0 = acc[0]/(acc[1] + 1e-20);
        const double r = acc[4*j]/(acc[4*j + 1] + 1e-20);
        const bool done =
            j >= vs.minIter
         && (r < vs.tol || (vs.relTol > 0 && r < vs.relTol*r0) || j >= vs.maxIter);
        if (done)
        {
            if (c < m.nC) xn[c] = xPrev[c];
            if (c == 0) *vs.state = i;
            return;
        }
    }
    if (c >= m.nC) return;
    double off = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        if (e >= 0) off += upper[e]*x[m.nei[e]];
        else off += lower[~e]*x[m.own[~e]];
    }
    double* a = acc + 4*i;
    const double Ax = diag[c]*x[c] + off;
    const double pA = (a[3]/m.nC)*sumA[c];
    atomicAdd(a, fabs(src[c] - Ax));
    atomicAdd(a + 1, fabs(Ax - pA) + fabs(src[c] - pA));
    const double v = (src[c] - off)/diag[c];
    xn[c] = v;
    atomicAdd(a + 4 + 3, v);
}

//- fvMatrix::flux(): upper x_N - lower x_P; boundary internalCoeffs x_P -
//  boundaryCoeffs
__global__ void kVMatFlux
(
    const DMesh m, const double* lower, const double* upper, const double* ic,
    const double* bc, const double* x, double* aPhi
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m.nF + m.nB) return;
    if (i < m.nF)
    {
        aPhi[i] = upper[i]*x[m.nei[i]] - lower[i]*x[m.own[i]];
    }
    else
    {
        const int b = i - m.nF;
        aPhi[i] = ic[b]*x[m.bCell[b]] - bc[b];
    }
}

//- y = a - b
__global__ void kVSub(const int n, const double* a, const double* b, double* y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] - b[i];
}

//- y += s x
__global__ void kVAxpy(const int n, const double s, const double* x, double* y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) y[i] = s == 1.0 ? y[i] + x[i] : y[i] + s*x[i];
}

//- y = 0.5 y + 0.5 x
__global__ void kVHalf(const int n, const double* x, double* y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.5*y[i] + 0.5*x[i];
}

//- MULES::explicitSolve (Euler, rho 1, no sources)
__global__ void kVExplicit
(
    const DMesh m, const double rDeltaT, const double* aPhi, const double* a0, double* a
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double div = surfInt(m, c, aPhi);
    a[c] = (a0[c]*rDeltaT - div)/rDeltaT;
}

//- MULES::correct (Euler, rho 1, Sp 0)
__global__ void kVCorrect(const DMesh m, const double rDeltaT, const double* phiCorr, double* a)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double div = surfInt(m, c, phiCorr);
    a[c] = (rDeltaT*a[c] - div)/rDeltaT;
}

__global__ void kVFill(const int n, const double x, double* y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) y[i] = x;
}

//- sum(alpha V), min, max into acc[0..2] (a report only), from 0, 1e300 and
//  -1e300 (thread 0 of a single block, init)
__global__ void kVStatsInit(double* acc)
{
    acc[0] = 0;
    acc[1] = 1e300;
    acc[2] = -1e300;
}

__global__ void kVStats(const DMesh m, const double* a, double* acc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    atomicAdd(acc, a[c]*m.V[c]);
    atomicMinD(acc + 1, a[c]);
    atomicMaxD(acc + 2, a[c]);
}

struct Flow;

struct Impl
{
    gsSolverImpl* s = nullptr;
    gsVoFControls c;
    double* dC = nullptr;                 // C_N - C_P per internal face
    int *bType = nullptr, *bFix = nullptr;
    double *bRef = nullptr;
    double *a, *a0, *ab, *sn, *g, *gb;    // alpha, old alpha, boundary, snGrad, grad
    double *phi, *nHatf, *aPhi, *aPhiUn, *phiBD, *phiCorr, *lambda;
    double *psiMaxn, *psiMinn, *sumPhip, *mSumPhim, *lamM, *lamP, *acc;
    // semi-implicit predictor
    double *lower = nullptr, *upper, *ic, *bc, *diag, *src, *sumA, *xn, *a10, *ab10;
    // its Jacobi sweeps, which stop on the device: a third iterate, the state
    // slot and 4 residual slots per sweep (jaccHost the host's copy), the
    // last solve's sweeps
    double *xp = nullptr, *jacc = nullptr;
    std::vector<double> jaccHost;
    int prevIters = 0;
    // an alpha step's report, read back once: the stats (3), then for each
    // limiter call its state, each iteration's largest change, and the
    // graph's iteration and rDeltaT (3 + nIter)
    double* rslots = nullptr;
    std::vector<double> rslotsHost;
    // the limiter's loop as a graph (GSV_LIMITER_GRAPH), one per call site
    // (phiBD, slots); a stream to capture on
    struct LimGraph { const double* phiBD; const double* lim; cudaGraphExec_t g; };
    std::vector<LimGraph> limGraphs;
    cudaStream_t capture = nullptr;
    // the coupled flow (gsVoFFlow.cuh)
    Flow* flow = nullptr;
};

} // namespace gsv

struct gsVoFImpl : gsv::Impl {};

namespace
{

void gsVoFFlowFree(gsv::Flow* f);

//- alpha's boundary values, its gradient and the interface normal flux
//  (alpha2 = 1 - alpha1 is implied; correctInterface)
void gsVoFInterface(gsv::Impl& v, const bool evaluate = true)
{
    const DMesh& m = v.s->m;
    using namespace gsv;
    kVBC<<<blocks(m.nB), TPB>>>
    (
        m, v.bType, v.bRef, v.phi + m.nF, v.a, v.ab, v.sn, evaluate ? 1 : 0
    );
    kVGrad<<<blocks(m.nC), TPB>>>(m, v.a, v.ab, v.g);
    kVGradB<<<blocks(m.nB), TPB>>>(m, v.g, v.sn, v.gb);
    kVNHat<<<blocks(m.nF + m.nB), TPB>>>(m, v.g, v.gb, v.c.deltaN, v.nHatf);
}

//- The predictor's Jacobi sweeps to OpenFOAM's normalised residual
void gsVoFSolve(gsv::Impl& v, gsVoFReport* rep)
{
    const DMesh& m = v.s->m;
    using namespace gsv;
    // sweep it accepts its input when it >= minIter and r < tol, r <
    // relTol*r0 or it >= maxIter: the test runs on the device (VStop), so
    // the sweeps go in batches with one look at the residuals each
    const int maxSweep = std::max(std::max(v.c.solveMinIter, v.c.solveMaxIter), 0);
    double* acc = v.jacc + 1;
    double* ring[3] = {v.a, v.xn, v.xp};
    const VStop vs{v.c.solveTol, v.c.solveRelTol, v.c.solveMinIter, v.c.solveMaxIter, v.jacc};
    gsSolverImpl& s = *v.s;
    jacobiSolve
    (
        s.jgraphs, s.jcap,
        {v.jacc, ring[0], ring[1], ring[2], v.diag, v.lower, v.upper, v.src, v.sumA},
        v.c.solveTol, v.c.solveRelTol, maxSweep, v.prevIters, v.jacc, v.jaccHost, 1, 4,
        s.jsum, s.jout,
        [&](cudaStream_t cs)
        {
            GS_CUDA(cudaMemsetAsync(v.jacc, 0, v.jaccHost.size()*sizeof(double), cs));
            kVSumX<<<blocks(m.nC), TPB, 0, cs>>>(m.nC, ring[0], acc);
        },
        [&](cudaStream_t cs, const int i, const double* ctl)
        {
            kVJacobiStop<<<blocks(m.nC), TPB, 0, cs>>>
            (
                m, v.diag, v.lower, v.upper, v.src, v.sumA, ring[(i + 2) % 3],
                ring[i % 3], ring[(i + 1) % 3], acc, i, vs, JRing{ring[0], ring[1], ring[2], ctl}
            );
        },
        [&](cudaStream_t, const double*, const int) {}
    );
    // the accepted iterate is the last working sweep's output: alpha moves
    // round the three buffers
    const int last = s.jout.last;
    v.a = ring[(last + 1) % 3];
    v.xn = ring[(last + 2) % 3];
    v.xp = ring[last % 3];
    const int it = s.jout.j[0];
    v.prevIters = it;
    const double r0 = s.jout.r0[0];
    const double r = s.jout.rF[0];
    if (rep)
    {
        rep->solveInitial = r0;
        rep->solveFinal = r;
        rep->solveIters = it;
    }
}

#ifdef GSV_LIMITER_GRAPH
//- The limiter's loop as one graph: lambda = 1, iteration 0's faces, then a
//  WHILE node around an iteration's cells and faces, kVLimNext deciding
//  after each whether to go on (lim: the call's slots, ctl = lim + 1 + nIter)
cudaGraphExec_t gsVoFLimiterGraph(gsv::Impl& v, const double* phiBD, double* lim)
{
    for (const gsv::Impl::LimGraph& lg : v.limGraphs)
    {
        if (lg.phiBD == phiBD && lg.lim == lim) return lg.g;
    }
    const DMesh& m = v.s->m;
    using namespace gsv;
    const int nFB = m.nF + m.nB;
    double* ctl = lim + 1 + v.c.nIter;
    if (!v.capture) GS_CUDA(cudaStreamCreate(&v.capture));
    cudaStream_t cs = v.capture;
    const cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
    cudaGraph_t g;
    GS_CUDA(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h;
    GS_CUDA(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
    GS_CUDA(cudaStreamBeginCaptureToGraph(cs, g, nullptr, nullptr, 0, mode));
    kVFill<<<blocks(nFB), TPB, 0, cs>>>(nFB, 1.0, v.lambda);
    kVLimFaces<<<blocks(nFB), TPB, 0, cs>>>
    (
        m, 0.0, v.c.tol, phiBD, v.phiCorr, v.lamM, v.lamP, v.lambda, nullptr, lim, ctl
    );
    kVLimNext<<<1, 1, 0, cs>>>(lim, ctl, v.c.nIter, v.c.tol, h);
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
    cudaGraph_t body = p.conditional.phGraph_out[0];
    GS_CUDA(cudaStreamEndCapture(cs, &g));
    GS_CUDA(cudaStreamBeginCaptureToGraph(cs, body, nullptr, nullptr, 0, mode));
    kVLimCells<<<blocks(m.nC), TPB, 0, cs>>>
    (
        m, v.lambda, v.phiCorr, v.psiMaxn, v.psiMinn, v.sumPhip, v.mSumPhim,
        v.lamM, v.lamP, lim, 0, v.c.tol, ctl
    );
    kVLimFaces<<<blocks(nFB), TPB, 0, cs>>>
    (
        m, 0.0, v.c.tol, phiBD, v.phiCorr, v.lamM, v.lamP, v.lambda, nullptr, lim, ctl
    );
    kVLimNext<<<1, 1, 0, cs>>>(lim, ctl, v.c.nIter, v.c.tol, h);
    GS_CUDA(cudaStreamEndCapture(cs, &body));
    gsv::Impl::LimGraph lg{phiBD, lim, nullptr};
    GS_CUDA(cudaGraphInstantiate(&lg.g, g, 0));
    GS_CUDA(cudaGraphDestroy(g));
    v.limGraphs.push_back(lg);
    return lg.g;
}
#endif

//- MULES::limiter's iterations after the set-up. With a tolerance the
//  test of each iteration's largest change runs on the device (lim: zeroed
//  state, then one slot per iteration; kVLimCells), and the iterations it
//  took are read with the step's report (gsVoFLimiterIters). With CUDA 12.4
//  on the loop is one graph launch (gsVoFLimiterGraph).
void gsVoFLimiter(gsv::Impl& v, const double rDeltaT, const double* phiBD, double* lim)
{
    const DMesh& m = v.s->m;
    using namespace gsv;
    const int nFB = m.nF + m.nB;
#ifdef GSV_LIMITER_GRAPH
    if (v.c.nIter > 0)
    {
        GS_CUDA(cudaGraphLaunch(gsVoFLimiterGraph(v, phiBD, lim), 0));
        return;
    }
#endif
    const bool test = v.c.tol > 0;
    kVFill<<<blocks(nFB), TPB>>>(nFB, 1.0, v.lambda);
    for (int j = 0; j < v.c.nIter; j++)
    {
        if (j > 0)
        {
            kVLimCells<<<blocks(m.nC), TPB>>>
            (
                m, v.lambda, v.phiCorr, v.psiMaxn, v.psiMinn, v.sumPhip, v.mSumPhim,
                v.lamM, v.lamP, test ? lim : nullptr, j, v.c.tol, nullptr
            );
        }
        kVLimFaces<<<blocks(nFB), TPB>>>
        (
            m, rDeltaT, v.c.tol, phiBD, v.phiCorr, v.lamM, v.lamP, v.lambda,
            test ? lim + 1 + j : v.acc, test ? lim : nullptr, nullptr
        );
    }
}

//- The iterations a limiter call took, from its slots (host copy): the
//  host's loop stopped after the first iteration whose largest change was
//  below tol (a tolerance of 0 or less: never)
int gsVoFLimiterIters(const gsv::Impl& v, const double* lim)
{
    return v.c.tol > 0 && lim[0] != 0 ? int(lim[0]) : std::max(v.c.nIter, 0);
}

} // anonymous namespace

extern "C"
{

gsVoF gsVoFCreate
(
    gsSolver sp, const gsVoFControls* c, const int* bType, const int* bFix,
    const double* bRef, const double* dC, const double* alpha, const double* alphab,
    const double* phi, const double* nHatf, const double* alphaPhi
)
{
    gsVoFImpl* v = nullptr;
    try
    {
        gsSolverImpl& s = *sp;
        const DMesh& m = s.m;
        v = new gsVoFImpl();
        v->s = &s;
        v->c = *c;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF, nFB = nF + nB;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        v->bType = s.track(dcopy(bType, nB));
        v->bFix = s.track(dcopy(bFix, nB));
        v->bRef = s.track(dcopy(bRef, nB));
        v->dC = s.track(dcopy(dC, 3*nF));
        v->a = s.track(dcopy(alpha, nC));
        v->ab = s.track(dcopy(alphab, nB));
        v->phi = s.track(dcopy(phi, nFB));
        v->nHatf = s.track(dcopy(nHatf, nFB));
        v->aPhi = s.track(dcopy(alphaPhi, nFB));
        v->a0 = alloc(nC); v->sn = alloc(nB); v->g = alloc(3*nC); v->gb = alloc(3*nB);
        v->aPhiUn = alloc(nFB); v->phiBD = alloc(nFB); v->phiCorr = alloc(nFB);
        v->lambda = alloc(nFB);
        v->psiMaxn = alloc(nC); v->psiMinn = alloc(nC); v->sumPhip = alloc(nC);
        v->mSumPhim = alloc(nC); v->lamM = alloc(nC); v->lamP = alloc(nC);
        v->acc = alloc(4);
        v->rslotsHost.assign
        (
            3 + size_t(3 + std::max(c->nIter, 0))*std::max(c->nAlphaCorr, 0), 0.0
        );
        v->rslots = alloc(v->rslotsHost.size());
        if (c->MULESCorr)
        {
            v->lower = alloc(nF); v->upper = alloc(nF); v->ic = alloc(nB); v->bc = alloc(nB);
            v->diag = alloc(nC); v->src = alloc(nC); v->sumA = alloc(nC); v->xn = alloc(nC);
            v->xp = alloc(nC);
            const int maxSweep = std::max(std::max(c->solveMinIter, c->solveMaxIter), 0);
            v->jaccHost.assign(1 + 4*size_t(maxSweep + 3), 0.0);
            v->jacc = alloc(v->jaccHost.size());
            v->a10 = alloc(nC); v->ab10 = alloc(nB);
        }
        s.sync();
        return v;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        delete v;
        return nullptr;
    }
}

int gsVoFSetPhi(gsVoF v, const double* phi)
{
    try
    {
        const DMesh& m = v->s->m;
        GS_CUDA(cudaMemcpy(v->phi, phi, (m.nF + m.nB)*sizeof(double), cudaMemcpyHostToDevice));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsVoFAlphaStep(gsVoF vp, const double dt, gsVoFReport* rep)
{
    try
    {
        gsv::Impl& v = *vp;
        gsSolverImpl& s = *v.s;
        const DMesh& m = s.m;
        using namespace gsv;
        const double rDeltaT = 1.0/dt;
        const int nFB = m.nF + m.nB;
        GS_CUDA(cudaMemcpyAsync(v.a0, v.a, m.nC*sizeof(double), cudaMemcpyDeviceToDevice));
        // the limiter calls' slots (zero: running; the graph's rDeltaT)
        // after the 3 stats
        const int nLim = 3 + std::max(v.c.nIter, 0);
        {
            const int n = int(v.rslotsHost.size());
            kVLimSlots<<<blocks(n), TPB>>>
            (
                v.rslots, n, std::max(v.c.nAlphaCorr, 0), nLim, std::max(v.c.nIter, 0), rDeltaT
            );
        }
        auto lim = [&](const int k) { return v.rslots + 3 + size_t(k)*nLim; };
        if (v.c.MULESCorr)
        {
            // the upwind, implicit predictor; its flux is the matrix's
            kVMatFaces<<<blocks(nFB), TPB>>>
            (
                m, v.bType, v.bRef, v.phi, v.lower, v.upper, v.ic, v.bc
            );
            kVMatCells<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, v.a0, v.lower, v.upper, v.ic, v.bc, v.diag, v.src, v.sumA
            );
            gsVoFSolve(v, rep);
            kVBC<<<blocks(m.nB), TPB>>>(m, v.bType, v.bRef, v.phi + m.nF, v.a, v.ab, v.sn);
            kVMatFlux<<<blocks(nFB), TPB>>>(m, v.lower, v.upper, v.ic, v.bc, v.a, v.aPhi);
            gsVoFInterface(v);
        }
        for (int aCorr = 0; aCorr < v.c.nAlphaCorr; aCorr++)
        {
            if (v.c.MULESCorr)
            {
                // MULES::correct of the high-order flux's difference from
                // alphaPhi
                kVBC<<<blocks(m.nB), TPB>>>(m, v.bType, v.bRef, v.phi + m.nF, v.a, v.ab, v.sn);
                kVGrad<<<blocks(m.nC), TPB>>>(m, v.a, v.ab, v.g);
                kVFlux<<<blocks(nFB), TPB>>>
                (
                    m, v.dC, v.c.cAlpha, v.a, v.ab, v.g, v.phi, v.nHatf, v.aPhiUn,
                    nullptr, nullptr, 0
                );
                kVSub<<<blocks(nFB), TPB>>>(nFB, v.aPhiUn, v.aPhi, v.phiCorr);
                GS_CUDA(cudaMemcpyAsync(v.a10, v.a, m.nC*sizeof(double), cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(v.ab10, v.ab, m.nB*sizeof(double), cudaMemcpyDeviceToDevice));
                kVLimInit<<<blocks(m.nC), TPB>>>
                (
                    m, 0, rDeltaT, v.a, v.a0, v.ab, v.bFix, v.aPhiUn, v.phiCorr,
                    v.psiMaxn, v.psiMinn, v.sumPhip, v.mSumPhim, v.lamM, v.lamP
                );
                gsVoFLimiter(v, rDeltaT, v.aPhiUn, lim(aCorr));
                kVLimApply<<<blocks(nFB), TPB>>>(nFB, 0, v.aPhiUn, v.lambda, v.phiCorr, v.aPhi);
                kVCorrect<<<blocks(m.nC), TPB>>>(m, rDeltaT, v.phiCorr, v.a);
                kVBC<<<blocks(m.nB), TPB>>>(m, v.bType, v.bRef, v.phi + m.nF, v.a, v.ab, v.sn);
                if (aCorr == 0)
                {
                    kVAxpy<<<blocks(nFB), TPB>>>(nFB, 1.0, v.phiCorr, v.aPhi);
                }
                else
                {
                    kVHalf<<<blocks(m.nC), TPB>>>(m.nC, v.a10, v.a);
                    kVHalf<<<blocks(m.nB), TPB>>>(m.nB, v.ab10, v.ab);
                    kVAxpy<<<blocks(nFB), TPB>>>(nFB, 0.5, v.phiCorr, v.aPhi);
                }
                gsVoFInterface(v, false);
                continue;
            }
            // the flux of the interfaceCompression vanLeer scheme, its upwind
            // part phiBD and the correction phiCorr
            kVBC<<<blocks(m.nB), TPB>>>(m, v.bType, v.bRef, v.phi + m.nF, v.a, v.ab, v.sn);
            kVGrad<<<blocks(m.nC), TPB>>>(m, v.a, v.ab, v.g);
            kVFlux<<<blocks(nFB), TPB>>>
            (
                m, v.dC, v.c.cAlpha, v.a, v.ab, v.g, v.phi, v.nHatf, v.aPhi,
                v.phiBD, v.phiCorr, 1
            );
            // MULES::explicitSolve: limit, then the explicit update
            kVLimInit<<<blocks(m.nC), TPB>>>
            (
                m, 1, rDeltaT, v.a, v.a0, v.ab, v.bFix, v.phiBD, v.phiCorr,
                v.psiMaxn, v.psiMinn, v.sumPhip, v.mSumPhim, v.lamM, v.lamP
            );
            gsVoFLimiter(v, rDeltaT, v.phiBD, lim(aCorr));
            kVLimApply<<<blocks(nFB), TPB>>>(nFB, 1, v.phiBD, v.lambda, v.phiCorr, v.aPhi);
            kVExplicit<<<blocks(m.nC), TPB>>>(m, rDeltaT, v.aPhi, v.a0, v.a);
            // correctBoundaryConditions, then correctInterface
            gsVoFInterface(v);
        }
        if (rep)
        {
            // the stats and the limiter iterations in one copy
            kVStatsInit<<<1, 1>>>(v.rslots);
            kVStats<<<blocks(m.nC), TPB>>>(m, v.a, v.rslots);
            const size_t n = 3 + size_t(nLim)*std::max(v.c.nAlphaCorr, 0);
            GS_CUDA(cudaMemcpy(v.rslotsHost.data(), v.rslots, n*sizeof(double), cudaMemcpyDeviceToHost));
            const double* h = v.rslotsHost.data();
            int iters = 0;
            for (int k = 0; k < v.c.nAlphaCorr; k++)
            {
                iters += gsVoFLimiterIters(v, h + 3 + size_t(k)*nLim);
            }
            rep->volume = h[0];
            rep->alphaMin = h[1];
            rep->alphaMax = h[2];
            rep->limiterIters = iters;
        }
        s.check();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsVoFCourant(gsVoF v, double* out)
{
    try
    {
        gsv::Impl& w = *v;
        const DMesh& m = w.s->m;
        GS_CUDA(cudaMemsetAsync(w.acc, 0, 4*sizeof(double)));
        gsv::kVCourant<<<blocks(m.nC), TPB>>>(m, w.phi, w.a, w.acc);
        GS_CUDA(cudaMemcpy(out, w.acc, 4*sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsVoFGet(gsVoF v, double* alpha, double* alphab, double* alphaPhi, double* nHatf)
{
    try
    {
        const DMesh& m = v->s->m;
        const size_t nFB = m.nF + m.nB;
        v->s->sync();
        GS_CUDA(cudaMemcpy(alpha, v->a, m.nC*sizeof(double), cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(alphab, v->ab, m.nB*sizeof(double), cudaMemcpyDeviceToHost));
        if (alphaPhi)
        {
            GS_CUDA(cudaMemcpy(alphaPhi, v->aPhi, nFB*sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (nHatf)
        {
            GS_CUDA(cudaMemcpy(nHatf, v->nHatf, nFB*sizeof(double), cudaMemcpyDeviceToHost));
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

void gsVoFDestroy(gsVoF v)
{
    // the device arrays belong to the solver's allocation list
    if (v)
    {
        for (const gsv::Impl::LimGraph& lg : v->limGraphs) cudaGraphExecDestroy(lg.g);
        if (v->capture) cudaStreamDestroy(v->capture);
        gsVoFFlowFree(v->flow);
    }
    delete v;
}

} // extern "C"
