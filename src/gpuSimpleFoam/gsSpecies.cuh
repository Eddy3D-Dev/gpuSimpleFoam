// gpuSimpleFoam: species (OpenFOAM 14's `multicomponentFluid` module)
//
// The kernels gpuSpeciesFoam adds to gpuFluidFoam's: the mixture of
// coefficientMulticomponentMixture (thermoType mixture multicomponentMixture)
// for constTransport<hConstThermo|eConstThermo<rhoConst<specie>>>, the thermo
// update with it, the mass-fraction equations
//     fvm::ddt(rho, Yi) + mvConvection->fvmDiv(phi, Yi)
//   - fvm::laplacian(DEff, Yi) == 0
// with the multivariateIndependent schemes upwind and vanLeer and
// unityLewisFourier's DEff = kappa/Cp, their Jacobi sweep for any number of
// species, and normaliseY.  Each follows the OpenFOAM expression named beside
// it, in the same order of operations.
//
// Mass fractions are a structure of arrays: Y[i*n + c] is specie i in cell
// (or boundary face) c of n.

#pragma once

#include "gsFluid.cuh"

//- The species' coefficients (nSpecies each, on the device) and the thermo
//  they are mixed into: rho0 the density, beta 0 (rhoConst is the Boussinesq
//  formula without expansion), Cp, hsRef, mu, rPr
struct SpMix
{
    int N;
    const double *rho, *Cp, *hsRef, *mu, *rPr;
    FluidThermo base;
};

//- coefficientMulticomponentMixture::thermoMixture(Y):
//      mixture_ = Y[0]*specieThermos[0];
//      mixture_ += Y[i]*specieThermos[i];      (i = 1 .. N-1)
//  with the operator+= of specie (Y), rhoConst (rho = Y/(Y1/rho1 + Y2/rho2)),
//  hConstThermo or eConstThermo (Cp, hsRef by mass fraction) and
//  constTransport (mu by mass fraction, rPr = 1/(Y1/rPr1 + Y2/rPr2)); each
//  specie's own Y is 1 and Tref is the first specie's
__device__ inline FluidThermo fMix
(
    const SpMix& s, const double* Y, const size_t stride, const size_t c
)
{
    FluidThermo t = s.base;
    double Ys = Y[c];
    double rho = s.rho[0], Cp = s.Cp[0], hs = s.hsRef[0], mu = s.mu[0], rPr = s.rPr[0];
    for (int i = 1; i < s.N; i++)
    {
        const double Yi = Y[i*stride + c];
        const double sumY = Ys + Yi;
        if (fabs(sumY) > 2.220446049250313e-16)   // small
        {
            rho = sumY/(Ys/rho + Yi/s.rho[i]);
            const double Y1 = Ys/sumY;
            const double Y2 = Yi/sumY;
            Cp = Y1*Cp + Y2*s.Cp[i];
            hs = Y1*hs + Y2*s.hsRef[i];
            mu = Y1*mu + Y2*s.mu[i];
            rPr = 1/(Y1/rPr + Y2/s.rPr[i]);
        }
        Ys = sumY;
    }
    t.rho0 = rho;
    t.beta = 0;
    t.Cp = Cp;
    t.hsRef = hs;
    t.mu = mu;
    t.rPr = rPr;
    return t;
}

//- mu and unityLewisFourier's diffusivity from the composition alone:
//  kappa/Cpv for the energy, DEff = kappa/Cp for the species (the same
//  number: rhoConst has CpMCv 0), kappa = Cp*mu*rPr
__global__ void kSpProps
(
    const int n, const SpMix mix, const double* Y, double* mu, double* alphahe
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const FluidThermo th = fMix(mix, Y, n, i);
    mu[i] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphahe[i] = kappa/Cp;
}

//- RhoFluidThermo::calculate(), cells, with the cell's composition
__global__ void kSpThermoCells
(
    const int n, const SpMix mix, const double* Y, const double* h, const double* p,
    double* T, double* rho, double* mu, double* alphahe
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const FluidThermo th = fMix(mix, Y, n, c);
    const double Tc = fT(th, h[c], p[c], T[c]);
    T[c] = Tc;
    rho[c] = fRho(th, p[c], Tc);
    mu[c] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphahe[c] = kappa/Cp;
}

//- RhoFluidThermo::calculate(), boundary faces, with the face's composition
__global__ void kSpThermoB
(
    const int nB, const SpMix mix, const int* bTFixed, const double* Yb, const double* pb,
    double* Tb, double* hb, double* rhob, double* mub, double* alphaheb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    const FluidThermo th = fMix(mix, Yb, nB, b);
    if (bTFixed[b])
    {
        hb[b] = fHs(th, pb[b], Tb[b]);
    }
    else
    {
        Tb[b] = fT(th, hb[b], pb[b], Tb[b]);
    }
    rhob[b] = fRho(th, pb[b], Tb[b]);
    mub[b] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphaheb[b] = kappa/Cp;
}

//- kFluidHBoundary with the mixture: he(T_b, patch) takes the face's
//  composition and pressure, he(T_b, faceCells) the cell's
__global__ void kSpHBoundary
(
    const DMesh m, const SpMix mix, const int* bTFixed, const double* Y, const double* Yb,
    const double* pb, const double* T, double* Tb, double* hb, double* hGradB, const double* p
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const FluidThermo thB = fMix(mix, Yb, m.nB, b);
    if (bTFixed[b])
    {
        hb[b] = fHs(thB, pb[b], Tb[b]);
        hGradB[b] = 0;
    }
    else
    {
        const int c = m.bCell[b];
        const FluidThermo thC = fMix(mix, Y, m.nC, c);
        Tb[b] = T[c];
        hGradB[b] =
            fCp(thB)*0.0
          + m.bDelta[b]*(fHs(thB, pb[b], Tb[b]) - fHs(thC, p[c], Tb[b]));
    }
}

//- fvc::grad(Yi), Gauss linear, as gaussGrad adds it up: the faces in their
//  order, the owner taking Sf*Yf and the neighbour its negative, Yf =
//  lambda*(Y_P - Y_N) + Y_N (surfaceInterpolationScheme::interpolate), then
//  the boundary faces, then the division by V. In the same order a field of
//  exact ones or zeros gives the bits OpenFOAM's gives, which the limiter's
//  sign tests see.
__global__ void kSpGrad(const DMesh m, const double* y, const double* yb, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double yn = y[m.nei[f]];
        const double yf = m.w[f]*(y[m.own[f]] - yn) + yn;
        const double t0 = m.Sf[3*f]*yf, t1 = m.Sf[3*f+1]*yf, t2 = m.Sf[3*f+2]*yf;
        if (e >= 0)
        {
            s0 += t0; s1 += t1; s2 += t2;
        }
        else
        {
            s0 -= t0; s1 -= t1; s2 -= t2;
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        s0 += m.bSf[3*b]*yb[b]; s1 += m.bSf[3*b+1]*yb[b]; s2 += m.bSf[3*b+2]*yb[b];
    }
    const double V = m.V[c];
    g[3*c] = s0/V; g[3*c+1] = s1/V; g[3*c+2] = s2/V;
}

//- Foam::sign: 1 for zero
__device__ inline double spSign(const double s)
{
    return s >= 0 ? 1.0 : -1.0;
}

//- A mass-fraction matrix, internal faces: gaussConvectionScheme::fvmDiv with
//  the scheme's weights (lower = -w*phi, upper = lower + phi) minus the
//  Laplacian's deltaCoeffs*(interpolate(DEff)*|Sf|), and the non-orthogonal
//  correction as the explicit e (owner +, neighbour -).
//  limited 0: upwind, w = pos0(phi).
//  limited 1: vanLeer, w = limiter*lambda + (1 - limiter)*pos0(phi)
//  (limitedSurfaceInterpolationScheme::weights), limiter = (r + |r|)/(1 + |r|)
//  with NVDTVD::r from fvc::grad(Yi) of the upwind cell (faceFlux > 0: the
//  owner) and d = C_N - C_P.
__global__ void kSpFaces
(
    const DMesh m, const int corrected, const int limited, const double* dC,
    const double* phi, const double* aD, const double* gY, const double* y,
    double* lower, double* upper, double* e
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    double wgt = ph >= 0 ? 1.0 : 0.0;
    if (limited)
    {
        const double gradf = y[n] - y[o];
        const double* gc = ph > 0 ? gY + 3*o : gY + 3*n;
        const double* d = dC + 3*f;
        const double gradcf = d[0]*gc[0] + d[1]*gc[1] + d[2]*gc[2];
        double r;
        if (fabs(gradcf) >= 1000*fabs(gradf))
        {
            r = 2*1000*spSign(gradcf)*spSign(gradf) - 1;
        }
        else
        {
            r = 2*(gradcf/gradf) - 1;
        }
        const double lim = (r + fabs(r))/(1 + fabs(r));
        wgt = lim*wf + (1.0 - lim)*wgt;
    }
    const double gf = wf*(aD[o] - aD[n]) + aD[n];
    const double gMagSf = gf*m.magSf[f];
    const double g = m.nodc[f]*gMagSf;
    const double lo = -wgt*ph;
    lower[f] = lo - g;
    upper[f] = (lo + ph) - g;
    double ef = 0;
    if (corrected)
    {
        double s = 0;
        for (int j = 0; j < 3; j++)
        {
            s += m.corr[3*f+j]*(wf*(gY[3*o+j] - gY[3*n+j]) + gY[3*n+j]);
        }
        ef = gMagSf*s;
    }
    e[f] = ef;
}

//- A mass-fraction matrix, cells: negSumDiag, the zeroGradient faces'
//  internalCoeffs (phi_b), fvm::ddt(rho, Yi) (Euler, or backward with two old
//  levels), no relaxation; writes one specie's slice of the Jacobi solve's
//  cell-ordered off-diagonals, diagonal, row sums and right-hand side
__global__ void kSpCells
(
    const DMesh m, const double rDeltaT, const DdtCoeffs dc, const double* phiB,
    const double* lower, const double* upper, const double* e,
    const double* rho, const double* rho0, const double* rho00,
    const double* y0, const double* y00,
    double* offC, double* diag, double* rowSum, double* B
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, S = 0, offSum = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        if (ee >= 0)
        {
            D0 -= lower[f];
            S += e[f];
            offC[q] = upper[f];
            offSum += upper[f];
        }
        else
        {
            D0 -= upper[f];
            S -= e[f];
            offC[q] = lower[f];
            offSum += lower[f];
        }
    }
    double icSum = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        icSum += phiB[m.cbFace[q]];
    }
    const double V = m.V[c];
    if (dc.cT00 != 0)
    {
        D0 += (dc.cT*rDeltaT)*rho[c]*V;
        S += rDeltaT*V*(dc.cT0*rho0[c]*y0[c] - dc.cT00*rho00[c]*y00[c]);
    }
    else
    {
        D0 += rDeltaT*rho[c]*V;
        S += rDeltaT*rho0[c]*y0[c]*V;
    }
    diag[c] = D0 + icSum;
    rowSum[c] = D0 + icSum + offSum;
    B[c] = S;
}

//- Species in one launch of kJacobiResN
#define GS_SP_CHUNK 4

//- One Jacobi sweep of nk (<= GS_SP_CHUNK) species k0 .. k0+nk-1 of nS, fused
//  with OpenFOAM's normalised residual of the input: kJacobiRes3 for any
//  number of components. x, xNew and b hold the species one after the other
//  (k*nC + c); the off-diagonals, diagonal and row sums of specie k start at
//  k*offStride and k*dStride (both 0: one matrix for every specie). Slots of
//  acc, 3 per specie per sweep i: acc[3 nS i + 3k] |b - Ax|, + 1 the
//  normalisation, + 2 sum(x); the output's sum goes to sweep i+1's slot.
//  Each specie stops at its own sweep, on the device (JStop).
__global__ void kJacobiResN
(
    const DMesh m, const int nS, const int k0, const int nk,
    const double* offC, const size_t offStride,
    const double* diag, const double* rowSum, const size_t dStride,
    const double* xPrev, const double* x, double* xNew, const double* b, double* acc,
    int i, const JStop js, const JRing jr
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (jr.ctl)
    {
        i = int(jr.ctl[0]);
        xPrev = jr.r[(i + 2) % 3];
        x = jr.r[i % 3];
        xNew = jr.r[(i + 1) % 3];
    }
    int mode[GS_SP_CHUNK];
    double mean[GS_SP_CHUNK];
    jStopBlock<GS_SP_CHUNK>(js, acc, 3*nS, k0, nk, i, m.nC, mode, mean);
    bool idle = true;
    for (int j = 0; j < nk; j++)
    {
        idle = idle && mode[j] == 2;
    }
    if (idle) return;
    if (c == 0)
    {
        for (int j = 0; j < nk; j++)
        {
            if (mode[j] == 1) js.state[k0 + j] = i;
            if (mode[j] == 3) js.state[k0 + j] = -i;
        }
    }
    double v[3*GS_SP_CHUNK];
    for (int j = 0; j < 3*GS_SP_CHUNK; j++) v[j] = 0;
    const size_t nC = m.nC;
    if (c < m.nC)
    {
        double off[GS_SP_CHUNK];
        for (int j = 0; j < GS_SP_CHUNK; j++) off[j] = 0;
        for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
        {
            const int nb = m.cfNbr[q];
            for (int j = 0; j < nk; j++)
            {
                const size_t k = k0 + j;
                off[j] += offC[k*offStride + q]*x[k*nC + nb];
            }
        }
        for (int j = 0; j < nk; j++)
        {
            const size_t k = k0 + j;
            if (mode[j] != 0)
            {
                xNew[k*nC + c] = mode[j] == 1 ? xPrev[k*nC + c] : x[k*nC + c];
                continue;
            }
            const double d = diag[k*dStride + c];
            const double rs = rowSum[k*dStride + c];
            const double bk = b[k*nC + c];
            const double xRef = mean[j];
            const double Ax = d*x[k*nC + c] + off[j];
            const double sA = rs*xRef;
            v[3*j] = fabs(bk - Ax);
            v[3*j + 1] = fabs(Ax - sA) + fabs(bk - sA);
            const double xn = (bk - off[j])/d;
            xNew[k*nC + c] = xn;
            v[3*j + 2] = xn;
        }
    }
    int idx[3*GS_SP_CHUNK];
    for (int j = 0; j < GS_SP_CHUNK; j++)
    {
        // unused slots add zero to the first specie's
        const int k = k0 + (j < nk ? j : 0);
        idx[3*j] = 3*nS*i + 3*k;
        idx[3*j + 1] = 3*nS*i + 3*k + 1;
        idx[3*j + 2] = 3*nS*(i + 1) + 3*k + 2;
    }
    blockAddN<3*GS_SP_CHUNK>(v, acc, idx);
}

//- A zeroGradient specie on the boundary: the cell's value
__global__ void kSpEvalB(const DMesh m, const double* y, double* yb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    yb[b] = y[m.bCell[b]];
}

//- multicomponentThermo::normaliseY, cells or boundary faces: every solved
//  specie max(Yi, 0), Yt their sum in specie order, the default specie
//  max(1 - Yt, 0)
__global__ void kSpNormalise(const int n, const int N, const int def, double* Y)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const size_t st = n;
    double Yt = 0;
    for (int i = 0; i < N; i++)
    {
        if (i == def) continue;
        const double y = Y[i*st + c];
        const double yc = y > 0 ? y : 0.0;
        Y[i*st + c] = yc;
        Yt += yc;
    }
    const double yd = 1.0 - Yt;
    Y[def*st + c] = yd > 0 ? yd : 0.0;
}

namespace gsg { struct State; }

namespace gss
{

//- The species state of a gsf::State (gsSpeciesInit)
struct State
{
    gsSpeciesControls c;
    SpMix mix;
    int N = 0, def = 0;
    int nS = 0;                   // solved species (every one but the default)
    std::vector<int> specie;      // solved k -> specie
    std::vector<int> limiter;     // per specie
    bool shared = true;           // no limiter: one matrix for every specie
    // Y[i*nC + c], Yb[i*nB + b], the old levels of the cells
    double *Y, *Yb, *Y0, *Y00 = nullptr;
    double *dC;                   // C_N - C_P per internal face
    double *gY;                   // fvc::grad(Yi), one specie at a time
    // the solved species' matrices (nS, or one) and right-hand sides (nS)
    double *offC, *diag, *rowSum, *B;
    size_t offStride = 0, dStride = 0;
    std::vector<double*> ring;    // the Jacobi iterates (JStop), nS*nC each
    double* acc;
    std::vector<double> accHost;
    std::vector<int> prevIters;
    std::vector<double> rInit, rFinal;
    std::vector<int> iters;
    //- the ideal-gas path (gsGasInit), NULL for the rhoConst mixture
    gsg::State* gas = nullptr;
    double YTolerance = 0, YRelTol = 0;
    int YMaxIter = 0;
};

} // namespace gss
