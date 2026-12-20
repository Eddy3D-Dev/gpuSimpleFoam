/*---------------------------------------------------------------------------*\
  gsVoFFlow.cuh - part of gpuSimple.cu, included once by it after gsVoF.cuh.
  The coupled two-phase flow of OpenFOAM 14's incompressibleVoF on the GPU:
  after the phase fraction, the mixture (rho, nu), the mass flux rhoPhi and
  the interface curvature; the momentum matrix fvm::ddt(rho, U) +
  fvm::div(rhoPhi, U) + divDevTau(rho, U) (momentumPredictor no); then the
  PISO correctors of twoPhaseSolver::incompressiblePressureCorrector with
  the surface-tension and buoyancy flux phig.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#pragma once

namespace gsv
{

//- incompressibleTwoPhaseVoFMixture::correct: rho, nu (constant phase
//  viscosities) and the momentum diffusivity rho*nu, cells or boundary faces
__global__ void kVMixture
(
    const int n, const double* a, const double rho1, const double rho2,
    const double nu1, const double nu2, double* rho, double* nu, double* muEff
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double a1 = a[i];
    const double a2 = 1.0 - a1;
    const double r = a1*rho1 + a2*rho2;
    const double la = fmin(fmax(a1, 0.0), 1.0);
    const double nm = (la*rho1*nu1 + (1.0 - la)*rho2*nu2)/(la*rho1 + (1.0 - la)*rho2);
    rho[i] = r;
    nu[i] = nm;
    muEff[i] = r*nm;
}

//- rhoPhi = alphaPhi1 rho1 + alphaPhi2 rho2, alphaPhi2 = phi - alphaPhi1
__global__ void kVRhoPhi
(
    const int n, const double* aPhi, const double* phi, const double rho1,
    const double rho2, double* rhoPhi
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    rhoPhi[i] = aPhi[i]*rho1 + (phi[i] - aPhi[i])*rho2;
}

//- K = -fvc::div(nHatf); sigmaK = sigma K
__global__ void kVCurv(const DMesh m, const double* nHatf, const double sigma, double* sigmaK)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double K = -surfInt(m, c, nHatf);
    sigmaK[c] = sigma*K;
}

__device__ inline double lin(const double w, const double P, const double N)
{
    return w*(P - N) + N;
}

//- Internal faces of the pressure corrector: phiHbyA = flux(HbyA) +
//  interpolate(rho rAU) ddtCorr(U, phi) + phig, phig = (interpolate(sigmaK)
//  snGrad(alpha) - ghf snGrad(rho)) rAUf |Sf|, and the Laplacian's
//  coefficient rAUf |Sf| deltaCoeffs
__global__ void kVPFaces
(
    const DMesh m, const double rDeltaT, const double* HbyA, const double* rAU,
    const double* rho, const double* U0, const double* phi0, const double* a,
    const double* sigmaK, const double* ghf, double* phiHbyA, double* gP,
    double* rAUf, double* phig
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double w = m.w[f];
    const double* S = m.Sf + 3*f;
    const double s =
        S[0]*lin(w, HbyA[3*o], HbyA[3*n])
      + S[1]*lin(w, HbyA[3*o+1], HbyA[3*n+1])
      + S[2]*lin(w, HbyA[3*o+2], HbyA[3*n+2]);
    const double ra = lin(w, rAU[o], rAU[n]);
    const double rra = lin(w, rho[o]*rAU[o], rho[n]*rAU[n]);
    const double sU0 =
        S[0]*lin(w, U0[3*o], U0[3*n])
      + S[1]*lin(w, U0[3*o+1], U0[3*n+1])
      + S[2]*lin(w, U0[3*o+2], U0[3*n+2]);
    const double phiCorr = phi0[f] - sU0;
    // small is OpenFOAM's: the machine epsilon (doubleScalarSmall)
    const double coeff =
        1.0 - fmin(fabs(phiCorr)/(fabs(phi0[f]) + 2.220446049250313e-16), 1.0);
    const double ddtCorr = coeff*rDeltaT*phiCorr;
    const double dc = m.nodc[f];
    const double snA = dc*(a[n] - a[o]);
    const double snR = dc*(rho[n] - rho[o]);
    const double sK = lin(w, sigmaK[o], sigmaK[n]);
    const double pg = (sK*snA - ghf[f]*snR)*ra*m.magSf[f];
    phiHbyA[f] = (s + rra*ddtCorr) + pg;
    gP[f] = ra*m.magSf[f]*dc;
    rAUf[f] = ra;
    phig[f] = pg;
}

//- Boundary faces: fixedFluxPressure (constrainPressure) or
//  prghTotalPressure (p0 - 0.5 neg(phi) rho |U|^2 - rho ((g & Cf) - ghRef),
//  set as the equation is assembled); constrainHbyA: U's value where U is
//  not assignable
__global__ void kVPBFaces
(
    const DMesh m, const double* HbyA, const double* Ub, const double* rAU,
    const double* sn, const double* rho, const double* rhob, const double* sigmaK,
    const double* ghfB, const double* phiB, const double* p0B, const double* ghPB,
    double* pb, double* phiHbyAB, double* pic, double* pbc, double* rAUfB,
    double* phigB, double* pGradB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    const double* S = m.bSf + 3*b;
    // pressureInletOutletVelocity is assignable: HbyA's own (the cell's) value
    const double* hu = m.bUType[b] == GS_FIXED_VALUE ? Ub + 3*b : HbyA + 3*c;
    const double sH = S[0]*hu[0] + S[1]*hu[1] + S[2]*hu[2];
    const double ra = rAU[c];
    const double snR = m.bDelta[b]*(rhob[b] - rho[c]);
    const double pg = (sigmaK[c]*sn[b] - ghfB[b]*snR)*ra*m.bMagSf[b];
    const double ph = sH + pg;
    phiHbyAB[b] = ph;
    rAUfB[b] = ra;
    phigB[b] = pg;
    const double* ub = Ub + 3*b;
    if (m.bPType[b] == GS_FIXED_VALUE)
    {
        const double ng = phiB[b] < 0 ? 1.0 : 0.0;
        const double mU = ub[0]*ub[0] + ub[1]*ub[1] + ub[2]*ub[2];
        const double K0mKp = 0.5*ng*0.0 - 0.5*ng*mU;
        const double pt = p0B[b] + rhob[b]*K0mKp;
        const double v = pt - rhob[b]*ghPB[b];
        pb[b] = v;
        const double gm = ra*m.bMagSf[b];
        pic[b] = gm*(-m.bDelta[b]);
        pbc[b] = -gm*(m.bDelta[b]*v);
        pGradB[b] = 0;
        return;
    }
    const double sU = S[0]*ub[0] + S[1]*ub[1] + S[2]*ub[2];
    const double grad = (ph - sU)/(m.bMagSf[b]*ra);
    pGradB[b] = grad;
    pic[b] = 0;
    pbc[b] = -(ra*m.bMagSf[b])*grad;
}

//- surfaceSum(sqr(Sf)/magSf) of cell c (row-major)
__device__ inline void reconTensor(const DMesh& m, const int c, double* T)
{
    for (int k = 0; k < 9; k++) T[k] = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        const double* sf = m.Sf + 3*f;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) T[3*i+j] += (sf[i]*sf[j])/m.magSf[f];
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double* sf = m.bSf + 3*b;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) T[3*i+j] += (sf[i]*sf[j])/m.bMagSf[b];
    }
}

__global__ void kVTensor0(const DMesh m, double* T)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) reconTensor(m, 0, T);
}

//- fvc::reconstruct((phig + p_rghEqn.flux())/rAUf); rm: the directions
//  inv(tensorField) adds and removes (a 2D or 1D mesh, from cell 0's tensor)
__global__ void kVReconstruct
(
    const DMesh m, const double* p, const double* g, const double* rAUf,
    const double* phig, const double* pic, const double* pbc, const double* rAUfB,
    const double* phigB, const int rm0, const int rm1, const int rm2, double* R
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double T[9];
    reconTensor(m, c, T);
    double v[3] = {0, 0, 0};
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        const double flux = -(g[f]*(p[m.nei[f]] - p[m.own[f]]));
        const double ff = (phig[f] + flux)/rAUf[f];
        const double* sf = m.Sf + 3*f;
        const double ms = m.magSf[f];
        for (int i = 0; i < 3; i++) v[i] += (sf[i]/ms)*ff;
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double flux = -(pic[b]*p[c] - pbc[b]);
        const double ff = (phigB[b] + flux)/rAUfB[b];
        const double* sf = m.bSf + 3*b;
        const double ms = m.bMagSf[b];
        for (int i = 0; i < 3; i++) v[i] += (sf[i]/ms)*ff;
    }
    if (rm0) T[0] += 1;
    if (rm1) T[4] += 1;
    if (rm2) T[8] += 1;
    double r[9];
    fluidInv3(T, r);
    if (rm0) r[0] -= 1;
    if (rm1) r[4] -= 1;
    if (rm2) r[8] -= 1;
    for (int i = 0; i < 3; i++)
    {
        R[3*c+i] = r[3*i]*v[0] + r[3*i+1]*v[1] + r[3*i+2]*v[2];
    }
}

//- p = p_rgh + rho gh
__global__ void kVPTotal(const int n, const double* prgh, const double* rho, const double* gh, double* p)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) p[i] = prgh[i] + rho[i]*gh[i];
}

//- p += d; p_rgh = p - rho gh
__global__ void kVPShift
(
    const int n, const double d, const double* rho, const double* gh, double* p, double* prgh
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = p[i] + d;
    prgh[i] = p[i] - rho[i]*gh[i];
}

//- U's boundary: pressureInletOutletVelocity (no tangential velocity) is
//  directionMixed with valueFraction neg(phi) (I - n n), refValue 0
__device__ inline void piovFraction(const double* n, const double ph, double* vf)
{
    const double ng = ph < 0 ? 1.0 : 0.0;
    // symmTensor I - sqr(n), times neg(phi): xx xy xz yy yz zz
    vf[0] = ng*(1.0 - n[0]*n[0]); vf[1] = ng*(0.0 - n[0]*n[1]); vf[2] = ng*(0.0 - n[0]*n[2]);
    vf[3] = ng*(1.0 - n[1]*n[1]); vf[4] = ng*(0.0 - n[1]*n[2]); vf[5] = ng*(1.0 - n[2]*n[2]);
}

//- transform(I - vf, U): (I - vf) & U
__device__ inline void piovValue(const double* vf, const double* u, double* out)
{
    const double t[9] =
    {
        1.0 - vf[0], 0.0 - vf[1], 0.0 - vf[2],
        0.0 - vf[1], 1.0 - vf[3], 0.0 - vf[4],
        0.0 - vf[2], 0.0 - vf[4], 1.0 - vf[5]
    };
    for (int i = 0; i < 3; i++) out[i] = t[3*i]*u[0] + t[3*i+1]*u[1] + t[3*i+2]*u[2];
}

//- The momentum matrix's boundary coefficients (kUBFaces with
//  pressureInletOutletVelocity, whose valueFraction follows the volumetric
//  flux phiB; the convective flux is rhoPhi)
__global__ void kVUBFaces
(
    const DMesh m, const double* rhoPhiB, const double* phiB, const double* U,
    const double* Ub, const double* Gb, UCoeffs u
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double ph = rhoPhiB[b];
    const double gam = u.nuB[b]*m.bMagSf[b];
    const double dc = m.bDelta[b];
    const double* ub = Ub + 3*b;
    double vic[3], vbc[3], gic[3], gbc[3];
    const int t = m.bUType[b];
    if (t == GS_FIXED_VALUE)
    {
        for (int j = 0; j < 3; j++)
        {
            vic[j] = 0; vbc[j] = ub[j]; gic[j] = -dc; gbc[j] = dc*ub[j];
        }
    }
    else if (t == GS_VOF_PIOV)
    {
        // transformFvPatchField: diag = sqrt(|vf_ii|); vic = 1 - diag,
        // vbc = Ub - vic Uc, gic = -dc diag, gbc = snGrad() - gic Uc
        const int c = m.bCell[b];
        const double* uc = U + 3*c;
        double n[3], vf[6], val[3];
        for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
        piovFraction(n, phiB[b], vf);
        piovValue(vf, uc, val);
        const double dg[3] = {sqrt(fabs(vf[0])), sqrt(fabs(vf[3])), sqrt(fabs(vf[5]))};
        for (int j = 0; j < 3; j++)
        {
            vic[j] = 1.0 - dg[j];
            vbc[j] = ub[j] - vic[j]*uc[j];
            gic[j] = -dc*dg[j];
            const double sn = ((0.0 + val[j]) - uc[j])*dc;
            gbc[j] = sn - gic[j]*uc[j];
        }
    }
    else
    {
        for (int j = 0; j < 3; j++) { vic[j] = 1; vbc[j] = 0; gic[j] = 0; gbc[j] = 0; }
    }
    double sd[3];
    sDotDev2T(m.bSf + 3*b, Gb + 9*b, sd);
    for (int j = 0; j < 3; j++)
    {
        u.ic[3*b+j] = ph*vic[j] - gam*gic[j];
        u.bc[3*b+j] = -ph*vbc[j] + gam*gbc[j];
        u.eb[3*b+j] = u.nuB[b]*sd[j];
    }
}

//- U.correctBoundaryConditions()
__global__ void kVEvalU(const DMesh m, const double* phiB, const double* U, double* Ub)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = m.bUType[b];
    const double* uc = U + 3*m.bCell[b];
    if (t == GS_VOF_PIOV)
    {
        double n[3], vf[6], val[3];
        for (int i = 0; i < 3; i++) n[i] = m.bSf[3*b+i]/m.bMagSf[b];
        piovFraction(n, phiB[b], vf);
        piovValue(vf, uc, val);
        for (int j = 0; j < 3; j++) Ub[3*b+j] = 0.0 + val[j];
    }
    else if (t != GS_FIXED_VALUE)
    {
        for (int j = 0; j < 3; j++) Ub[3*b+j] = uc[j];
    }
}

//- p_rgh's boundary values after the solve: fixedFluxPressure from its
//  gradient; prghTotalPressure keeps the value its assembly set
__global__ void kVPEval(const DMesh m, const double* p, const double* pGradB, double* pb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (m.bPType[b] != GS_FIXED_VALUE) pb[b] = p[m.bCell[b]] + pGradB[b]/m.bDelta[b];
}

//- UEqn.relax(alpha) on the assembled matrix (fvMatrix::relax): with
//  alpha 1 it still changes rows whose boundary coefficients differ by
//  component (pressureInletOutletVelocity)
__global__ void kVRelax(const DMesh m, const double alpha, const double* U, UCoeffs u)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double sumOff = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        sumOff += e >= 0 ? fabs(u.upper[e]) : fabs(u.lower[~e]);
    }
    double icK[3] = {0, 0, 0}, icMax = 0, icMin = 0, icAv = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double i0 = u.ic[3*b], i1 = u.ic[3*b+1], i2 = u.ic[3*b+2];
        icK[0] += i0; icK[1] += i1; icK[2] += i2;
        icMax += fmax(fabs(i0), fmax(fabs(i1), fabs(i2)));
        icMin += fmin(i0, fmin(i1, i2));
        icAv += (i0 + i1 + i2)/3.0;
    }
    const double D0 = u.D[c];
    double D = D0 + icMax;
    D = fmax(fabs(D), sumOff);
    D /= alpha;
    D -= icMin;
    for (int j = 0; j < 3; j++)
    {
        u.B[3*c+j] += (D - D0)*U[3*c+j];
        u.Dk[3*c+j] = D + icK[j];
    }
    u.D[c] = D;
    u.DA[c] = D + icAv;
    u.rAU[c] = m.V[c]/u.DA[c];
}

struct Flow
{
    gsVoFFlowControls c;
    double *rho, *rhob, *rho0, *nu, *nub, *rhoPhi, *sigmaK;
    double *U0, *phi0, *gh, *ghB, *ghf, *ghfB, *p0B, *ghPB;
    double *p, *pb, *rAUf, *phig, *rAUfB, *phigB, *pGradB, *R;
    int rm[3] = {0, 0, 0};    // inv(tensorField)'s added directions
    bool stepped = false;
};

} // namespace gsv

extern "C"
{

int gsVoFFlowInit
(
    gsVoF vp, const gsVoFFlowControls* c, const double* gh, const double* ghB,
    const double* ghf, const double* prghB, const double* p0B, const double* ghPB
)
{
    try
    {
        gsv::Impl& v = *vp;
        gsSolverImpl& s = *v.s;
        const DMesh& m = s.m;
        if (v.flow)
        {
            throw std::string("gsVoFFlowInit called twice");
        }
        gsv::Flow* fl = new gsv::Flow();
        v.flow = fl;
        fl->c = *c;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        fl->rho = alloc(nC); fl->rhob = alloc(nB); fl->rho0 = alloc(nC);
        fl->nu = alloc(nC); fl->nub = alloc(nB);
        fl->rhoPhi = alloc(nF + nB); fl->sigmaK = alloc(nC);
        fl->U0 = alloc(3*nC); fl->phi0 = alloc(nF);
        fl->gh = s.track(dcopy(gh, nC)); fl->ghB = s.track(dcopy(ghB, nB));
        fl->ghf = s.track(dcopy(ghf, nF)); fl->ghfB = s.track(dcopy(ghf + nF, nB));
        fl->p0B = s.track(dcopy(p0B, nB)); fl->ghPB = s.track(dcopy(ghPB, nB));
        fl->p = alloc(nC); fl->pb = alloc(nB);
        fl->rAUf = alloc(nF); fl->phig = alloc(nF);
        fl->rAUfB = alloc(nB); fl->phigB = alloc(nB); fl->pGradB = alloc(nB);
        fl->R = alloc(3*nC);
        GS_CUDA(cudaMemcpy(s.pb, prghB, nB*sizeof(double), cudaMemcpyHostToDevice));
        {
            // inv(tensorField): a direction whose diagonal is negligible in
            // the first cell's tensor is added before and removed after
            gsv::kVTensor0<<<1, 1>>>(m, fl->R);
            double T0[9];
            GS_CUDA(cudaMemcpy(T0, fl->R, 9*sizeof(double), cudaMemcpyDeviceToHost));
            double scale = 0;
            for (int k = 0; k < 9; k++) scale += T0[k]*T0[k];
            for (int d = 0; d < 3; d++) fl->rm[d] = (T0[4*d]*T0[4*d])/scale < 2.220446049250313e-16 ? 1 : 0;   // small
        }
        // the mixture as the module's constructor left it
        using namespace gsv;
        const gsVoFFlowControls& fc = fl->c;
        kVMixture<<<blocks(m.nC), TPB>>>(m.nC, v.a, fc.rho1, fc.rho2, fc.nu1, fc.nu2, fl->rho, fl->nu, s.u.nuC);
        kVMixture<<<blocks(m.nB), TPB>>>(m.nB, v.ab, fc.rho1, fc.rho2, fc.nu1, fc.nu2, fl->rhob, fl->nub, s.u.nuB);
        kVPTotal<<<blocks(m.nC), TPB>>>(m.nC, s.p, fl->rho, fl->gh, fl->p);
        kVPTotal<<<blocks(m.nB), TPB>>>(m.nB, s.pb, fl->rhob, fl->ghB, fl->pb);
        s.sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsVoFStep(gsVoF vp, const double dt, gsVoFReport* rep, gsVoFFlowReport* frep)
{
    try
    {
        gsv::Impl& v = *vp;
        gsSolverImpl& s = *v.s;
        const DMesh& m = s.m;
        if (!v.flow)
        {
            throw std::string("gsVoFStep before gsVoFFlowInit");
        }
        gsv::Flow& fl = *v.flow;
        const gsVoFFlowControls& fc = fl.c;
        using namespace gsv;
        const double rDeltaT = 1.0/dt;
        const size_t dC = size_t(m.nC)*sizeof(double);
        const int nFB = m.nF + m.nB;
        std::memset(frep, 0, sizeof(gsVoFFlowReport));

        // the old time level
        GS_CUDA(cudaMemcpyAsync(fl.U0, s.U, 3*dC, cudaMemcpyDeviceToDevice));
        if (m.nF) GS_CUDA(cudaMemcpyAsync(fl.phi0, s.phi, m.nF*sizeof(double), cudaMemcpyDeviceToDevice));
        if (fl.stepped) GS_CUDA(cudaMemcpyAsync(fl.rho0, fl.rho, dC, cudaMemcpyDeviceToDevice));

        // prePredictor: the phase fraction, the mixture, rhoPhi
        if (gsVoFAlphaStep(vp, dt, rep))
        {
            return 1;
        }
        kVMixture<<<blocks(m.nC), TPB>>>(m.nC, v.a, fc.rho1, fc.rho2, fc.nu1, fc.nu2, fl.rho, fl.nu, s.u.nuC);
        kVMixture<<<blocks(m.nB), TPB>>>(m.nB, v.ab, fc.rho1, fc.rho2, fc.nu1, fc.nu2, fl.rhob, fl.nub, s.u.nuB);
        if (!fl.stepped)
        {
            // rho's old time level is made when fvm::ddt(rho, U) first asks
            // for it, after the mixture has been corrected
            GS_CUDA(cudaMemcpyAsync(fl.rho0, fl.rho, dC, cudaMemcpyDeviceToDevice));
        }
        kVRhoPhi<<<blocks(nFB), TPB>>>(nFB, v.aPhi, v.phi, fc.rho1, fc.rho2, fl.rhoPhi);
        kVCurv<<<blocks(m.nC), TPB>>>(m, v.nHatf, fc.sigma, fl.sigmaK);

        // the momentum matrix (momentumPredictor no: not solved)
        const gsControls& ctl = s.ctl;
        // U's boundary as the matrix's updateCoeffs evaluates it
        kVEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub);
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, fl.rhoPhi, s.G, s.U, s.u);
        kVUBFaces<<<blocks(m.nB), TPB>>>(m, fl.rhoPhi + m.nF, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, fl.rhoPhi, fl.rhoPhi + m.nF, s.U, s.u);
        kFluidDdtU<<<blocks(m.nC), TPB>>>(m, rDeltaT, fl.rho, fl.rho0, fl.U0, s.u);
        if (fl.c.UEqnRelax > 0)
        {
            kVRelax<<<blocks(m.nC), TPB>>>(m, fl.c.UEqnRelax, s.U, s.u);
        }

        // the PISO correctors
        double tSolve = 0, tSetup = 0;
        const int nCorr = std::max(1, std::min(fc.nCorr, 8));
        for (int corr = 0; corr < nCorr; corr++)
        {
            const bool finalCorr = corr == nCorr - 1;
            kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
            kVPFaces<<<blocks(m.nF), TPB>>>
            (
                m, rDeltaT, s.HbyA, s.u.rAU, fl.rho, fl.U0, fl.phi0, v.a, fl.sigmaK,
                fl.ghf, s.phiHbyA, s.gP, fl.rAUf, fl.phig
            );
            kVPBFaces<<<blocks(m.nB), TPB>>>
            (
                m, s.HbyA, s.Ub, s.u.rAU, v.sn, fl.rho, fl.rhob, fl.sigmaK, fl.ghfB,
                s.phiB, fl.p0B, fl.ghPB, s.pb, s.phiHbyAB, s.pic, s.pbc, fl.rAUfB,
                fl.phigB, fl.pGradB
            );
            kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);
            gsControls pc = ctl;
            if (ctl.pRefCell >= 0)
            {
                // setReference(refCell, getRefCellValue(p_rgh, refCell))
                GS_CUDA(cudaMemcpy(&pc.pRefValue, s.p + ctl.pRefCell, sizeof(double), cudaMemcpyDeviceToHost));
            }
            kPCells<<<blocks(m.nC), TPB>>>
            (
                m, pc, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, 0, s.pic, s.pbc,
                s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos
            );
            s.check();
            const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
            double r = r0;
            int its = 0;
            gsReport prep;
            std::memset(&prep, 0, sizeof(prep));
            gsPressureSolve
            (
                s, &prep, r0,
                finalCorr ? fc.pTolFinal : ctl.pTolerance,
                finalCorr ? fc.pRelTolFinal : ctl.pRelTol,
                finalCorr ? fc.pMaxIterFinal : ctl.pMaxIter,
                r, its, tSolve, tSetup
            );
            frep->pInitial[corr] = r0;
            frep->pFinal[corr] = r;
            frep->pIters[corr] = its;
            kVPEval<<<blocks(m.nB), TPB>>>(m, s.p, fl.pGradB, s.pb);
            kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, 0, s.p, s.phi);
            kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
            kVReconstruct<<<blocks(m.nC), TPB>>>
            (
                m, s.p, s.gP, fl.rAUf, fl.phig, s.pic, s.pbc, fl.rAUfB, fl.phigB,
                fl.rm[0], fl.rm[1], fl.rm[2], fl.R
            );
            kFluidUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, fl.R, s.U);
            kVEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub);
            // p = p_rgh + rho gh, at the reference level
            kVPTotal<<<blocks(m.nC), TPB>>>(m.nC, s.p, fl.rho, fl.gh, fl.p);
            kVPTotal<<<blocks(m.nB), TPB>>>(m.nB, s.pb, fl.rhob, fl.ghB, fl.pb);
            if (ctl.pRefCell >= 0)
            {
                double pr = 0;
                GS_CUDA(cudaMemcpy(&pr, fl.p + ctl.pRefCell, sizeof(double), cudaMemcpyDeviceToHost));
                const double d = fc.pRefValue - pr;
                kVPShift<<<blocks(m.nC), TPB>>>(m.nC, d, fl.rho, fl.gh, fl.p, s.p);
                kVPShift<<<blocks(m.nB), TPB>>>(m.nB, d, fl.rhob, fl.ghB, fl.pb, s.pb);
            }
        }
        // the new flux for the next phase-fraction step
        if (m.nF) GS_CUDA(cudaMemcpyAsync(v.phi, s.phi, m.nF*sizeof(double), cudaMemcpyDeviceToDevice));
        if (m.nB) GS_CUDA(cudaMemcpyAsync(v.phi + m.nF, s.phiB, m.nB*sizeof(double), cudaMemcpyDeviceToDevice));
        fl.stepped = true;
        s.check();
        frep->tPSolve = tSolve;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsVoFGetFlow
(
    gsVoF vp, double* U, double* Ub, double* prgh, double* prghB, double* phi,
    double* p, double* pb, double* rho, double* rhob
)
{
    try
    {
        gsv::Impl& v = *vp;
        gsSolverImpl& s = *v.s;
        const DMesh& m = s.m;
        if (!v.flow)
        {
            throw std::string("gsVoFGetFlow before gsVoFFlowInit");
        }
        gsv::Flow& fl = *v.flow;
        s.sync();
        const size_t dC = size_t(m.nC)*sizeof(double), dB = size_t(m.nB)*sizeof(double);
        GS_CUDA(cudaMemcpy(U, s.U, 3*dC, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(Ub, s.Ub, 3*dB, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(prgh, s.p, dC, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(prghB, s.pb, dB, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(phi, s.phi, size_t(m.nF)*sizeof(double), cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(phi + m.nF, s.phiB, dB, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(p, fl.p, dC, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(pb, fl.pb, dB, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(rho, fl.rho, dC, cudaMemcpyDeviceToHost));
        GS_CUDA(cudaMemcpy(rhob, fl.rhob, dB, cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

} // extern "C"

namespace
{
void gsVoFFlowFree(gsv::Flow* f)
{
    delete f;
}
} // anonymous namespace
