/*---------------------------------------------------------------------------*\
  gsAdjoint.cuh - part of gpuSimple.cu, included once by it (one translation
  unit), after gsSolverImpl and the flow solves.  The adjoint pass of
  OpenFOAM 14's legacy adjointShapeOptimisationFoam (the continuous adjoint
  of Othmer, de Villiers and Weller, AIAA-2007-3947, for the total-pressure
  loss).  One iteration (gsAdjointStep) is, in the reference solver's order:

      alpha += relax (min(max(alpha + lambda (Ua & U), 0), alphaMax) - alpha)
      the primal SIMPLE pass (gsIterate), with Sp(alpha, U) in UEqn
      UaEqn:  div(-phi, Ua) - (grad(Ua) & U) + divDevSigma(Ua)
              + Sp(alpha, Ua) == -grad(pa)
      paEqn:  laplacian(rAUa, pa) == div(phiHbyAa),  phia = phiHbyAa - flux
      pa.relax();  Ua = HbyAa - rAUa grad(pa)
      turbulence->correct()

  with the outlet conditions adjointOutletVelocity and adjointOutletPressure.
  Laminar or RAS: the turbulence is the primal's (gsSolverImpl's own
  correction) and frozen for the adjoint, which reads nuEff as the last
  iteration's correction left it; that is why the correction comes after the
  adjoint pass and not at the end of gsIterate.

  The pass is the primal's structure, so it runs the primal's kernels on the
  primal's work arrays (the momentum coefficients, gradients, H/A, the
  pressure matrix): kUFaces/kUBFaces/kUCells with the flux negated,
  kPFaces/kPBFaces/kPCells, the Jacobi solve and the pressure solve.  Only
  the transpose-convection source, the two outlet conditions and pa's
  boundary relaxation are new.  Ua, pa and phia, and the pressure solver's
  state for pa (its own AMG hierarchy), are the adjoint's own.

  Where the boundary values are read matters, since both outlet conditions
  change them in updateCoeffs():
    - grad(Ua) of the transpose convection is taken before UaEqn is built, so
      with Ua's outlet value as the last pass left it;
    - building UaEqn updates that value (from phia of the last pass and the
      new U), and the stress term's grad(Ua) and HbyAa's flux read the new one;
    - grad(pa) of the predictor reads pa's outlet value as pa.relax() left it
      (the field relaxation applies to the boundary too);
    - building paEqn updates it (from the old phia, the new phi and U, and
      Ua's outlet value);
    - Ua.correctBoundaryConditions() at the end updates Ua's outlet value
      again, from the new phia.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#pragma once

namespace gsadj
{

//- x = -y
__global__ void kNegate(const int n, const double* y, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = -y[i];
}

//- x += y
__global__ void kAdd(const int n, const double* y, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += y[i];
}

//- The transpose convection as a source of UaEqn: V (grad(Ua) & U), the
//  tensor row-major (G_ij = d_i Ua_j), so component i is sum_j G_ij U_j;
//  zero in the cells of the inlet patch (zeroCells(.., inletCells))
__global__ void kTransposeConvection
(
    const DMesh m, const int* zeroCell, const double* G, const double* U, double* atc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double V = zeroCell[c] ? 0.0 : m.V[c];
    for (int i = 0; i < 3; i++)
    {
        double s = 0;
        for (int j = 0; j < 3; j++) s += G[9*c+3*i+j]*U[3*c+j];
        atc[3*c+i] = V*s;
    }
}

//- The porosity update, cells:
//      alpha += relax (min(max(alpha + lambda (Ua & U), 0), alphaMax) - alpha)
//  then zeroCells(alpha, inletCells)
__global__ void kPorosity
(
    const DMesh m, const int* zeroCell, const double lambda, const double alphaMax,
    const double relax, const double* Ua, const double* U, double* alpha
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double UaU = Ua[3*c]*U[3*c] + Ua[3*c+1]*U[3*c+1] + Ua[3*c+2]*U[3*c+2];
    const double a = alpha[c];
    const double target = fmin(fmax(a + lambda*UaU, 0.0), alphaMax);
    alpha[c] = zeroCell[c] ? 0.0 : a + relax*(target - a);
}

//- The same on the boundary faces, from the fields' boundary values (the
//  field operation covers the patches too; nothing reads them but a write)
__global__ void kPorosityB
(
    const int nB, const double lambda, const double alphaMax, const double relax,
    const double* Uab, const double* Ub, double* alphaB
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    const double UaU = Uab[3*b]*Ub[3*b] + Uab[3*b+1]*Ub[3*b+1] + Uab[3*b+2]*Ub[3*b+2];
    const double a = alphaB[b];
    const double target = fmin(fmax(a + lambda*UaU, 0.0), alphaMax);
    alphaB[b] = a + relax*(target - a);
}

//- adjointOutletVelocity::updateCoeffs():
//      Un = |n & Up|,  UtHat = (Up - n Un)/(Un + small)
//      Ua = phia Sf/|Sf|^2 + UtHat
//  Up the primal velocity on the face, small OpenFOAM's (1e-15)
__global__ void kOutletUa
(
    const DMesh m, const int* outlet, const double* phiaB, const double* Ub, double* Uab
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || !outlet[b]) return;
    const double magSf = m.bMagSf[b];
    const double* Sf = m.bSf + 3*b;
    const double* Up = Ub + 3*b;
    double n[3];
    for (int j = 0; j < 3; j++) n[j] = Sf[j]/magSf;
    const double Un = fabs(n[0]*Up[0] + n[1]*Up[1] + n[2]*Up[2]);
    for (int j = 0; j < 3; j++)
    {
        Uab[3*b+j] = phiaB[b]*Sf[j]/(magSf*magSf) + (Up[j] - n[j]*Un)/(Un + 1e-15);
    }
}

//- adjointOutletPressure::updateCoeffs():
//      pa = (phia/|Sf| - 1) phi/|Sf| + (Up & Uap)
__global__ void kOutletPa
(
    const DMesh m, const int* outlet, const double* phiaB, const double* phiB,
    const double* Ub, const double* Uab, double* pab
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB || !outlet[b]) return;
    const double magSf = m.bMagSf[b];
    const double* Up = Ub + 3*b;
    const double* Uap = Uab + 3*b;
    pab[b] =
        (phiaB[b]/magSf - 1.0)*phiB[b]/magSf
      + (Up[0]*Uap[0] + Up[1]*Uap[1] + Up[2]*Uap[2]);
}

//- pa.relax() on the boundary: GeometricField::relax assigns
//  prevIter + alpha (pa - prevIter) to every patch, fixed values included
//  (operator==); a zero-gradient face is its cell's relaxed value
__global__ void kRelaxPaB
(
    const DMesh m, const double alpha, const double* pa, const double* pabPrev, double* pab
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (m.bPType[b] == GS_FIXED_VALUE)
    {
        pab[b] = pabPrev[b] + alpha*(pab[b] - pabPrev[b]);
    }
    else
    {
        pab[b] = pa[m.bCell[b]];
    }
}

//- What gsMomentumSolve and gsPressureSolve read from the solver besides the
//  arrays: exchanged with the primal's for the length of the adjoint pass, so
//  that pa keeps its own AMG hierarchy and Ua its own sweep prediction
struct SolveState
{
    gsControls ctl;
    double* U = nullptr;
    double* p = nullptr;
    double* accU = nullptr;
    std::vector<double> accUHost;
    int prevUIters[3] = {1, 1, 1};
    gsamg::Solver* amg = nullptr;
    AMGX_matrix_handle A = nullptr;
    AMGX_vector_handle vb = nullptr, vx = nullptr;
    AMGX_config_handle pCfg = nullptr;
    AMGX_solver_handle pSlv = nullptr;
    int sinceSetup = 0, lastPassIters = 0, refPassIters = 0;
    bool uploaded = false;
};

void exchange(gsSolverImpl& s, SolveState& a)
{
    std::swap(s.ctl, a.ctl);
    std::swap(s.U, a.U);
    std::swap(s.p, a.p);
    std::swap(s.accU, a.accU);
    std::swap(s.accUHost, a.accUHost);
    for (int k = 0; k < 3; k++) std::swap(s.prevUIters[k], a.prevUIters[k]);
    std::swap(s.amg, a.amg);
    std::swap(s.A, a.A);
    std::swap(s.vb, a.vb);
    std::swap(s.vx, a.vx);
    std::swap(s.pCfg, a.pCfg);
    std::swap(s.pSlv, a.pSlv);
    std::swap(s.sinceSetup, a.sinceSetup);
    std::swap(s.lastPassIters, a.lastPassIters);
    std::swap(s.refPassIters, a.refPassIters);
    std::swap(s.uploaded, a.uploaded);
}

//- The adjoint's state in the solver for a scope (back out on any exit)
struct Exchanged
{
    gsSolverImpl& s;
    SolveState& a;
    Exchanged(gsSolverImpl& s_, SolveState& a_) : s(s_), a(a_) { exchange(s, a); }
    ~Exchanged() { exchange(s, a); }
};

struct Impl
{
    gsSolverImpl* s = nullptr;
    //- Ua and pa are st.U and st.p (outside a pass)
    SolveState st;
    double *Uab, *paPrev, *pab, *pabPrev, *phia, *phiaB;
    //- the primal flux negated, the transpose-convection source
    double *nphi, *nphiB, *atc;
    //- Ua's and pa's condition codes (gsBc), the outlet faces of each, and
    //  the inlet patch's cells
    int *bUaType, *bPaType, *outU, *outP, *zeroCell;
    //- the porosity (cells: also the solver's spU) and its controls
    gsAdjointControls pc;
    double *alpha, *alphaB;
};

} // namespace gsadj

struct gsAdjointImpl : gsadj::Impl {};

extern "C"
{

gsAdjoint gsAdjointCreate
(
    gsSolver sp, const gsControls* ctrl, const gsAdjointControls* porosity,
    const int* bUaOutlet, const int* bPaType,
    const int* bPaOutlet, const int* inletCell, const double* Ua, const double* UaB,
    const double* pa, const double* paB, const double* phia,
    const double* alpha, const double* alphaB
)
{
    if (!sp)
    {
        lastError_ = "gsAdjointCreate: no solver";
        return nullptr;
    }
    gsSolverImpl& s = *sp;
    gsAdjointImpl* a = new gsAdjointImpl();
    try
    {
        if (s.transient || s.coupled || s.fluid || s.energy || s.ctl.consistent)
        {
            throw std::string("gsAdjointCreate: the primal must be plain SIMPLE (gsIterate)");
        }
        const DMesh& m = s.m;
        const size_t nC = m.nC, nF = m.nF, nB = m.nB;
        a->s = sp;
        a->st.ctl = *ctrl;
        a->st.ctl.pAmgxConfig = nullptr;
        a->st.ctl.turbulence = 0;
        a->st.ctl.porosity = 0;
        a->st.ctl.limitMag = 0;
        a->st.ctl.consistent = 0;
        a->st.U = s.track(dcopy(Ua, 3*nC));
        a->st.p = s.track(dcopy(pa, nC));
        {
            // three JStop state slots, then the residual slots
            const int nSlots = 3 + 9*(std::max(a->st.ctl.UMaxIter, 1) + 3);
            a->st.accU = s.track(dalloc<double>(nSlots));
            a->st.accUHost.resize(nSlots);
        }
        a->Uab = s.track(dcopy(UaB, 3*nB));
        a->paPrev = s.track(dalloc<double>(nC));
        a->pab = s.track(dcopy(paB, nB));
        a->pabPrev = s.track(dalloc<double>(nB));
        a->phia = s.track(dcopy(phia, nF));
        a->phiaB = s.track(dcopy(phia + nF, nB));
        a->nphi = s.track(dalloc<double>(nF));
        a->nphiB = s.track(dalloc<double>(nB));
        a->atc = s.track(dalloc<double>(3*nC));
        {
            // every supported Ua condition fixes the value
            const std::vector<int> fixed(nB, int(GS_FIXED_VALUE));
            a->bUaType = s.track(dcopy(fixed.data(), nB));
        }
        a->bPaType = s.track(dcopy(bPaType, nB));
        a->outU = s.track(dcopy(bUaOutlet, nB));
        a->outP = s.track(dcopy(bPaOutlet, nB));
        a->zeroCell = s.track(dcopy(inletCell, nC));
        a->pc = *porosity;
        a->alpha = s.track(dcopy(alpha, nC));
        a->alphaB = s.track(dcopy(alphaB, nB));
        // Sp(alpha, U) in the primal's momentum matrix, and the turbulence
        // correction after the adjoint pass (gsAdjointStep)
        s.spU = a->alpha;
        s.deferTurbulence = true;
        kZeroGradSca<<<blocks(m.nB), TPB>>>(m, a->bPaType, a->st.p, a->pab);

        GS_AMGX(AMGX_matrix_create(&a->st.A, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&a->st.vb, s.rsrc, AMGX_mode_dDDI));
        GS_AMGX(AMGX_vector_create(&a->st.vx, s.rsrc, AMGX_mode_dDDI));
        s.sync();
        return a;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        delete a;
        return nullptr;
    }
}


//- The adjoint pass, on the primal's current U, phi and nuEff
static int gsAdjointPass(gsAdjoint ap, gsReport* rep)
{
    gsadj::Impl& a = *ap;
    gsSolverImpl& s = *a.s;
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point t0, clock::time_point t1)
    {
        return std::chrono::duration<double>(t1 - t0).count();
    };

    try
    {
        std::memset(rep, 0, sizeof(gsReport));
        const auto t0 = clock::now();

        // The mesh with the adjoint's boundary conditions
        DMesh m = s.m;
        m.bUType = a.bUaType;
        m.bPType = a.bPaType;
        m.bURef = a.Uab;
        m.porCell = nullptr;
        m.limCell = nullptr;
        const int nC = m.nC, nF = m.nF, nB = m.nB;

        // The primal's fields, as this pass reads them, and the adjoint's
        const double* U = s.U;
        const double* Ub = s.Ub;
        const double* phi = s.phi;
        const double* phiB = s.phiB;
        double* Ua = a.st.U;
        double* pa = a.st.p;

        // From here to the end of the scope the solver's controls, U and p
        // (as gsMomentumSolve and gsPressureSolve read them) are the adjoint's
        const gsadj::Exchanged scope(s, a.st);
        const gsControls& ctl = s.ctl;

        // pa at the start of the iteration, for its relaxation
        GS_CUDA(cudaMemcpyAsync(a.paPrev, pa, size_t(nC)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(a.pabPrev, a.pab, size_t(nB)*sizeof(double), cudaMemcpyDeviceToDevice));

        // ---------------------------------------- adjoint momentum predictor
        // adjointTransposeConvection = fvc::grad(Ua) & U, before UaEqn
        kGradVec<<<blocks(nC), TPB>>>(m, Ua, a.Uab, s.G);
        gsadj::kTransposeConvection<<<blocks(nC), TPB>>>(m, a.zeroCell, s.G, U, a.atc);

        // UaEqn: its construction updates the outlet velocity
        gsadj::kOutletUa<<<blocks(nB), TPB>>>(m, a.outU, a.phiaB, Ub, a.Uab);
        gsadj::kNegate<<<blocks(nF), TPB>>>(nF, phi, a.nphi);
        gsadj::kNegate<<<blocks(nB), TPB>>>(nB, phiB, a.nphiB);
        kGradVec<<<blocks(nC), TPB>>>(m, Ua, a.Uab, s.G);
        kGradUBoundary<<<blocks(nB), TPB>>>(m, Ua, a.Uab, s.G, s.Gb);
        kUFaces<<<blocks(nF), TPB>>>(m, ctl, a.nphi, s.G, Ua, s.u);
        kUBFaces<<<blocks(nB), TPB>>>(m, a.nphiB, Ua, a.Uab, s.Gb, s.u);
        kUCells<<<blocks(nC), TPB>>>
        (
            m, ctl, a.nphi, a.nphiB, Ua, s.u, 0, nullptr, 1, 1, 0, nullptr, a.alpha
        );
        gsadj::kAdd<<<blocks(3*nC), TPB>>>(3*nC, a.atc, s.u.B);
        kGradSca<<<blocks(nC), TPB>>>(m, pa, a.pab, s.gp);
        kCellCoeffs<<<blocks(nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);

        gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
        s.sync();
        const auto t1 = clock::now();

        // ---------------------------------------- adjoint pressure corrector
        // HbyAa keeps Ua's patch values (every Ua patch fixes its value, so
        // the assignment of rAUa H leaves them), hence phiHbyAa = Sf & Ua
        // on the boundary; no constrainHbyA and, with a fixed-value pa
        // patch, no adjustPhi
        const double* rA = s.u.rAU;
        kHbyA<<<blocks(nC), TPB>>>(m, s.u, Ua, s.HbyA);
        kPFaces<<<blocks(nF), TPB>>>(m, s.HbyA, rA, s.phiHbyA, s.gP);
        // paEqn: its construction updates the outlet pressure
        gsadj::kOutletPa<<<blocks(nB), TPB>>>(m, a.outP, a.phiaB, phiB, Ub, a.Uab, a.pab);
        kPBFaces<<<blocks(nB), TPB>>>(m, s.HbyA, a.Uab, rA, a.pab, s.phiHbyAB, s.pic, s.pbc);
        kPOffVals<<<blocks(nF), TPB>>>(nF, s.gP, s.upPos, s.loPos, s.vals);

        double tSolve = 0, tSetup = 0;
        for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
        {
            const int useCorr = ctl.laplacianCorrected ? 1 : 0;
            if (useCorr)
            {
                kGradSca<<<blocks(nC), TPB>>>(m, pa, a.pab, s.gp);
                kPCorr<<<blocks(nF), TPB>>>(m, ctl, rA, s.gp, pa, s.fcP);
            }
            kPCells<<<blocks(nC), TPB>>>
            (
                m, ctl, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, useCorr, s.pic, s.pbc,
                s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos
            );
            s.sync();

            const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, pa, 1, 0, s.pB);
            if (corr == 0)
            {
                rep->pInitial = r0;
            }
            double r = r0;
            int its = 0;
            gsPressureSolve(s, rep, r0, ctl.pTolerance, ctl.pRelTol, ctl.pMaxIter, r, its, tSolve, tSetup);
            kZeroGradSca<<<blocks(nB), TPB>>>(m, m.bPType, pa, a.pab);
            if (corr == ctl.nNonOrthCorr)
            {
                rep->pFinal = r;
                kFlux<<<blocks(nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, useCorr, pa, a.phia);
                kBFlux<<<blocks(nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, pa, a.phiaB);
            }
            rep->pIters += its;
        }
        s.sync();
        const auto t2 = clock::now();

        // adjoint continuity errors (deltaT 1)
        s.zeroAcc();
        kContinuity<<<blocks(nC), TPB>>>(m, a.phia, a.phiaB, s.acc);
        double cl, cg;
        s.readAcc(cl, cg);
        rep->contLocal = cl/m.totalV;
        rep->contGlobal = cg/m.totalV;

        // ---------------------------------------- adjoint momentum corrector
        if (ctl.alphaP > 0 && ctl.alphaP < 1)
        {
            kRelaxP<<<blocks(nC), TPB>>>(nC, ctl.alphaP, a.paPrev, pa);
            gsadj::kRelaxPaB<<<blocks(nB), TPB>>>(m, ctl.alphaP, pa, a.pabPrev, a.pab);
        }
        kGradSca<<<blocks(nC), TPB>>>(m, pa, a.pab, s.gp);
        kUCorrect<<<blocks(nC), TPB>>>(nC, s.HbyA, rA, s.gp, Ua);
        // Ua.correctBoundaryConditions(): the outlet velocity from the new phia
        gsadj::kOutletUa<<<blocks(nB), TPB>>>(m, a.outU, a.phiaB, Ub, a.Uab);
        s.sync();
        const auto t3 = clock::now();

        rep->tMomentum = sec(t0, t1);
        rep->tPressure = sec(t1, t2);
        rep->tPSolve = tSolve;
        rep->tPSetup = tSetup;
        rep->tCorrect = sec(t2, t3);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsAdjointStep(gsAdjoint ap, gsReport* rep, gsReport* arep)
{
    gsadj::Impl& a = *ap;
    gsSolverImpl& s = *a.s;
    try
    {
        // the porosity, from the last iteration's U and Ua
        const DMesh& m = s.m;
        gsadj::kPorosity<<<blocks(m.nC), TPB>>>
        (
            m, a.zeroCell, a.pc.lambda, a.pc.alphaMax, a.pc.alphaRelax, a.st.U, s.U, a.alpha
        );
        gsadj::kPorosityB<<<blocks(m.nB), TPB>>>
        (
            m.nB, a.pc.lambda, a.pc.alphaMax, a.pc.alphaRelax, a.Uab, s.Ub, a.alphaB
        );
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
    if (gsIterate(a.s, rep) || gsAdjointPass(ap, arep))
    {
        return 1;
    }
    try
    {
        // turbulence->correct(), on the primal's U and phi; the adjoint
        // pass above read nuEff as the last correction left it
        if (s.ctl.turbulence)
        {
            const auto t0 = std::chrono::steady_clock::now();
            s.correctTurbulence(rep);
            s.sync();
            rep->tTurbulence =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


int gsAdjointGetFields
(
    gsAdjoint a, double* Ua, double* UaB, double* pa, double* paB, double* phia,
    double* alpha, double* alphaB
)
{
    try
    {
        const DMesh& m = a->s->m;
        const size_t nC = m.nC, nF = m.nF, nB = m.nB, d = sizeof(double);
        if (Ua) GS_CUDA(cudaMemcpy(Ua, a->st.U, 3*nC*d, cudaMemcpyDeviceToHost));
        if (UaB) GS_CUDA(cudaMemcpy(UaB, a->Uab, 3*nB*d, cudaMemcpyDeviceToHost));
        if (pa) GS_CUDA(cudaMemcpy(pa, a->st.p, nC*d, cudaMemcpyDeviceToHost));
        if (paB) GS_CUDA(cudaMemcpy(paB, a->pab, nB*d, cudaMemcpyDeviceToHost));
        if (phia)
        {
            GS_CUDA(cudaMemcpy(phia, a->phia, nF*d, cudaMemcpyDeviceToHost));
            GS_CUDA(cudaMemcpy(phia + nF, a->phiaB, nB*d, cudaMemcpyDeviceToHost));
        }
        if (alpha) GS_CUDA(cudaMemcpy(alpha, a->alpha, nC*d, cudaMemcpyDeviceToHost));
        if (alphaB) GS_CUDA(cudaMemcpy(alphaB, a->alphaB, nB*d, cudaMemcpyDeviceToHost));
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}


void gsAdjointDestroy(gsAdjoint a)
{
    // before gsDestroy: the device arrays belong to the solver's allocation
    // list, the AmgX objects to its resources
    if (!a) return;
    a->s->spU = nullptr;
    a->s->deferTurbulence = false;
    delete a->st.amg;
    if (a->st.pSlv) AMGX_solver_destroy(a->st.pSlv);
    if (a->st.pCfg) AMGX_config_destroy(a->st.pCfg);
    if (a->st.vx) AMGX_vector_destroy(a->st.vx);
    if (a->st.vb) AMGX_vector_destroy(a->st.vb);
    if (a->st.A) AMGX_matrix_destroy(a->st.A);
    delete a;
}

} // extern "C"
