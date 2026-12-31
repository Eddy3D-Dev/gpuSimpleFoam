// gpuSimpleFoam: the host side of gpuFluidFoam (buoyant flow with heat
// transfer).  Included at the end of gpuSimple.cu, after gsSolverImpl and the
// incompressible solves it reuses (gsMomentumSolve, gsPressureSolve).
//
// One gsFluidIterate is one SIMPLE iteration of foamRun -solver fluid:
//   momentumPredictor     UEqn(rho, phi, rho*nuEff) == netForce
//   thermophysicalPredictor  EEqn for h, then thermo.correct()
//   correctBuoyantPressure   p_rgh, phi, netForce (relaxed), U, p, rho
// for the steady case with fixed-flux-pressure walls.  With RAS kEpsilon,
// alphat comes first (thermophysicalTransportPredictor) and k-epsilon last
// (momentumTransportCorrector), as foamRun orders them.

#pragma once

namespace gsf
{

//- Constant properties: mu, kappa/Cp (no T update)
__global__ void kFluidProps
(
    const int n, const FluidThermo th, double* mu, double* alphahe
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    mu[i] = th.mu;
    const double Cp = fCp(th);
    const double kappa = Cp*th.mu*th.rPr;
    alphahe[i] = kappa/Cp;
}

struct State
{
    gsFluidControls c;
    FluidThermo th;
    int* bTFixed = nullptr;
    // gsFluidSetHeat: inletOutlet and heat-flux faces' reference, their h, and
    // the heatSource fvModels' W/m3
    double *bTRef = nullptr, *hRefB = nullptr, *qSrc = nullptr;
    // cells / boundary faces
    double *T, *Tb, *h, *hb, *pA, *pAb;
    double *rho, *rhob, *rhoT, *rhoTb, *mu, *mub, *ahe, *aheb, *zero;
    double *gh, *ghB, *ghf, *ghfB, *netForce, *K, *Kb;
    double *gradH, *gradRho, *hGradB, *rhorAU;
    // energy matrix
    double *hLower, *hUpper, *hE, *hIc, *hBc, *hDiag, *hRowSum, *hRhs;
    double* psi = nullptr;        // perfectGas: 1/(R*T)
    // transient: the old time level, and V*ddt(rho) for p_rgh
    double rDeltaT = 0;
    bool stepped = false;         // a time step has run in this process
    double *rho0 = nullptr, *U0, *phi0, *h0, *K0, *k0, *eps0, *ddtRho;
    // backward: the level before the old one, and this step's coefficients:
    // dcA where a field's ddt is taken for the first time in the step, dcB
    // where it is taken again (they differ in a run's first step only)
    double *rho00 = nullptr, *U00, *phi00, *h00, *K00, *k00, *eps00;
    DdtCoeffs dcA = DdtCoeffs{1, 1, 0}, dcB = DdtCoeffs{1, 1, 0};
    // transient enthalpy: dpdt = fvc::ddt(p), and p's old levels, which
    // OpenFOAM makes when that ddt is first taken (pOldMade)
    double *dpdt = nullptr, *pOld = nullptr, *pOld2 = nullptr;
    bool pOldMade = false;
    double totalV = 0;            // the domain's volume
    // RAS: the thermo's nu = mu/rho, alphat, alphaEff = kappa/Cp + alphat
    double *nu = nullptr, *nub, *alphat, *alphatb, *aEff, *aEffb;
    // buoyant pressure
    double *rhorAUf, *ghGradRhof, *rhorAUfB, *ghGradRhofB, *pGradB;
    // Jacobi ring and reductions for h
    double* ring[gsSolverImpl::nRing];
    double* accS;
    std::vector<double> accSHost;
    int prevIters = 1;
    //- species (gsSpeciesInit, gpuSpeciesFoam), NULL otherwise; with them the
    //  energy equation's fvc::div(phi, K) and fvc::div(phi, p/rho) may be
    //  upwind (0: linear), and a 2D mesh has the directions inv(tensorField)
    //  adds and removes in fvc::reconstruct
    gss::State* sp = nullptr;
    int upwindK = 0, upwindWork = 0;
    int rm[3] = {0, 0, 0};
    ~State() { if (sp) delete sp->gas; delete sp; }
};

} // namespace gsf

namespace
{

//- The h solve: Jacobi sweeps to OpenFOAM's normalised criterion, as
//  gsSolverImpl::solveTurbulence sweeps k and epsilon
void gsFluidSolveH
(
    gsSolverImpl& s, gsf::State& f, double& rInit, double& rFinal, int& iters
)
{
    const DMesh& m = s.m;
    // Jacobi sweeps that stop on the device (JStop): the state slot, then
    // the residual slots
    double* acc = f.accS + 1;
    const int maxSweep =
        std::min(std::max(f.c.hMaxIter, 0), int((f.accSHost.size() - 1)/3) - 3);
    const JStop js{f.c.hTolerance, f.c.hRelTol, maxSweep, f.accS, 1};
    double* const* r = f.ring;
    const JRing jr{{r[0], r[1], r[2]}, nullptr};
    jacobiSolve
    (
        s.jgraphs, s.jcap, {f.accS, f.h, r[0], r[1], r[2], s.offC, f.hDiag, f.hRowSum, f.hRhs},
        f.c.hTolerance, f.c.hRelTol, maxSweep, f.prevIters, f.accS, f.accSHost, 1, 3,
        s.jsum, s.jout,
        [&](cudaStream_t cs)
        {
            GS_CUDA(cudaMemsetAsync(f.accS, 0, f.accSHost.size()*sizeof(double), cs));
            kGatherS<<<blocks(m.nC), TPB, 0, cs>>>(m.nC, f.h, r[0], acc);
        },
        [&](cudaStream_t cs, const int i, const double* ctl)
        {
            kJacobiRes1<<<blocks(m.nC), TPB, 0, cs>>>
            (
                m, s.offC, f.hDiag, f.hRowSum, r[(i + 2) % 3], r[i % 3], r[(i + 1) % 3],
                f.hRhs, acc, i, js, JRing{r[0], r[1], r[2], ctl}
            );
        },
        [&](cudaStream_t cs, const double* sum, const int last)
        {
            kJCopy<<<blocks(m.nC), TPB, 0, cs>>>(m.nC, jr, 0, sum, last, f.h);
        }
    );
    if (s.jout.bailed)
    {
        throw std::string("the energy equation's Jacobi sweeps diverged")
          + (f.c.internalE ? " (e" : " (h") + ", non-finite residual)";
    }
    rInit = s.jout.r0[0];
    rFinal = s.jout.rF[0];
    iters = s.jout.j[0];
    f.prevIters = s.jout.j[0];
}

//- k (mode 1) or epsilon (mode 0): gsSolverImpl::solveTurbulence with the
//  compressible matrix (rho in the diffusivity and every source)
void gsFluidSolveS
(
    gsSolverImpl& s, gsf::State& f, const int mode, double* x, double* xb,
    const int* type, const double* ref, const double sigma, const double alpha,
    const int* fix, const double tol, const double relTol, const int maxIter,
    double& rInit, double& rFinal, int& iters
)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    kFTGamma<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, sigma, f.nu, s.tGam);
    kFTGamma<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, s.tnutb, sigma, f.nub, s.tGamB);
    kGradSca<<<blocks(m.nC), TPB>>>(m, x, xb, s.tgS);
    kSFaces<<<blocks(m.nF), TPB>>>(m, 1.0, 1, ctl.laplacianCorrected, 0.0, s.phi, x, s.tgS, s.tGam, s.sc);
    kSBFaces<<<blocks(m.nB), TPB>>>(m, type, ref, s.phiB, xb, s.tGamB, mode == 0, s.sc);
    kFTSCells<<<blocks(m.nC), TPB>>>
    (
        m, ctl, mode, alpha, f.c.turbBounded, s.phi, s.phiB, x, s.tk, s.teps, s.tGk,
        f.rho, f.rhob, s.sc, f.rDeltaT, f.rho0, mode == 0 ? f.eps0 : f.k0,
        f.dcA, f.rho00, mode == 0 ? f.eps00 : f.k00
    );
    kSFix<<<blocks(m.nC), TPB>>>(m, s.sc, fix, x, s.offC, s.tDiag, s.tRowSum, s.tB);

    s.sweepS(mode, x, tol, relTol, maxIter, rInit, rFinal, iters);
    kEvalS<<<blocks(m.nB), TPB>>>(m, type, ref, s.phiB, x, xb, 0);
}

//- unityLewisEddyDiffusivity::predict(): alphat, then alphaEff
void gsFluidAlphat(gsSolverImpl& s, gsf::State& f)
{
    const DMesh& m = s.m;
    kFTAlphat<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, f.c.Prt, f.alphat);
    kFTAlphatB<<<blocks(m.nB), TPB>>>
    (
        m, s.ctl, f.c.PrtWall, f.c.Prt, f.c.alphatWallSimple, s.tk, f.nub, f.rhob, f.aheb,
        s.tnutb, f.alphatb
    );
    kFTAdd<<<blocks(m.nC), TPB>>>(m.nC, f.ahe, f.alphat, f.aEff);
    kFTAdd<<<blocks(m.nB), TPB>>>(m.nB, f.aheb, f.alphatb, f.aEffb);
}

//- kEpsilon::correct() in its compressible form
void gsFluidKEpsilon(gsSolverImpl& s, gsf::State& f, gsReport* rep)
{
    const DMesh& m = s.m;
    const gsControls& ctl = s.ctl;
    kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
    kTurbProd<<<blocks(m.nC), TPB>>>(m, s.G, s.tnut, s.tGk);
    kFTWallFn<<<blocks(m.nC), TPB>>>(m, ctl, s.U, s.Ub, s.tk, s.tnutb, f.nub, s.tGk, s.teps);
    kEvalS<<<blocks(m.nB), TPB>>>(m, m.bEpsType, m.bEpsRef, s.phiB, s.teps, s.tepsb, 1);
    gsFluidSolveS
    (
        s, f, 0, s.teps, s.tepsb, m.bEpsType, m.bEpsRef, ctl.sigmaEps, ctl.alphaEps,
        m.wallCell, ctl.epsTolerance, ctl.epsRelTol, ctl.epsMaxIter,
        rep->epsInitial, rep->epsFinal, rep->epsIters
    );
    kFTBoundEps<<<blocks(m.nC), TPB>>>(m.nC, ctl.Cmu, ctl.nutMaxCoeff, s.tk, f.nu, s.teps);
    kFTBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl.Cmu, ctl.nutMaxCoeff, s.phiB, s.tkb, f.nub, s.tepsb);
    gsFluidSolveS
    (
        s, f, 1, s.tk, s.tkb, m.bKType, m.bKRef, ctl.sigmak, ctl.alphaK,
        nullptr, ctl.kTolerance, ctl.kRelTol, ctl.kMaxIter,
        rep->kInitial, rep->kFinal, rep->kIters
    );
    rep->epsSolver = s.sUsed[0];
    rep->kSolver = s.sUsed[1];
    kBoundMin<<<blocks(m.nC), TPB>>>(m, ctl.kMin, s.tk, s.tkb, s.tTmp);
    kCopy<<<blocks(m.nC), TPB>>>(m.nC, s.tTmp, s.tk);
    kEvalS<<<blocks(m.nB), TPB>>>(m, m.bKType, m.bKRef, s.phiB, s.tk, s.tkb, 2);
    // correctNut: boundEpsilon, nut = Cmu k^2/epsilon, its boundary conditions
    kFTNutCells<<<blocks(m.nC), TPB>>>(m.nC, ctl.Cmu, ctl.nutMaxCoeff, s.tk, f.nu, s.teps, s.tnut);
    kFTBoundEpsB<<<blocks(m.nB), TPB>>>(m, ctl.Cmu, ctl.nutMaxCoeff, s.phiB, s.tkb, f.nub, s.tepsb);
    kFTNutB<<<blocks(m.nB), TPB>>>(m, ctl, s.tk, s.tkb, s.tepsb, s.tnut, f.nub, s.tnutb);
}

} // namespace

extern "C" {

int gsFluidInit
(
    gsSolver sp, const gsFluidControls* c, const int* bTFixed,
    const double* T, const double* Tb, const double* h, const double* hb,
    const double* p, const double* pb, const double* prghB,
    const double* rho, const double* rhob,
    const double* gh, const double* ghB, const double* ghf, const double* netForce
)
{
    try
    {
        gsSolverImpl& s = *sp;
        const DMesh& m = s.m;
        if (s.fluid)
        {
            throw std::string("gsFluidInit called twice");
        }
        gsf::State* f = new gsf::State();
        s.fluid = f;
        f->c = *c;
        f->upwindK = c->upwindK ? 1 : 0;
        f->th = FluidThermo
        {
            c->Cp, c->Tref, c->hsRef, c->rho0, c->T0, c->beta, c->mu, c->rPr,
            c->Ttol, c->TmaxIter, c->perfectGas, c->R, c->internalE
        };
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        auto up = [](double* d, const double* hst, const size_t n)
        {
            GS_CUDA(cudaMemcpy(d, hst, n*sizeof(double), cudaMemcpyHostToDevice));
        };
        f->bTFixed = s.track(dalloc<int>(nB));
        GS_CUDA(cudaMemcpy(f->bTFixed, bTFixed, nB*sizeof(int), cudaMemcpyHostToDevice));
        f->T = alloc(nC); f->Tb = alloc(nB); f->h = alloc(nC); f->hb = alloc(nB);
        f->pA = alloc(nC); f->pAb = alloc(nB);
        f->rho = alloc(nC); f->rhob = alloc(nB); f->rhoT = alloc(nC); f->rhoTb = alloc(nB);
        f->mu = alloc(nC); f->mub = alloc(nB); f->ahe = alloc(nC); f->aheb = alloc(nB);
        f->zero = alloc(nC);
        f->psi = alloc(nC);
        {
            std::vector<double> one(nC, 1.0);
            up(f->psi, one.data(), nC);
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f->psi, f->zero, s.acc);
            double a;
            s.readAcc(a, f->totalV);
        }
        f->gh = alloc(nC); f->ghB = alloc(nB); f->ghf = alloc(nF); f->ghfB = alloc(nB);
        f->netForce = alloc(3*nC); f->K = alloc(nC); f->Kb = alloc(nB);
        f->gradH = alloc(3*nC); f->gradRho = alloc(3*nC); f->hGradB = alloc(nB);
        f->rhorAU = alloc(nC);
        f->hLower = alloc(nF); f->hUpper = alloc(nF); f->hE = alloc(nF);
        f->hIc = alloc(nB); f->hBc = alloc(nB);
        f->hDiag = alloc(nC); f->hRowSum = alloc(nC); f->hRhs = alloc(nC);
        f->rhorAUf = alloc(nF); f->ghGradRhof = alloc(nF);
        f->rhorAUfB = alloc(nB); f->ghGradRhofB = alloc(nB); f->pGradB = alloc(nB);
        for (int i = 0; i < gsSolverImpl::nRing; i++) f->ring[i] = alloc(nC);
        const int maxSweeps = std::max(c->hMaxIter, 1) + 3;
        // the JStop state slot, then the residual slots
        f->accSHost.assign(1 + 3*size_t(maxSweeps + 2), 0.0);
        f->accS = alloc(f->accSHost.size());

        up(f->T, T, nC); up(f->Tb, Tb, nB); up(f->h, h, nC); up(f->hb, hb, nB);
        up(f->pA, p, nC); up(f->pAb, pb, nB);
        up(f->rho, rho, nC); up(f->rhob, rhob, nB);
        up(f->rhoT, rho, nC); up(f->rhoTb, rhob, nB);
        up(f->gh, gh, nC); up(f->ghB, ghB, nB);
        up(f->ghf, ghf, nF); up(f->ghfB, ghf + nF, nB);
        up(f->netForce, netForce, 3*nC);
        up(s.pb, prghB, nB);
        GS_CUDA(cudaMemset(f->zero, 0, nC*sizeof(double)));
        gsf::kFluidProps<<<blocks(m.nC), TPB>>>(m.nC, f->th, f->mu, f->ahe);
        gsf::kFluidProps<<<blocks(m.nB), TPB>>>(m.nB, f->th, f->mub, f->aheb);
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f->K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f->Kb);
        if (c->transient)
        {
            f->rho0 = alloc(nC); f->U0 = alloc(3*nC); f->phi0 = alloc(nF + 1);
            f->h0 = alloc(nC); f->K0 = alloc(nC); f->k0 = alloc(nC); f->eps0 = alloc(nC);
            f->ddtRho = alloc(nC);
            if (c->dpdt)
            {
                if (c->internalE)
                {
                    throw std::string("gsFluidInit: dpdt is the enthalpy equation's");
                }
                f->dpdt = alloc(nC); f->pOld = alloc(nC);
                if (c->backward) f->pOld2 = alloc(nC);
            }
            if (c->backward)
            {
                f->rho00 = alloc(nC); f->U00 = alloc(3*nC); f->phi00 = alloc(nF + 1);
                f->h00 = alloc(nC); f->K00 = alloc(nC); f->k00 = alloc(nC); f->eps00 = alloc(nC);
            }
        }
        if (c->turbulence)
        {
            if (!s.ctl.turbulence || s.ctl.sst || s.ctl.realizable)
            {
                throw std::string("gsFluidInit: RAS needs gsCreate with kEpsilon");
            }
            f->nu = alloc(nC); f->nub = alloc(nB);
            f->alphat = alloc(nC); f->alphatb = alloc(nB);
            f->aEff = alloc(nC); f->aEffb = alloc(nB);
            kFTNu<<<blocks(m.nC), TPB>>>(m.nC, f->mu, f->rhoT, f->nu);
            kFTNu<<<blocks(m.nB), TPB>>>(m.nB, f->mub, f->rhoTb, f->nub);
        }
        s.sync();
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

//- gsSpeciesHost.cuh: the old levels of Y at the start of a step, and the
//  mass-fraction equations with normaliseY (multicomponentFluid::
//  thermophysicalPredictor before its energy equation)
void gsSpeciesOldTime(gsSolverImpl& s, gsf::State& f, const bool bdf);
void gsSpeciesSolve(gsSolverImpl& s, gsf::State& f);

//- One SIMPLE iteration (rDeltaT 0) or one time step (Euler or backward)
//  with nCorr PISO correctors, in foamRun's order
int gsFluidAdvance
(
    gsSolver sp, const double rDeltaT, const double dt0, gsReport* rep, gsFluidReport* frep
)
{
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid)
        {
            throw std::string("gsFluidIterate before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const DMesh& m = s.m;
        const gsControls& ctl = s.ctl;
        std::memset(rep, 0, sizeof(gsReport));
        std::memset(frep, 0, sizeof(gsFluidReport));
        const int corrected = ctl.laplacianCorrected ? 1 : 0;
        const auto t0 = clock::now();
        const bool tr = rDeltaT > 0;
        if (tr && !f.rho0)
        {
            throw std::string("gsFluidStep without a transient gsFluidInit");
        }
        f.rDeltaT = rDeltaT;
        const size_t dC = size_t(m.nC)*sizeof(double);
        const bool bdf = tr && f.c.backward;
        const size_t dF = size_t(m.nF)*sizeof(double);
        if (bdf && f.stepped)
        {
            // storeOldTimes: the old level becomes the one before it
            GS_CUDA(cudaMemcpyAsync(f.rho00, f.rho0, dC, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.U00, f.U0, 3*dC, cudaMemcpyDeviceToDevice));
            if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(f.phi00, f.phi0, dF, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.h00, f.h0, dC, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.K00, f.K0, dC, cudaMemcpyDeviceToDevice));
            if (f.c.turbulence)
            {
                GS_CUDA(cudaMemcpyAsync(f.k00, f.k0, dC, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(f.eps00, f.eps0, dC, cudaMemcpyDeviceToDevice));
            }
        }
        f.dcA = DdtCoeffs{1, 1, 0};
        f.dcB = DdtCoeffs{1, 1, 0};
        if (bdf)
        {
            if (!(dt0 > 0))
            {
                throw std::string("backward needs the previous time step");
            }
            // backwardDdtScheme: deltaT0_(vf) is great until vf has two old
            // time levels. A field gets its second one (a copy of the first)
            // in the first ddt taken of it, so in a run's first step that
            // ddt is Euler (dcA) and any later ddt of the same field has
            // backward's coefficients with the two old levels equal (dcB).
            const double dt = 1.0/rDeltaT;
            f.dcB.cT = 1 + dt/(dt + dt0);
            f.dcB.cT00 = dt*dt/(dt0*(dt + dt0));
            f.dcB.cT0 = f.dcB.cT + f.dcB.cT00;
            if (f.stepped)
            {
                f.dcA = f.dcB;
            }
        }
        if (tr)
        {
            // the old time level, then correctDensity (prePredictor)
            GS_CUDA(cudaMemcpyAsync(f.rho0, f.rho, dC, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.U0, s.U, 3*dC, cudaMemcpyDeviceToDevice));
            if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(f.phi0, s.phi, size_t(m.nF)*sizeof(double), cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.h0, f.h, dC, cudaMemcpyDeviceToDevice));
            if (f.stepped)
            {
                GS_CUDA(cudaMemcpyAsync(f.K0, f.K, dC, cudaMemcpyDeviceToDevice));
            }
            if (f.c.turbulence)
            {
                GS_CUDA(cudaMemcpyAsync(f.k0, s.tk, dC, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(f.eps0, s.teps, dC, cudaMemcpyDeviceToDevice));
            }
            if (f.sp)
            {
                gsSpeciesOldTime(s, f, bdf);
            }
            if (f.dpdt && f.pOldMade)
            {
                // storeOldTimes for p, once its ddt has been taken
                if (bdf) GS_CUDA(cudaMemcpyAsync(f.pOld2, f.pOld, dC, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(f.pOld, f.pA, dC, cudaMemcpyDeviceToDevice));
            }
            if (bdf && !f.stepped)
            {
                GS_CUDA(cudaMemcpyAsync(f.rho00, f.rho0, dC, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemcpyAsync(f.U00, f.U0, 3*dC, cudaMemcpyDeviceToDevice));
                if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(f.phi00, f.phi0, dF, cudaMemcpyDeviceToDevice));
            }
            kFluidCorrectRho<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, f.rho0, s.phi, s.phiB, f.rho, f.dcA, f.rho00
            );
        }

        const bool ras = f.c.turbulence != 0;
        if (ras)
        {
            gsFluidAlphat(s, f);
        }
        const double* aC = ras ? f.aEff : f.ahe;
        const double* aB = ras ? f.aEffb : f.aheb;

        // ------------------------------------------------ momentum predictor
        if (ras)
        {
            kFTMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.tnut, f.nu, s.u.nuC);
            kFTMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, s.tnutb, f.nub, s.u.nuB);
        }
        else
        {
            kFluidMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, f.mu, f.rhoT, s.u.nuC);
            kFluidMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, f.mub, f.rhoTb, s.u.nuB);
        }
        if (tr && (!s.flowOuts.empty() || !s.meanForces.empty()))
        {
            throw std::string("flow-rate outlets and mean velocity forces are for steady runs");
        }
        s.updateFlowOuts();
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        // slip is on walls and plain patches here: no symmetry reflection
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb, 0);
        kUFaces<<<blocks(m.nF), TPB>>>(m, ctl, s.phi, s.G, s.U, s.u);
        kUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>
        (
            m, ctl, s.phi, s.phiB, s.U, s.u, 0, nullptr, 1, 1, 0, nullptr, nullptr,
            f.rho, f.c.mu
        );
        s.forceMatrix();
        if (tr)
        {
            kFluidDdtU<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, f.rho, f.rho0, f.U0, s.u, f.dcA, f.rho00, f.U00
            );
        }
        kFluidNeg<<<blocks(3*m.nC), TPB>>>(3*m.nC, f.netForce, s.gp);
        kCellCoeffs<<<blocks(m.nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);
        gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        s.forceU();
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);
        if (tr && !f.stepped)
        {
            // OpenFOAM makes K's old time level when the energy equation
            // first asks for it, after the momentum predictor has set K: in a
            // run's first step K_0 is the new K and fvc::ddt(rho, K) ~ 0
            GS_CUDA(cudaMemcpyAsync(f.K0, f.K, dC, cudaMemcpyDeviceToDevice));
        }
        s.check();
        const auto t1 = clock::now();

        // ------------------------------------------------ energy
        if (f.sp)
        {
            // the mass fractions first, then the energy with the new composition
            gsSpeciesSolve(s, f);
            kSpHBoundary<<<blocks(m.nB), TPB>>>
            (
                m, f.sp->mix, f.bTFixed, f.sp->Y, f.sp->Yb, f.pAb, f.T, f.Tb, f.hb,
                f.hGradB, f.pA
            );
        }
        else
        {
        kFluidHBoundary<<<blocks(m.nB), TPB>>>
        (
            m, f.th, f.bTFixed, f.pAb, f.T, f.Tb, f.hb, f.hGradB, f.pA,
            s.phiB, f.bTRef, aB, f.hRefB
        );
        }
        if (corrected)
        {
            kGradSca<<<blocks(m.nC), TPB>>>(m, f.h, f.hb, f.gradH);
        }
        kFluidHFaces<<<blocks(m.nF), TPB>>>(m, corrected, s.phi, aC, f.gradH, f.hLower, f.hUpper, f.hE);
        kFluidHBFaces<<<blocks(m.nB), TPB>>>(m, f.bTFixed, s.phiB, f.hb, f.hGradB, aB, f.hIc, f.hBc, f.hRefB);
        kFluidHCells<<<blocks(m.nC), TPB>>>
        (
            m, f.c.alphaH, f.c.boundedH, f.c.boundedK, s.phi, s.phiB,
            f.hLower, f.hUpper, f.hE, f.hIc, f.hBc, f.h, f.K, f.Kb, f.rho, s.U,
            f.c.g[0], f.c.g[1], f.c.g[2], s.offC, f.hDiag, f.hRowSum, f.hRhs, f.upwindK
        );
        if (tr || f.c.internalE)
        {
            // steady, internal energy: the pressure work alone
            kFluidDdtH<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, f.rho, f.rho0, f.h0, f.K, f.K0, f.c.internalE,
                s.phi, s.phiB, f.pA, f.pAb, f.rhob, f.hDiag, f.hRowSum, f.hRhs,
                f.dcA, f.rho00, f.h00, f.K00, f.upwindWork, tr ? f.dpdt : nullptr
            );
        }
        if (f.qSrc)
        {
            kFluidHeat<<<blocks(m.nC), TPB>>>(m, f.qSrc, f.hRhs);
        }
        gsFluidSolveH(s, f, frep->hInitial, frep->hFinal, frep->hIters);
        kFluidHEval<<<blocks(m.nB), TPB>>>(m, f.bTFixed, f.h, f.hGradB, f.hb);
        if (f.sp)
        {
            kSpThermoCells<<<blocks(m.nC), TPB>>>
            (
                m.nC, f.sp->mix, f.sp->Y, f.h, f.pA, f.T, f.rhoT, f.mu, f.ahe
            );
            kSpThermoB<<<blocks(m.nB), TPB>>>
            (
                m.nB, f.sp->mix, f.bTFixed, f.sp->Yb, f.pAb, f.Tb, f.hb, f.rhoTb, f.mub, f.aheb
            );
        }
        else
        {
        kFluidThermoCells<<<blocks(m.nC), TPB>>>(m.nC, f.th, f.h, f.pA, f.T, f.rhoT, f.mu, f.ahe);
        kFluidThermoB<<<blocks(m.nB), TPB>>>(m.nB, f.th, f.bTFixed, f.pAb, f.Tb, f.hb, f.rhoTb, f.mub, f.aheb);
        }
        if (ras)
        {
            kFTNu<<<blocks(m.nC), TPB>>>(m.nC, f.mu, f.rhoT, f.nu);
            kFTNu<<<blocks(m.nB), TPB>>>(m.nB, f.mub, f.rhoTb, f.nub);
        }
        s.check();
        const auto t2 = clock::now();

        // ------------------------------------------------ buoyant pressure
        double tSolve = 0, tSetup = 0;
        const int nPiso = tr ? std::max(f.c.nCorr, 1) : 1;
        for (int piso = 0; piso < nPiso; piso++)
        {
        const bool finalCorr = tr && piso == nPiso - 1;
        GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
        kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
        kFluidRhoRAU<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.u.rAU, f.rhorAU);
        if (corrected)
        {
            kGradSca<<<blocks(m.nC), TPB>>>(m, f.rho, f.rhob, f.gradRho);
        }
        kFluidPFaces<<<blocks(m.nF), TPB>>>
        (
            m, corrected, s.HbyA, f.rho, f.gradRho, f.rhorAU, f.ghf,
            s.phiHbyA, s.gP, f.rhorAUf, f.ghGradRhof
        );
        kFluidPBFaces<<<blocks(m.nB), TPB>>>
        (
            m, s.HbyA, s.Ub, f.rho, f.rhob, s.u.rAU, f.ghfB,
            s.phiHbyAB, s.pic, s.pbc, f.rhorAUfB, f.ghGradRhofB, f.pGradB, s.pb
        );
        if (tr)
        {
            kFluidDdtCorr<<<blocks(m.nF), TPB>>>
            (
                m, rDeltaT, f.rhorAUf, f.rho0, f.U0, f.phi0, s.phiHbyA,
                f.dcB, f.rho00, f.U00, f.phi00
            );
            kFluidDdtRho<<<blocks(m.nC), TPB>>>(m, rDeltaT, f.rho, f.rho0, f.ddtRho, f.dcB, f.rho00);
        }
        kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);
        // compressible closed domain: p_rgh's level before the solve
        double level0 = 0, unused = 0;
        gsControls pc = ctl;
        if (f.c.adjustMass && ctl.pRefCell >= 0)
        {
            // pin the reference cell at its current value: the pin then
            // asks for no change of level, which a partial (relTol) solve
            // would make unevenly
            GS_CUDA(cudaMemcpy(&pc.pRefValue, s.p + ctl.pRefCell, sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (f.c.adjustMass)
        {
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, s.p, f.zero, s.acc);
            s.readAcc(unused, level0);
        }
        for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
        {
            if (corrected)
            {
                kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
                kPCorr<<<blocks(m.nF), TPB>>>(m, ctl, f.rhorAU, s.gp, s.p, s.fcP);
            }
            kPCells<<<blocks(m.nC), TPB>>>
            (
                m, pc, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, corrected, s.pic, s.pbc,
                s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos, tr ? f.ddtRho : nullptr
            );
            s.check();
            const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
            if (corr == 0)
            {
                (piso == 0 ? rep->pInitial : frep->pInitial2) = r0;
            }
            double r = r0;
            int its = 0;
            gsPressureSolve
            (
                s, rep, r0,
                finalCorr ? f.c.pTolFinal : ctl.pTolerance,
                finalCorr ? f.c.pRelTolFinal : ctl.pRelTol,
                finalCorr ? f.c.pMaxIterFinal : ctl.pMaxIter,
                r, its, tSolve, tSetup
            );
            (piso == 0 ? rep->pIters : frep->pIters2) += its;
            (piso == 0 ? rep->pFinal : frep->pFinal2) = r;
            if (piso < GS_FLUID_MAX_CORR)
            {
                if (corr == 0) frep->pInitialC[piso] = r0;
                frep->pFinalC[piso] = r;
                frep->pItersC[piso] += its;
            }
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        if (f.c.adjustMass)
        {
            // the singular equation's solution keeps the old mean level (the
            // fluxes and the force do not depend on it; the mass correction
            // below sets it)
            double level1;
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, s.p, f.zero, s.acc);
            s.readAcc(unused, level1);
            kFluidShift<<<blocks(m.nC), TPB>>>(m.nC, (level0 - level1)/f.totalV, s.p);
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, corrected, s.p, s.phi);
        kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
        kFluidNetForce<<<blocks(m.nC), TPB>>>
        (
            m, corrected, f.c.alphaNetForce, s.p, s.gP, s.fcP, f.rhorAUf, f.ghGradRhof,
            s.pic, s.pbc, f.rhorAUfB, f.ghGradRhofB, f.netForce, f.rm[0], f.rm[1], f.rm[2]
        );
        kFluidUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, f.netForce, s.U);
        kEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub, 0);
        s.updateFlowOuts();
        s.forceU();
        kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);
        if (tr)
        {
            // thermo.correctRho(psi*(p - p0)) is zero (Boussinesq); correctDensity
            kFluidCorrectRho<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, f.rho0, s.phi, s.phiB, f.rho, f.dcB, f.rho00
            );
        }

        // continuity errors: (domainIntegrate(|rho - thermo.rho|), and signed) / mass
        s.zeroAcc();
        kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rho, f.zero, s.acc);
        double mass, dummy;
        s.readAcc(mass, dummy);
        s.zeroAcc();
        kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rho, f.rhoT, s.acc);
        double cl, cg;
        s.readAcc(cl, cg);
        rep->contLocal = cl/mass;
        rep->contGlobal = cg/mass;

        // p = p_rgh + rho*gh + pRef; rho = thermo.rho()
        kFluidP<<<blocks(m.nC), TPB>>>(m.nC, s.p, f.rho, f.gh, f.c.pRef, f.pA);
        kFluidP<<<blocks(m.nB), TPB>>>(m.nB, s.pb, f.rhob, f.ghB, f.c.pRef, f.pAb);
        if (f.c.adjustMass)
        {
            // p += (initialMass - domainIntegrate(thermo.rho))/domainIntegrate(psi);
            // p_rgh = p - rho*gh - pRef; p_rgh.correctBoundaryConditions()
            double mThermo, mPsi;
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.rhoT, f.zero, s.acc);
            s.readAcc(dummy, mThermo);
            kFluidPsi<<<blocks(m.nC), TPB>>>(m.nC, f.th, f.T, f.psi);
            s.zeroAcc();
            kFluidContinuity<<<blocks(m.nC), TPB>>>(m, f.psi, f.zero, s.acc);
            s.readAcc(dummy, mPsi);
            const double dp = (f.c.initialMass - mThermo)/mPsi;
            kFluidAdjustP<<<blocks(m.nC), TPB>>>(m.nC, dp, f.rho, f.gh, f.c.pRef, f.pA, s.p);
            kFluidAdjustP<<<blocks(m.nB), TPB>>>(m.nB, dp, f.rhob, f.ghB, f.c.pRef, f.pAb, nullptr);
            kFluidPEval<<<blocks(m.nB), TPB>>>(m, s.p, f.pGradB, s.pb);
        }
        if (!tr)
        {
            GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, size_t(m.nC)*sizeof(double), cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
        }
        if (tr && f.dpdt)
        {
            // dpdt = fvc::ddt(p). This is the only ddt taken of p, so p's
            // old levels are made here, the first time, as copies of the p
            // just corrected: dpdt is zero after a run's first corrector,
            // and backward has both levels (its full coefficients) from the
            // second on.
            if (!f.pOldMade)
            {
                GS_CUDA(cudaMemcpyAsync(f.pOld, f.pA, dC, cudaMemcpyDeviceToDevice));
                if (bdf) GS_CUDA(cudaMemcpyAsync(f.pOld2, f.pA, dC, cudaMemcpyDeviceToDevice));
                GS_CUDA(cudaMemsetAsync(f.dpdt, 0, dC));
                f.pOldMade = true;
            }
            else
            {
                kFluidDpdt<<<blocks(m.nC), TPB>>>
                (
                    m.nC, rDeltaT, bdf ? f.dcB : DdtCoeffs{1, 1, 0}, f.pA, f.pOld, f.pOld2, f.dpdt
                );
            }
        }
        } // pressure correctors
        s.check();
        const auto t3 = clock::now();
        if (ras)
        {
            gsFluidKEpsilon(s, f, rep);
            s.check();
            rep->tTurbulence = sec(t3, clock::now());
        }
        if (tr)
        {
            f.stepped = true;
            // postSolve: rho = thermo.rho()
            GS_CUDA(cudaMemcpyAsync(f.rho, f.rhoT, dC, cudaMemcpyDeviceToDevice));
            GS_CUDA(cudaMemcpyAsync(f.rhob, f.rhoTb, size_t(m.nB)*sizeof(double), cudaMemcpyDeviceToDevice));
            s.check();
        }
        rep->tMomentum = sec(t0, t1);
        frep->tEnergy = sec(t1, t2);
        rep->tPressure = sec(t2, t3);
        rep->tPSolve = tSolve;
        rep->tPSetup = tSetup;
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

} // namespace

extern "C" {

int gsFluidSetHeat(gsSolver sp, const double* bTRef, const double* q)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid || s.fluid->sp)
        {
            throw std::string("gsFluidSetHeat needs gsFluidInit, without species");
        }
        gsf::State& f = *s.fluid;
        const size_t nB = s.m.nB, nC = s.m.nC;
        if (!f.bTRef) f.bTRef = s.track(dalloc<double>(nB));
        if (!f.hRefB) f.hRefB = s.track(dalloc<double>(nB));
        GS_CUDA(cudaMemcpy(f.bTRef, bTRef, nB*sizeof(double), cudaMemcpyHostToDevice));
        GS_CUDA(cudaMemset(f.hRefB, 0, nB*sizeof(double)));
        if (q)
        {
            if (!f.qSrc) f.qSrc = s.track(dalloc<double>(nC));
            GS_CUDA(cudaMemcpy(f.qSrc, q, nC*sizeof(double), cudaMemcpyHostToDevice));
        }
        else
        {
            f.qSrc = nullptr;
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidIterate(gsSolver sp, gsReport* rep, gsFluidReport* frep)
{
    return gsFluidAdvance(sp, 0, 0, rep, frep);
}

int gsFluidStep(gsSolver sp, const double dt, const double dt0, gsReport* rep, gsFluidReport* frep)
{
    if (!(dt > 0))
    {
        lastError_ = "gsFluidStep: dt must be positive";
        return 1;
    }
    return gsFluidAdvance(sp, 1.0/dt, dt0, rep, frep);
}

int gsFluidCourant(gsSolver sp, double* out)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid)
        {
            throw std::string("gsFluidCourant before gsFluidInit");
        }
        s.zeroAcc();
        kFluidCourant<<<blocks(s.m.nC), TPB>>>(s.m, s.phi, s.phiB, s.fluid->rho, s.acc);
        s.readAcc(out[1], out[0]);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidGetFields
(
    gsSolver sp, double* U, double* Ub, double* prgh, double* prghB, double* phi,
    double* T, double* Tb, double* p, double* pb, double* rho, double* rhob
)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid)
        {
            throw std::string("gsFluidGetFields before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const DMesh& m = s.m;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        auto down = [](double* hst, const double* d, const size_t n)
        {
            GS_CUDA(cudaMemcpy(hst, d, n*sizeof(double), cudaMemcpyDeviceToHost));
        };
        s.sync();
        down(U, s.U, 3*nC); down(Ub, s.Ub, 3*nB);
        down(prgh, s.p, nC); down(prghB, s.pb, nB);
        down(phi, s.phi, nF); down(phi + nF, s.phiB, nB);
        down(T, f.T, nC); down(Tb, f.Tb, nB);
        down(p, f.pA, nC); down(pb, f.pAb, nB);
        down(rho, f.rho, nC); down(rhob, f.rhob, nB);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsFluidGetTurbulence
(
    gsSolver sp, double* alphat, double* alphatB, double* kB, double* epsB, double* nutB
)
{
    try
    {
        gsSolverImpl& s = *sp;
        if (!s.fluid || !s.fluid->nu)
        {
            throw std::string("gsFluidGetTurbulence without RAS gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        const size_t nC = s.m.nC, nB = s.m.nB;
        auto down = [](double* hst, const double* d, const size_t n)
        {
            GS_CUDA(cudaMemcpy(hst, d, n*sizeof(double), cudaMemcpyDeviceToHost));
        };
        s.sync();
        down(alphat, f.alphat, nC); down(alphatB, f.alphatb, nB);
        down(kB, s.tkb, nB); down(epsB, s.tepsb, nB); down(nutB, s.tnutb, nB);
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

} // extern "C"
