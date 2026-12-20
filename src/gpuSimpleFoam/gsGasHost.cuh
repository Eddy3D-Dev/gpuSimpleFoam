// gpuSimpleFoam: the host side of gpuSpeciesFoam's ideal-gas path.  Included
// at the end of gpuSimple.cu (it uses gpuVoFFoam's pressureInletOutletVelocity
// kernels).
//
// One gsGasStep is one time step of foamRun -solver multicomponentFluid for
// a case without p_rgh, with one outer corrector:
//   prePredictor            correctDensity
//   momentumPredictor       UEqn(rho, phi, rho*nuEff), solved against
//                           -fvc::grad(p) if momentumPredictor
//   thermophysicalPredictor the multivariate convection weights, every solved
//                           Yi, normaliseY, the enthalpy with dpdt,
//                           thermo.correct()
//   pressureCorrector       nCorr times correctPressure (not transonic)
//   postSolve               rho = thermo.rho() = p*psi

#pragma once

namespace
{

//- A limited scheme's weights for one scalar (its own limiter)
void gsGasScalarWeights
(
    gsSolverImpl& s, gss::State& sp, const int kind, const double k,
    const double* x, const double* xb, double* w
)
{
    const DMesh& m = s.m;
    gsg::State& g = *sp.gas;
    if (kind == GS_GAS_LIMITED_LINEAR || kind == GS_GAS_VANLEER)
    {
        kGasFill<<<blocks(m.nF), TPB>>>(m.nF, 1e300, g.lim);
        kGasGrad<<<blocks(m.nC), TPB>>>(m, x, xb, sp.gY);
        kGasLimMin<<<blocks(m.nF), TPB>>>
        (
            m, kind, 2.0/std::max(k, 2.220446049250313e-16), sp.dC, s.phi, x, sp.gY, g.lim
        );
    }
    kGasWeights<<<blocks(m.nF), TPB>>>(m, kind, s.phi, g.lim, w);
}

int gsGasAdvance(gsSolver sp_, const double dt, gsReport* rep, gsFluidReport* frep)
{
    using clock = std::chrono::steady_clock;
    auto sec = [](clock::time_point a, clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    };
    try
    {
        gsSolverImpl& s = *sp_;
        if (!s.fluid || !s.fluid->sp || !s.fluid->sp->gas)
        {
            throw std::string("gsGasStep before gsGasInit");
        }
        gsf::State& f = *s.fluid;
        gss::State& sp = *f.sp;
        gsg::State& g = *sp.gas;
        const DMesh& m = s.m;
        const gsControls& ctl = s.ctl;
        std::memset(rep, 0, sizeof(gsReport));
        std::memset(frep, 0, sizeof(gsFluidReport));
        const int corrected = ctl.laplacianCorrected ? 1 : 0;
        const size_t nC = m.nC, nB = m.nB;
        const size_t dC = nC*sizeof(double), dB = nB*sizeof(double);
        const double rDeltaT = 1.0/dt;
        f.rDeltaT = rDeltaT;
        const int N = sp.N, nS = sp.nS;
        const auto t0 = clock::now();

        // ------------------------------------------------ the old time level
        GS_CUDA(cudaMemcpyAsync(f.rho0, f.rho, dC, cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.U0, s.U, 3*dC, cudaMemcpyDeviceToDevice));
        if (m.nF > 0) GS_CUDA(cudaMemcpyAsync(f.phi0, s.phi, size_t(m.nF)*sizeof(double), cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.h0, f.h, dC, cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(f.K0, f.K, dC, cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(g.pOld, s.p, dC, cudaMemcpyDeviceToDevice));
        GS_CUDA(cudaMemcpyAsync(sp.Y0, sp.Y, N*dC, cudaMemcpyDeviceToDevice));

        // prePredictor: correctDensity
        kFluidCorrectRho<<<blocks(m.nC), TPB>>>(m, rDeltaT, f.rho0, s.phi, s.phiB, f.rho);

        // ------------------------------------------------ momentum
        // rho*nuEff = rho*(mu/thermo.rho()), thermo.rho() = p*psi
        kGasRho<<<blocks(m.nC), TPB>>>(m.nC, s.p, g.psi, f.rhoT);
        kGasRho<<<blocks(m.nB), TPB>>>(m.nB, s.pb, g.psib, f.rhoTb);
        kFluidMuEff<<<blocks(m.nC), TPB>>>(m.nC, f.rho, f.mu, f.rhoT, s.u.nuC);
        kFluidMuEff<<<blocks(m.nB), TPB>>>(m.nB, f.rhob, f.mub, f.rhoTb, s.u.nuB);
        kGradVec<<<blocks(m.nC), TPB>>>(m, s.U, s.Ub, s.G);
        kGradUBoundary<<<blocks(m.nB), TPB>>>(m, s.U, s.Ub, s.G, s.Gb, 0);
        if (g.c.schemeU == GS_GAS_LIMITED_LINEAR || g.c.schemeU == GS_GAS_VANLEER)
        {
            kGasLimV<<<blocks(m.nF), TPB>>>
            (
                m, g.c.schemeU, 2.0/std::max(g.c.kU, 2.220446049250313e-16), sp.dC, s.phi, s.U, s.G, g.lim
            );
        }
        kGasWeights<<<blocks(m.nF), TPB>>>(m, g.c.schemeU, s.phi, g.lim, g.wU);
        kGasUFaces<<<blocks(m.nF), TPB>>>(m, g.c.schemeU, corrected, g.wU, s.phi, s.G, s.u);
        gsv::kVUBFaces<<<blocks(m.nB), TPB>>>(m, s.phiB, s.phiB, s.U, s.Ub, s.Gb, s.u);
        kUCells<<<blocks(m.nC), TPB>>>(m, ctl, s.phi, s.phiB, s.U, s.u);
        kFluidDdtU<<<blocks(m.nC), TPB>>>(m, rDeltaT, f.rho, f.rho0, f.U0, s.u);
        if (g.c.momentumPredictor)
        {
            // solve(UEqn == -fvc::grad(p))
            kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
            kCellCoeffs<<<blocks(m.nC), TPB>>>(m, s.u.Dk, s.u.upper, s.u.lower, s.offC, s.rowSum);
            gsMomentumSolve(s, rep, ctl.UTolerance, ctl.URelTol);
            gsv::kVEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub);
            kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
            kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);
            if (!f.stepped)
            {
                // K's old level is made when the energy equation first asks
                // for it, after the predictor has set K
                GS_CUDA(cudaMemcpyAsync(f.K0, f.K, dC, cudaMemcpyDeviceToDevice));
            }
        }
        s.sync();
        const auto t1 = clock::now();

        // ------------------------------------------------ species and energy
        // multivariateScheme: one limiter, the smallest over every specie
        // and h, from the fields as they are now
        const int kindY = g.c.schemeY;
        if (kindY == GS_GAS_LIMITED_LINEAR || kindY == GS_GAS_VANLEER)
        {
            const double twoByk = 2.0/std::max(g.c.kY, 2.220446049250313e-16);
            kGasFill<<<blocks(m.nF), TPB>>>(m.nF, 1e300, g.lim);
            for (int i = 0; i < N; i++)
            {
                kGasGrad<<<blocks(m.nC), TPB>>>(m, sp.Y + i*nC, sp.Yb + i*nB, sp.gY);
                kGasLimMin<<<blocks(m.nF), TPB>>>
                (
                    m, kindY, twoByk, sp.dC, s.phi, sp.Y + i*nC, sp.gY, g.lim
                );
            }
            kGasGrad<<<blocks(m.nC), TPB>>>(m, f.h, f.hb, sp.gY);
            kGasLimMin<<<blocks(m.nF), TPB>>>(m, kindY, twoByk, sp.dC, s.phi, f.h, sp.gY, g.lim);
        }
        kGasWeights<<<blocks(m.nF), TPB>>>(m, kindY, s.phi, g.lim, g.w);

        // every solved Yi: the same off-diagonals (one scheme, DEff = kappa/Cp
        // for all), its own boundary coefficients and right-hand side
        if (!corrected)
        {
            kGasSFaces<<<blocks(m.nF), TPB>>>
            (
                m, 0, s.phi, g.w, f.ahe, sp.gY, f.hLower, f.hUpper, f.hE
            );
        }
        for (int k = 0; k < nS; k++)
        {
            const int i = sp.specie[k];
            if (corrected)
            {
                kGasGrad<<<blocks(m.nC), TPB>>>(m, sp.Y + i*nC, sp.Yb + i*nB, sp.gY);
                kGasSFaces<<<blocks(m.nF), TPB>>>
                (
                    m, 1, s.phi, g.w, f.ahe, sp.gY, f.hLower, f.hUpper, f.hE
                );
            }
            kGasSCells<<<blocks(m.nC), TPB>>>
            (
                m, rDeltaT, s.phiB, f.aheb, f.hLower, f.hUpper, f.hE,
                g.yType + i*nB, g.yRef + i*nB, nullptr, nullptr, nullptr,
                f.rho, f.rho0, sp.Y0 + i*nC,
                sp.offC, sp.diag + k*nC, sp.rowSum + k*nC, sp.B + k*nC
            );
        }
        gsSpeciesJacobi(s, sp);
        for (int k = 0; k < nS; k++)
        {
            const int i = sp.specie[k];
            kGasYEval<<<blocks(m.nB), TPB>>>
            (
                m, g.yType + i*nB, g.yRef + i*nB, s.phiB, sp.Y + i*nC, sp.Yb + i*nB
            );
        }
        kSpNormalise<<<blocks(m.nC), TPB>>>(m.nC, N, sp.def, sp.Y);
        kGasNormaliseB<<<blocks(m.nB), TPB>>>(m, N, sp.def, g.yType, g.yRef, s.phiB, sp.Yb);

        // the enthalpy
        kGasHBoundary<<<blocks(m.nB), TPB>>>
        (
            m, g.mix, g.bTType, g.bTRef, s.phiB, sp.Y, sp.Yb, f.T, f.Tb, f.hb,
            g.hVf, g.hRef, g.hGrad
        );
        if (corrected)
        {
            kGasGrad<<<blocks(m.nC), TPB>>>(m, f.h, f.hb, sp.gY);
            kGasSFaces<<<blocks(m.nF), TPB>>>
            (
                m, 1, s.phi, g.w, f.ahe, sp.gY, f.hLower, f.hUpper, f.hE
            );
        }
        kGasSCells<<<blocks(m.nC), TPB>>>
        (
            m, rDeltaT, s.phiB, f.aheb, f.hLower, f.hUpper, f.hE,
            nullptr, nullptr, g.hVf, g.hRef, g.hGrad,
            f.rho, f.rho0, f.h0, s.offC, f.hDiag, f.hRowSum, f.hRhs
        );
        gsGasScalarWeights(s, sp, g.c.schemeK, g.c.kK, f.K, f.Kb, g.wK);
        kGasHSource<<<blocks(m.nC), TPB>>>
        (
            m, rDeltaT, g.c.boundedK, g.wK, s.phi, s.phiB, f.K, f.Kb, f.K0,
            f.rho, f.rho0, g.dpdt, f.hRhs
        );
        gsFluidSolveH(s, f, frep->hInitial, frep->hFinal, frep->hIters);
        kGasHEval<<<blocks(m.nB), TPB>>>(m, g.hVf, g.hRef, g.hGrad, f.h, f.hb);
        kGasThermoCells<<<blocks(m.nC), TPB>>>(m.nC, g.mix, sp.Y, f.h, f.T, g.psi, f.mu, f.ahe);
        kGasThermoB<<<blocks(m.nB), TPB>>>
        (
            m.nB, g.mix, g.bTType, sp.Yb, f.Tb, f.hb, g.psib, f.mub, f.aheb
        );
        s.sync();
        const auto t2 = clock::now();

        // ------------------------------------------------ pressure correctors
        double tSolve = 0, tSetup = 0;
        const int nPiso = std::max(f.c.nCorr, 1);
        for (int piso = 0; piso < nPiso; piso++)
        {
            // rho = thermo.rho()
            kGasRho<<<blocks(m.nC), TPB>>>(m.nC, s.p, g.psi, f.rho);
            kGasRho<<<blocks(m.nB), TPB>>>(m.nB, s.pb, g.psib, f.rhob);
            kHbyA<<<blocks(m.nC), TPB>>>(m, s.u, s.U, s.HbyA);
            kFluidRhoRAU<<<blocks(m.nC), TPB>>>(m.nC, f.rho, s.u.rAU, f.rhorAU);
            kGasPFaces<<<blocks(m.nF), TPB>>>
            (
                m, s.HbyA, f.rho, f.rhorAU, s.phiHbyA, s.gP, f.rhorAUf
            );
            kGasPBFaces<<<blocks(m.nB), TPB>>>
            (
                m, g.bPType, g.bPRef, s.HbyA, s.Ub, f.rhob, s.u.rAU, s.phiB,
                s.pb, s.phiHbyAB, s.pic, s.pbc
            );
            kFluidDdtCorr<<<blocks(m.nF), TPB>>>
            (
                m, rDeltaT, f.rhorAUf, f.rho0, f.U0, f.phi0, s.phiHbyA
            );
            kFluidDdtRho<<<blocks(m.nC), TPB>>>(m, rDeltaT, f.rho, f.rho0, f.ddtRho);
            GS_CUDA(cudaMemcpyAsync(g.pStar, s.p, dC, cudaMemcpyDeviceToDevice));
            kPOffVals<<<blocks(m.nF), TPB>>>(m.nF, s.gP, s.upPos, s.loPos, s.vals);
            for (int corr = 0; corr <= ctl.nNonOrthCorr; corr++)
            {
                const bool fin = piso == nPiso - 1 && corr == ctl.nNonOrthCorr;
                if (corrected)
                {
                    kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
                    kPCorr<<<blocks(m.nF), TPB>>>(m, ctl, f.rhorAU, s.gp, s.p, s.fcP);
                }
                kGasPCells<<<blocks(m.nC), TPB>>>
                (
                    m, rDeltaT, s.gP, s.phiHbyA, s.phiHbyAB, s.fcP, corrected,
                    s.pic, s.pbc, f.ddtRho, g.psi, g.pStar,
                    s.pDiag, s.pDiagFull, s.pB, s.vals, s.diagPos, g.pSrc
                );
                s.sync();
                const double r0 = s.residual(s.pDiagFull, s.gP, s.gP, s.p, 1, 0, s.pB);
                double r = r0;
                int its = 0;
                const double tol = fin ? f.c.pTolFinal : ctl.pTolerance;
                const double relTol = fin ? f.c.pRelTolFinal : ctl.pRelTol;
                const int maxIter = fin ? f.c.pMaxIterFinal : ctl.pMaxIter;
                if (ctl.pGpuAmg)
                {
                    // Solved for the correction: A dp = b - A p from dp = 0,
                    // p += dp. The residual is taken once, from differences
                    // of p, and the conjugate gradients then work on small
                    // numbers down to OpenFOAM's criterion (its normFactor
                    // is the one of the residual above); solving for p
                    // itself stalls three orders above it, on the round-off
                    // of 1e5 Pa.
                    const auto ts = clock::now();
                    const double nf = s.lastNf;
                    const double target = std::max(tol, relTol*r0);
                    if (!s.amg)
                    {
                        s.amg = new gsamg::Solver();
                        s.amg->setup(m.nC, s.nnz, s.rowPtr, s.colIdx, s.vals);
                        rep->pSetups++;
                    }
                    else
                    {
                        s.amg->refresh();
                    }
                    tSetup += sec(ts, clock::now());
                    if (r0 > target)
                    {
                        kGasPResidual<<<blocks(m.nC), TPB>>>
                        (
                            m, rDeltaT, s.gP, s.pic, s.pb, g.psi, g.pStar, s.p, g.pSrc, g.pRes
                        );
                        GS_CUDA(cudaMemsetAsync(g.dp, 0, dC));
                        s.sync();
                        const gsamg::Result res = s.amg->solve(g.pRes, g.dp, target*nf, maxIter);
                        if (!res.finite)
                        {
                            throw std::string("the pressure solve diverged (non-finite residual)");
                        }
                        its = res.iters;
                        r = res.r/nf;
                        kGasAdd<<<blocks(m.nC), TPB>>>(m.nC, g.dp, s.p);
                    }
                    tSolve += sec(ts, clock::now());
                }
                else
                {
                    gsPressureSolve(s, rep, r0, tol, relTol, maxIter, r, its, tSolve, tSetup);
                }
                if (piso < GS_FLUID_MAX_CORR)
                {
                    if (corr == 0) frep->pInitialC[piso] = r0;
                    frep->pFinalC[piso] = r;
                    frep->pItersC[piso] += its;
                }
                kGasPEval<<<blocks(m.nB), TPB>>>(m, g.bPType, s.p, s.pb);
            }
            kFlux<<<blocks(m.nF), TPB>>>(m, s.phiHbyA, s.gP, s.fcP, corrected, s.p, s.phi);
            kBFlux<<<blocks(m.nB), TPB>>>(m, s.phiHbyAB, s.pic, s.pbc, s.p, s.phiB);
            // thermo.correctRho is empty for psiThermo; correctDensity
            kFluidCorrectRho<<<blocks(m.nC), TPB>>>(m, rDeltaT, f.rho0, s.phi, s.phiB, f.rho);

            // continuity errors against thermo.rho() = p*psi with the new p
            kGasRho<<<blocks(m.nC), TPB>>>(m.nC, s.p, g.psi, f.rhoT);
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

            // U = HbyA - rAU*fvc::grad(p)
            kGradSca<<<blocks(m.nC), TPB>>>(m, s.p, s.pb, s.gp);
            kGasUCorrect<<<blocks(m.nC), TPB>>>(m.nC, s.HbyA, s.u.rAU, s.gp, s.U);
            gsv::kVEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub);
            kFluidK<<<blocks(m.nC), TPB>>>(m.nC, s.U, f.K);
            kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);
            if (g.c.dpdt)
            {
                kGasDpdt<<<blocks(m.nC), TPB>>>(m.nC, rDeltaT, s.p, g.pOld, g.dpdt);
            }
        }
        // postSolve: rho = thermo.rho()
        kGasRho<<<blocks(m.nC), TPB>>>(m.nC, s.p, g.psi, f.rho);
        kGasRho<<<blocks(m.nB), TPB>>>(m.nB, s.pb, g.psib, f.rhob);
        f.stepped = true;
        s.sync();
        const auto t3 = clock::now();
        rep->pInitial = frep->pInitialC[0];
        rep->pFinal = frep->pFinalC[0];
        rep->pIters = frep->pItersC[0];
        rep->tMomentum = sec(t0, t1);
        frep->tEnergy = sec(t1, t2);
        rep->tPressure = sec(t2, t3);
        rep->tPSolve = tSolve;
        rep->tPSetup = tSetup;
        (void)dB;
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

int gsGasInit
(
    gsSolver sp_, const gsGasControls* c, const double* Y, const double* Yb,
    const int* yType, const double* yRef, const int* bTType, const double* bTRef,
    const int* bPType, const double* bPRef, const double* dC
)
{
    try
    {
        gsSolverImpl& s = *sp_;
        if (!s.fluid)
        {
            throw std::string("gsGasInit before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        if (f.sp)
        {
            throw std::string("gsGasInit after gsSpeciesInit or twice");
        }
        if (!f.c.transient || f.c.backward || f.c.internalE || f.c.turbulence)
        {
            throw std::string
            (
                "gsGasInit: the gas path needs a transient (Euler), laminar gsFluidInit"
                " with the enthalpy"
            );
        }
        if (c->nSpecies < 1 || c->defaultSpecie < 0 || c->defaultSpecie >= c->nSpecies)
        {
            throw std::string("gsGasInit: nSpecies and defaultSpecie do not fit");
        }
        const DMesh& m = s.m;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        const int N = c->nSpecies;
        gss::State* sp = new gss::State();
        f.sp = sp;
        gsg::State* g = new gsg::State();
        sp->gas = g;
        g->c = *c;
        g->c.W = g->c.Tlow = g->c.Thigh = g->c.Tcommon = nullptr;
        g->c.highCp = g->c.lowCp = g->c.As = g->c.Ts = nullptr;
        sp->YTolerance = c->YTolerance;
        sp->YRelTol = c->YRelTol;
        sp->YMaxIter = c->YMaxIter;
        sp->N = N;
        sp->def = c->defaultSpecie;
        sp->limiter.assign(N, 0);
        for (int i = 0; i < N; i++)
        {
            if (i != sp->def) sp->specie.push_back(i);
        }
        sp->nS = int(sp->specie.size());
        const int nS = sp->nS;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        auto up = [](double* d, const double* hst, const size_t n)
        {
            if (n) GS_CUDA(cudaMemcpy(d, hst, n*sizeof(double), cudaMemcpyHostToDevice));
        };
        auto coeffs = [&](const double* h, const size_t n)
        {
            double* d = alloc(n);
            up(d, h, n);
            return d;
        };
        auto icoeffs = [&](const int* h, const size_t n)
        {
            int* d = s.track(dalloc<int>(n));
            if (n) GS_CUDA(cudaMemcpy(d, h, n*sizeof(int), cudaMemcpyHostToDevice));
            return d;
        };
        g->mix.N = N;
        g->mix.W = coeffs(c->W, N);
        g->mix.Tlow = coeffs(c->Tlow, N);
        g->mix.Thigh = coeffs(c->Thigh, N);
        g->mix.Tcommon = coeffs(c->Tcommon, N);
        g->mix.hi = coeffs(c->highCp, 7*size_t(N));
        g->mix.lo = coeffs(c->lowCp, 7*size_t(N));
        g->mix.As = coeffs(c->As, N);
        g->mix.Ts = coeffs(c->Ts, N);
        g->mix.RR = c->RR;
        g->mix.Tstd = c->Tstd;
        g->mix.tol = f.c.Ttol;
        g->mix.maxIter = f.c.TmaxIter;
        // coefficientWilkeMulticomponentMixture::transportMixtureType's
        // constructor: M_i = specieThermos[i].W(),
        // A_ij = (4/sqrt(2.0))*sqrt(1 + M_i/M_j), B_ij = sqrt(M_j/M_i), i != j
        g->mix.wilke = c->wilke ? 1 : 0;
        g->mix.A = g->mix.B = nullptr;
        if (g->mix.wilke)
        {
            std::vector<double> A(size_t(N)*N, 0.0), B(size_t(N)*N, 0.0);
            for (int i = 0; i < N; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    if (i != j)
                    {
                        A[size_t(i)*N + j] = ((4/std::sqrt(2.0))*std::sqrt(1 + c->W[i]/c->W[j]));
                        B[size_t(i)*N + j] = std::sqrt(c->W[j]/c->W[i]);
                    }
                }
            }
            g->mix.A = coeffs(A.data(), A.size());
            g->mix.B = coeffs(B.data(), B.size());
        }

        g->bTType = icoeffs(bTType, nB); g->bPType = icoeffs(bPType, nB);
        g->yType = icoeffs(yType, N*nB);
        g->bTRef = coeffs(bTRef, nB); g->bPRef = coeffs(bPRef, nB);
        g->yRef = coeffs(yRef, N*nB);
        g->psi = alloc(nC); g->psib = alloc(nB); g->pOld = alloc(nC);
        g->dpdt = alloc(nC); g->pStar = alloc(nC);
        g->pSrc = alloc(nC); g->pRes = alloc(nC); g->dp = alloc(nC);
        g->lim = alloc(nF); g->w = alloc(nF); g->wK = alloc(nF); g->wU = alloc(nF);
        g->hVf = alloc(nB); g->hRef = alloc(nB); g->hGrad = alloc(nB);

        sp->Y = alloc(N*nC); sp->Yb = alloc(N*nB); sp->Y0 = alloc(N*nC);
        sp->dC = alloc(3*nF); sp->gY = alloc(3*nC);
        up(sp->Y, Y, N*nC); up(sp->Yb, Yb, N*nB); up(sp->dC, dC, 3*nF);
        // one set of off-diagonals, a diagonal and a right-hand side per specie
        const size_t nnz = size_t(s.nnz) - nC;
        sp->shared = true;
        sp->offStride = 0;
        sp->dStride = nC;
        sp->offC = alloc(nnz);
        sp->diag = alloc(std::max(nS, 1)*nC); sp->rowSum = alloc(std::max(nS, 1)*nC);
        sp->B = alloc(std::max(nS, 1)*nC);
        sp->ring.resize(gsSolverImpl::nRing);
        for (double*& r : sp->ring) r = alloc(std::max(nS, 1)*nC);
        const int maxSweeps = std::max(c->YMaxIter, 1) + 3;
        // one JStop state slot per specie, then the residual slots
        sp->accHost.assign
        (
            size_t(std::max(nS, 1)) + 3*size_t(std::max(nS, 1))*(maxSweeps + 2), 0.0
        );
        sp->acc = alloc(sp->accHost.size());
        sp->prevIters.assign(nS, 1);
        sp->rInit.assign(N, 0.0); sp->rFinal.assign(N, 0.0); sp->iters.assign(N, 0);

        // gsSetFields evaluates U's boundary with the core's conditions,
        // which do not know pressureInletOutletVelocity: evaluate it as
        // OpenFOAM does when the momentum matrix is first built (from the
        // flux and the cell values), and K with it
        gsv::kVEvalU<<<blocks(m.nB), TPB>>>(m, s.phiB, s.U, s.Ub);
        kFluidK<<<blocks(m.nB), TPB>>>(m.nB, s.Ub, f.Kb);

        // psi, mu and kappa/Cp as the thermo has them at the start
        kGasProps<<<blocks(m.nC), TPB>>>(m.nC, g->mix, sp->Y, f.T, g->psi, f.mu, f.ahe);
        kGasProps<<<blocks(m.nB), TPB>>>(m.nB, g->mix, sp->Yb, f.Tb, g->psib, f.mub, f.aheb);
        s.sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsGasStep(gsSolver sp, const double dt, gsReport* rep, gsFluidReport* frep)
{
    if (!(dt > 0))
    {
        lastError_ = "gsGasStep: dt must be positive";
        return 1;
    }
    return gsGasAdvance(sp, dt, rep, frep);
}

} // extern "C"
