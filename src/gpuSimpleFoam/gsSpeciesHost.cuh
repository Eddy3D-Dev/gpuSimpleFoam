// gpuSimpleFoam: the host side of gpuSpeciesFoam's species.  Included in
// gpuSimple.cu after gsFluidHost.cuh, whose gsFluidAdvance calls
// gsSpeciesOldTime and gsSpeciesSolve when gsSpeciesInit has run.
//
// multicomponentFluid::thermophysicalPredictor is then
//   every solved Yi: fvm::ddt(rho, Yi) + mvConvection->fvmDiv(phi, Yi)
//                    + thermophysicalTransport->divj(Yi) == 0
//   thermo.normaliseY()
//   the energy equation (gsFluidAdvance) with the new composition
//   thermo.correct() with the mixture
// The species do not read each other within a step, so they are swept
// together.

#pragma once

namespace
{

//- The old time level of Y (and the one before it, backward)
void gsSpeciesOldTime(gsSolverImpl& s, gsf::State& f, const bool bdf)
{
    gss::State& sp = *f.sp;
    const size_t n = size_t(sp.N)*s.m.nC*sizeof(double);
    if (bdf && f.stepped)
    {
        GS_CUDA(cudaMemcpyAsync(sp.Y00, sp.Y0, n, cudaMemcpyDeviceToDevice));
    }
    GS_CUDA(cudaMemcpyAsync(sp.Y0, sp.Y, n, cudaMemcpyDeviceToDevice));
    if (bdf && !f.stepped)
    {
        GS_CUDA(cudaMemcpyAsync(sp.Y00, sp.Y0, n, cudaMemcpyDeviceToDevice));
    }
}

//- Jacobi sweeps of all the solved species to OpenFOAM's normalised
//  criterion, each specie stopping at its own sweep (as the three components
//  of U do); the matrices, right-hand sides and strides are the state's
void gsSpeciesJacobi(gsSolverImpl& s, gss::State& sp)
{
    const DMesh& m = s.m;
    const size_t nC = m.nC;
    const int nS = sp.nS;
    const int R = int(sp.ring.size());
    const int maxBatch = R - 1;
    GS_CUDA(cudaMemsetAsync(sp.acc, 0, sp.accHost.size()*sizeof(double)));
    for (int k = 0; k < nS; k++)
    {
        kGatherS<<<blocks(m.nC), TPB>>>
        (
            m.nC, sp.Y + sp.specie[k]*nC, sp.ring[0] + k*nC, sp.acc + 3*k
        );
    }
    const int w = 3*nS;
    const int maxSweep =
        std::min(std::max(sp.YMaxIter, 0), int(sp.accHost.size()/w) - 3);
    std::vector<int> accepted(nS, -1);
    std::vector<double> r0(nS, 0.0), target(nS, 0.0);
    int predicted = 1, left = nS, launched = 0;
    for (int k = 0; k < nS; k++) predicted = std::max(predicted, 1 + sp.prevIters[k]);
    while (left > 0)
    {
        int nb = predicted > launched ? predicted - launched : 2;
        nb = std::min(std::min(nb, maxBatch), maxSweep + 1 - launched);
        for (int i = launched; i < launched + nb; i++)
        {
            for (int k0 = 0; k0 < nS; k0 += GS_SP_CHUNK)
            {
                kJacobiResN<<<blocks(m.nC), TPB>>>
                (
                    m, nS, k0, std::min(GS_SP_CHUNK, nS - k0),
                    sp.offC, sp.offStride, sp.diag, sp.rowSum, sp.dStride,
                    sp.ring[i % R], sp.ring[(i + 1) % R], sp.B, sp.acc, i
                );
            }
        }
        GS_CUDA(cudaMemcpy
        (
            sp.accHost.data() + size_t(w)*launched, sp.acc + size_t(w)*launched,
            size_t(w)*nb*sizeof(double), cudaMemcpyDeviceToHost
        ));
        for (int k = 0; k < nS; k++)
        {
            for (int j = launched; j < launched + nb && accepted[k] < 0; j++)
            {
                const double rj =
                    sp.accHost[size_t(w)*j + 3*k]/(sp.accHost[size_t(w)*j + 3*k + 1] + 1e-20);
                if (j == 0)
                {
                    r0[k] = rj;
                    target[k] = std::max(sp.YTolerance, sp.YRelTol*r0[k]);
                }
                if (rj <= target[k] || j == maxSweep)
                {
                    accepted[k] = j;
                    left--;
                    const int i = sp.specie[k];
                    sp.rInit[i] = r0[k];
                    sp.rFinal[i] = rj;
                    sp.iters[i] = j;
                    sp.prevIters[k] = j;
                    kCopy<<<blocks(m.nC), TPB>>>(m.nC, sp.ring[j % R] + k*nC, sp.Y + i*nC);
                }
            }
        }
        launched += nb;
    }
}

//- The mass-fraction equations: assembly per specie, Jacobi sweeps of all of
//  them to OpenFOAM's normalised criterion (each specie stops at its own
//  sweep, as the three components of U do), the boundary values, normaliseY
void gsSpeciesSolve(gsSolverImpl& s, gsf::State& f)
{
    gss::State& sp = *f.sp;
    const DMesh& m = s.m;
    const size_t nC = m.nC, nB = m.nB;
    const int corrected = s.ctl.laplacianCorrected ? 1 : 0;
    const int nS = sp.nS;
    for (int k = 0; k < nS; k++)
    {
        const int i = sp.specie[k];
        const double* y = sp.Y + i*nC;
        const int limited = sp.limiter[i] == GS_SPECIES_VANLEER ? 1 : 0;
        if (corrected || limited)
        {
            kSpGrad<<<blocks(m.nC), TPB>>>(m, y, sp.Yb + i*nB, sp.gY);
        }
        // DEff = kappa/Cp of the last thermo.correct(): f.ahe
        kSpFaces<<<blocks(m.nF), TPB>>>
        (
            m, corrected, limited, sp.dC, s.phi, f.ahe, sp.gY, y,
            f.hLower, f.hUpper, f.hE
        );
        kSpCells<<<blocks(m.nC), TPB>>>
        (
            m, f.rDeltaT, f.dcA, s.phiB, f.hLower, f.hUpper, f.hE,
            f.rho, f.rho0, f.rho00, sp.Y0 + i*nC, sp.Y00 ? sp.Y00 + i*nC : nullptr,
            sp.offC + k*sp.offStride, sp.diag + k*sp.dStride, sp.rowSum + k*sp.dStride,
            sp.B + k*nC
        );
    }

    gsSpeciesJacobi(s, sp);
    // YiEqn.solve() ends with Yi.correctBoundaryConditions() (zeroGradient)
    for (int k = 0; k < nS; k++)
    {
        const int i = sp.specie[k];
        kSpEvalB<<<blocks(m.nB), TPB>>>(m, sp.Y + i*nC, sp.Yb + i*nB);
    }
    kSpNormalise<<<blocks(m.nC), TPB>>>(m.nC, sp.N, sp.def, sp.Y);
    kSpNormalise<<<blocks(m.nB), TPB>>>(m.nB, sp.N, sp.def, sp.Yb);
}

} // namespace

extern "C" {

int gsSpeciesInit
(
    gsSolver sp_, const gsSpeciesControls* c, const double* Y, const double* Yb,
    const double* dC
)
{
    try
    {
        gsSolverImpl& s = *sp_;
        if (!s.fluid)
        {
            throw std::string("gsSpeciesInit before gsFluidInit");
        }
        gsf::State& f = *s.fluid;
        if (f.sp)
        {
            throw std::string("gsSpeciesInit called twice");
        }
        if (!f.c.transient || !f.c.internalE || f.c.perfectGas || f.c.turbulence)
        {
            throw std::string
            (
                "gsSpeciesInit: species need a transient, laminar gsFluidInit with internal energy"
                " and a constant-density equation of state"
            );
        }
        if (c->nSpecies < 1 || c->defaultSpecie < 0 || c->defaultSpecie >= c->nSpecies)
        {
            throw std::string("gsSpeciesInit: nSpecies and defaultSpecie do not fit");
        }
        const DMesh& m = s.m;
        const size_t nC = m.nC, nB = m.nB, nF = m.nF;
        const int N = c->nSpecies;
        gss::State* sp = new gss::State();
        f.sp = sp;
        sp->c = *c;
        sp->YTolerance = c->YTolerance;
        sp->YRelTol = c->YRelTol;
        sp->YMaxIter = c->YMaxIter;
        sp->N = N;
        sp->def = c->defaultSpecie;
        sp->limiter.assign(c->limiter, c->limiter + N);
        for (int i = 0; i < N; i++)
        {
            if (i == sp->def) continue;
            sp->specie.push_back(i);
            if (sp->limiter[i] == GS_SPECIES_VANLEER) sp->shared = false;
            else if (sp->limiter[i] != GS_SPECIES_UPWIND)
            {
                throw std::string("gsSpeciesInit: unknown limiter");
            }
        }
        sp->nS = int(sp->specie.size());
        sp->c.rho = sp->c.Cp = sp->c.hsRef = sp->c.mu = sp->c.rPr = nullptr;
        sp->c.limiter = nullptr;
        auto alloc = [&s](const size_t n) { return s.track(dalloc<double>(n)); };
        auto up = [](double* d, const double* hst, const size_t n)
        {
            if (n) GS_CUDA(cudaMemcpy(d, hst, n*sizeof(double), cudaMemcpyHostToDevice));
        };
        auto coeffs = [&](const double* h)
        {
            double* d = alloc(N);
            up(d, h, N);
            return d;
        };
        sp->mix.N = N;
        sp->mix.rho = coeffs(c->rho);
        sp->mix.Cp = coeffs(c->Cp);
        sp->mix.hsRef = coeffs(c->hsRef);
        sp->mix.mu = coeffs(c->mu);
        sp->mix.rPr = coeffs(c->rPr);
        sp->mix.base = f.th;
        sp->mix.base.hConstE = c->hConstE ? 1 : 0;
        f.upwindK = c->upwindK ? 1 : 0;
        f.upwindWork = c->upwindWork ? 1 : 0;
        for (int d = 0; d < 3; d++) f.rm[d] = c->rm[d] ? 1 : 0;

        sp->Y = alloc(N*nC); sp->Yb = alloc(N*nB); sp->Y0 = alloc(N*nC);
        if (f.c.backward) sp->Y00 = alloc(N*nC);
        sp->dC = alloc(3*nF); sp->gY = alloc(3*nC);
        up(sp->Y, Y, N*nC); up(sp->Yb, Yb, N*nB); up(sp->dC, dC, 3*nF);

        const int nS = sp->nS;
        const size_t nnz = size_t(s.nnz) - nC;
        const size_t nM = sp->shared ? 1 : std::max(nS, 1);
        sp->offStride = sp->shared ? 0 : nnz;
        sp->dStride = sp->shared ? 0 : nC;
        sp->offC = alloc(nM*nnz); sp->diag = alloc(nM*nC); sp->rowSum = alloc(nM*nC);
        sp->B = alloc(std::max(nS, 1)*nC);
        sp->ring.resize(gsSolverImpl::maxBatch + 1);
        for (double*& r : sp->ring) r = alloc(std::max(nS, 1)*nC);
        const int maxSweeps = std::max(c->YMaxIter, 1) + 3;
        sp->accHost.assign(3*size_t(std::max(nS, 1))*(maxSweeps + 2), 0.0);
        sp->acc = alloc(sp->accHost.size());
        sp->prevIters.assign(nS, 1);
        sp->rInit.assign(N, 0.0); sp->rFinal.assign(N, 0.0); sp->iters.assign(N, 0);

        // mu and kappa/Cp as the thermo has them at the start
        kSpProps<<<blocks(m.nC), TPB>>>(m.nC, sp->mix, sp->Y, f.mu, f.ahe);
        kSpProps<<<blocks(m.nB), TPB>>>(m.nB, sp->mix, sp->Yb, f.mub, f.aheb);
        s.sync();
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsSpeciesGetFields(gsSolver sp_, double* Y, double* Yb)
{
    try
    {
        gsSolverImpl& s = *sp_;
        if (!s.fluid || !s.fluid->sp)
        {
            throw std::string("gsSpeciesGetFields before gsSpeciesInit");
        }
        const gss::State& sp = *s.fluid->sp;
        s.sync();
        GS_CUDA(cudaMemcpy(Y, sp.Y, size_t(sp.N)*s.m.nC*sizeof(double), cudaMemcpyDeviceToHost));
        if (s.m.nB)
        {
            GS_CUDA(cudaMemcpy(Yb, sp.Yb, size_t(sp.N)*s.m.nB*sizeof(double), cudaMemcpyDeviceToHost));
        }
        return 0;
    }
    catch (const std::string& e)
    {
        lastError_ = e;
        return 1;
    }
}

int gsSpeciesGetReport(gsSolver sp_, double* initial, double* final, int* iters)
{
    gsSolverImpl& s = *sp_;
    if (!s.fluid || !s.fluid->sp)
    {
        lastError_ = "gsSpeciesGetReport before gsSpeciesInit";
        return 1;
    }
    const gss::State& sp = *s.fluid->sp;
    for (int k = 0; k < sp.nS; k++)
    {
        const int i = sp.specie[k];
        initial[i] = sp.rInit[i];
        final[i] = sp.rFinal[i];
        iters[i] = sp.iters[i];
    }
    return 0;
}

} // extern "C"
