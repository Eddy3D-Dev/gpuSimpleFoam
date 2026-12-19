/*---------------------------------------------------------------------------*\
  gpuVoFFoam: foamRun -solver incompressibleVoF with the time step on an
  NVIDIA GPU (experimental)

  OpenFOAM 14's incompressibleVoF module (two-phase volume of fluid,
  interFoam's algorithm).  The case is read and set up by OpenFOAM's own
  solver object (alpha, phi, nHatf, the mixture exactly as foamRun makes
  them), then every time step's phase-fraction transport runs on the GPU in
  libgpuSimple, and the fields come back to be written by OpenFOAM.

  So far: the phase fraction alone in a given flow (PIMPLE flow no):
  explicit or semi-implicit (MULESCorr) MULES with Gauss
  interfaceCompression vanLeer, Euler, fixed time steps.  Anything else is refused by name at start-up.

  This file is part of gpuSimpleFoam, GPL-3.0-or-later, like OpenFOAM.
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "IOdictionary.H"
#include "OStringStream.H"
#include "Switch.H"
#include "solver.H"
#include "emptyFvPatch.H"
#include "mixedFvPatchFields.H"

#include "gpuSimple.h"

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

using namespace Foam;

namespace
{

const char* const gsName = "gpuVoFFoam";
const char* const gsMatrix =
    "https://github.com/dhanninacs/gpuSimpleFoam#gpuvoffoam-volume-of-fluid-experimental";

//- An entry's tokens joined by single spaces (the key, else "default")
string entryText(const dictionary& d, const word& key)
{
    const word k = d.found(key) ? key : word("default");
    if (!d.found(k))
    {
        return string("");
    }
    ITstream& is = d.lookup(k);
    OStringStream os;
    forAll(is, i)
    {
        if (i) os << ' ';
        os << is[i];
    }
    return os.str();
}

void refuse(const string& what)
{
    FatalErrorInFunction
        << gsName << " does not support " << what.c_str() << nl
        << "The support matrix in its README lists what it covers:" << nl
        << "    " << gsMatrix << nl
        << "Use foamRun -solver incompressibleVoF for this case."
        << exit(FatalError);
}

//- A dictionary file's top-level entries other than FoamFile, if it exists
bool hasEntries(const Time& runTime, const fileName& dir, const word& name)
{
    const fileName f(runTime.path()/dir/name);
    if (!isFile(f))
    {
        return false;
    }
    IOdictionary d
    (
        IOobject(name, dir, runTime, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    return d.size() > 0;
}

} // namespace


int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"

    const word solverName
    (
        runTime.controlDict().lookupOrDefault("solver", word::null)
    );
    if (solverName != "incompressibleVoF")
    {
        refuse("solver " + solverName + " (only incompressibleVoF)");
    }
    if (runTime.controlDict().lookupOrDefault<Switch>("adjustTimeStep", false))
    {
        refuse("adjustTimeStep yes (a fixed deltaT only, for now)");
    }

    #include "createMesh.H"

    for (const word f : {"fvModels", "fvConstraints"})
    {
        if (hasEntries(runTime, runTime.constant(), f) || hasEntries(runTime, runTime.system(), f))
        {
            refuse(f + " entries");
        }
    }

    IOdictionary schemesDict
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    IOdictionary solutionDict
    (
        IOobject("fvSolution", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );

    // --------------------------------------------------------- the schemes
    {
        const dictionary& schemes = schemesDict;
        const string ddt = entryText(schemes.subDict("ddtSchemes"), "default");
        if (ddt != "Euler")
        {
            refuse("ddtSchemes " + ddt + " (Euler)");
        }
        const dictionary& gd = schemes.subDict("gradSchemes");
        for (const word k : {"default", "nHat"})
        {
            if (gd.found(k) && entryText(gd, k) != "Gauss linear")
            {
                refuse("gradSchemes " + k + " " + entryText(gd, k) + " (Gauss linear)");
            }
        }
        forAllConstIter(dictionary, gd, iter)
        {
            if (entryText(gd, iter().keyword()) != "Gauss linear")
            {
                refuse("gradSchemes " + iter().keyword() + " " + entryText(gd, iter().keyword()));
            }
        }
    }
    scalar cAlpha = 0;
    {
        const dictionary& dd = schemesDict.subDict("divSchemes");
        ITstream& is = dd.lookup("div(phi,alpha)");
        OStringStream os;
        forAll(is, i) { if (i) os << ' '; os << is[i]; }
        if
        (
            is.size() != 4
         || !is[0].isWord() || is[0].wordToken() != "Gauss"
         || !is[1].isWord() || is[1].wordToken() != "interfaceCompression"
         || !is[2].isWord() || is[2].wordToken() != "vanLeer"
         || !is[3].isNumber()
        )
        {
            refuse("div(phi,alpha) " + os.str() + " (Gauss interfaceCompression vanLeer cAlpha)");
        }
        cAlpha = is[3].number();
    }

    // -------------------------------------------------------- the controls
    const dictionary& pimpleDict = solutionDict.subDict("PIMPLE");
    if (pimpleDict.lookupOrDefault<Switch>("flow", true))
    {
        refuse("PIMPLE flow yes (the phase fraction alone in a given flow, for now: flow no)");
    }

    // -------------------------------------- OpenFOAM's own solver and fields
    solver::load(solverName);
    autoPtr<solver> solverPtr(solver::New(solverName, mesh));

    wordList phases;
    {
        IOdictionary pp
        (
            IOobject("phaseProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        phases = pp.lookup<wordList>("phases");
    }
    volScalarField& alpha1 = mesh.lookupObjectRef<volScalarField>(IOobject::groupName("alpha", phases[0]));
    volScalarField& alpha2 = mesh.lookupObjectRef<volScalarField>(IOobject::groupName("alpha", phases[1]));
    surfaceScalarField& alphaPhi1 =
        mesh.lookupObjectRef<surfaceScalarField>(IOobject::groupName("alphaPhi", phases[0]));
    const surfaceScalarField& phi = mesh.lookupObject<surfaceScalarField>("phi");
    const surfaceScalarField& nHatf = mesh.lookupObject<surfaceScalarField>("nHatf");
    volScalarField& rho = mesh.lookupObjectRef<volScalarField>("rho");
    dimensionedScalar rho1("rho", dimDensity, 0), rho2("rho", dimDensity, 0);
    {
        IOdictionary p1
        (
            IOobject(IOobject::groupName("physicalProperties", phases[0]), runTime.constant(), mesh,
                IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        IOdictionary p2
        (
            IOobject(IOobject::groupName("physicalProperties", phases[1]), runTime.constant(), mesh,
                IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        rho1 = dimensionedScalar("rho", dimDensity, p1);
        rho2 = dimensionedScalar("rho", dimDensity, p2);
    }

    gsVoFControls vc;
    std::memset(&vc, 0, sizeof(vc));
    vc.cAlpha = cAlpha;
    vc.deltaN = (1e-8/pow(average(mesh.V()), 1.0/3.0)).value();
    {
        const dictionary& ac = mesh.solution().solverDict(alpha1.name());
        const word sub = ac.found("nAlphaSubCycles") ? "nAlphaSubCycles" : "nSubCycles";
        if (ac.found(sub) && entryText(ac, sub) != "1")
        {
            refuse(sub + " " + entryText(ac, sub) + " (1, for now)");
        }
        vc.MULESCorr = ac.lookupOrDefault<Switch>("MULESCorr", false) ? 1 : 0;
        vc.solveTol = ac.lookupOrDefault<scalar>("tolerance", 1e-6);
        vc.solveRelTol = ac.lookupOrDefault<scalar>("relTol", 0);
        vc.solveMaxIter = ac.lookupOrDefault<label>("maxIter", 1000);
        vc.solveMinIter = ac.lookupOrDefault<label>("minIter", 0);
        if (ac.lookupOrDefault<Switch>("alphaApplyPrevCorr", false))
        {
            refuse("alphaApplyPrevCorr yes");
        }
        vc.nAlphaCorr = ac.lookupOrDefaultBackwardsCompatible<label>({"nCorrectors", "nAlphaCorr"}, 1);
        const dictionary& mc = ac.optionalSubDict("MULES");
        if (mc.lookupOrDefault<Switch>("globalBounds", false)) refuse("MULES globalBounds yes");
        for (const word k : {"smoothingCoeff", "extremaCoeff", "boundaryExtremaCoeff"})
        {
            if (mc.lookupOrDefault<scalar>(k, 0) != 0) refuse("MULES " + k + " other than 0");
        }
        if (ac.found("MULES"))
        {
            vc.nIter = mc.lookupOrDefault<label>("nIter", 3);
            vc.tol = vc.nIter == 1 ? 0 : mc.lookupOrDefault<scalar>("tolerance", 0);
        }
        else
        {
            vc.nIter = mc.lookupOrDefault<label>("nLimiterIter", 3);
            vc.tol = vc.nIter == 1 ? 0 : mc.lookupOrDefault<scalar>("MULEStolerance", 0);
        }
    }

    // ------------------------------------------------- mesh and boundaries
    const label nC = mesh.nCells();
    const label nFd = mesh.nInternalFaces();
    label nB = 0;
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (fvp.coupled())
        {
            refuse("coupled patch " + fvp.name() + " (" + fvp.type() + ")");
        }
        if (!isA<emptyFvPatch>(fvp) && fvp.type() != "patch" && fvp.type() != "wall")
        {
            refuse("patch " + fvp.name() + " of type " + fvp.type());
        }
        if (mesh.boundary()[patchi].start() - nFd != nB && fvp.size())
        {
            refuse("boundary faces out of patch order");
        }
        nB += fvp.size();
    }
    const vectorField& C = mesh.C();
    std::vector<int> bCell(nB), bUType(nB, GS_FIXED_VALUE), bPType(nB, GS_ZERO_GRADIENT);
    std::vector<int> bAType(nB), bAFix(nB);
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), bD(3*nB), bURef(3*nB, 0.0);
    std::vector<double> bARef(nB, 0.0), alphab(nB), phiAll(nFd + nB), nHatAll(nFd + nB), aPhiAll(nFd + nB);
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!fvp.size()) continue;
        const label b0 = fvp.start() - nFd;
        const fvPatchScalarField& ap = alpha1.boundaryField()[patchi];
        const word at = ap.type();
        int t;
        scalarField ref(fvp.size(), 0.0);
        if (at == "zeroGradient") t = GS_VOF_ZERO_GRADIENT;
        else if (at == "inletOutlet")
        {
            t = GS_VOF_INLET_OUTLET;
            ref = refCast<const mixedFvPatchScalarField>(ap).refValue();
        }
        else if (at == "fixedValue") t = GS_VOF_FIXED_VALUE;
        else
        {
            refuse("patch " + fvp.name() + " with " + alpha1.name() + " " + at
              + " (zeroGradient, inletOutlet or fixedValue)");
            t = 0;
        }
        if (t == GS_VOF_FIXED_VALUE) ref = ap;
        const scalarField deltas(fvp.deltaCoeffs());
        const vectorField pCf(fvp.Cf());
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bAType[b] = t;
            bAFix[b] = ap.fixesValue() ? 1 : 0;
            bARef[b] = ref[i];
            alphab[b] = ap[i];
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            phiAll[nFd + b] = phi.boundaryField()[patchi][i];
            nHatAll[nFd + b] = nHatf.boundaryField()[patchi][i];
            aPhiAll[nFd + b] = alphaPhi1.boundaryField()[patchi][i];
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
            }
        }
    }
    std::vector<int> owner(nFd), neighbour(nFd);
    std::vector<double> Sf(3*nFd), fWeights(nFd), fMagSf(nFd), fNonOrthDelta(nFd);
    std::vector<double> corr(3*nFd), dO(3*nFd), dN(3*nFd), dC(3*nFd);
    {
        const surfaceVectorField& corrVec = mesh.nonOrthCorrectionVectors();
        const surfaceVectorField& Cf = mesh.Cf();
        for (label f = 0; f < nFd; f++)
        {
            owner[f] = mesh.owner()[f];
            neighbour[f] = mesh.neighbour()[f];
            fWeights[f] = mesh.weights()[f];
            fMagSf[f] = mesh.magSf()[f];
            fNonOrthDelta[f] = mesh.nonOrthDeltaCoeffs()[f];
            phiAll[f] = phi[f];
            nHatAll[f] = nHatf[f];
            aPhiAll[f] = alphaPhi1[f];
            const vector d = C[neighbour[f]] - C[owner[f]];
            for (direction j = 0; j < 3; j++)
            {
                Sf[3*f+j] = mesh.Sf()[f][j];
                corr[3*f+j] = corrVec[f][j];
                dO[3*f+j] = Cf[f][j] - C[owner[f]][j];
                dN[3*f+j] = Cf[f][j] - C[neighbour[f]][j];
                dC[3*f+j] = d[j];
            }
        }
    }
    gsMesh gm;
    std::memset(&gm, 0, sizeof(gm));
    gm.nCells = nC;
    gm.nInternalFaces = nFd;
    gm.nBoundaryFaces = nB;
    gm.owner = owner.data();
    gm.neighbour = neighbour.data();
    gm.weights = fWeights.data();
    gm.Sf = Sf.data();
    gm.magSf = fMagSf.data();
    gm.nonOrthDeltaCoeffs = fNonOrthDelta.data();
    gm.nonOrthCorrectionVectors = corr.data();
    gm.dOwner = dO.data();
    gm.dNeighbour = dN.data();
    gm.V = mesh.V().cdata();
    gm.bCell = bCell.data();
    gm.bSf = bSf.data();
    gm.bMagSf = bMagSf.data();
    gm.bDeltaCoeffs = bDelta.data();
    gm.bUType = bUType.data();
    gm.bPType = bPType.data();
    gm.bD = bD.data();
    gm.bURef = bURef.data();

    gsControls ctl;
    std::memset(&ctl, 0, sizeof(ctl));
    ctl.convection = GS_UPWIND;
    ctl.pRefCell = -1;
    ctl.UTolerance = 1e-6;
    ctl.UMaxIter = 1000;
    ctl.pTolerance = 1e-6;
    ctl.pMaxIter = 1000;
    ctl.pSetupInterval = 20;
    ctl.pAdaptFactor = 3;
    ctl.pGpuAmg = 1;

    Info<< gsName << ": " << nC << " cells, " << alpha1.name()
        << ", Gauss interfaceCompression vanLeer " << cAlpha
        << (vc.MULESCorr ? ", semi-implicit MULES (MULESCorr, nAlphaCorr " : ", explicit MULES (nAlphaCorr ") << vc.nAlphaCorr << ", nIter " << vc.nIter
        << ", tolerance " << vc.tol << "), the flow fixed (PIMPLE flow no)" << nl << endl;

    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    gsVoF vof = gsVoFCreate
    (
        gs, &vc, bAType.data(), bAFix.data(), bARef.data(), dC.data(),
        alpha1.primitiveField().cdata(), alphab.data(), phiAll.data(), nHatAll.data(),
        aPhiAll.data()
    );
    if (!vof)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    std::vector<double> ac(nC);
    auto download = [&]()
    {
        if (gsVoFGet(vof, ac.data(), alphab.data(), aPhiAll.data(), nHatAll.data()))
        {
            FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
        }
        for (label c = 0; c < nC; c++) alpha1.primitiveFieldRef()[c] = ac[c];
        for (label f = 0; f < nFd; f++) alphaPhi1.primitiveFieldRef()[f] = aPhiAll[f];
        surfaceScalarField& nH = const_cast<surfaceScalarField&>(nHatf);
        for (label f = 0; f < nFd; f++) nH.primitiveFieldRef()[f] = nHatAll[f];
        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& fvp = mesh.boundary()[patchi];
            if (!fvp.size()) continue;
            const label b0 = fvp.start() - nFd;
            scalarField aB(fvp.size()), fB(fvp.size()), nB2(fvp.size());
            forAll(fvp, i)
            {
                aB[i] = alphab[b0 + i];
                fB[i] = aPhiAll[nFd + b0 + i];
                nB2[i] = nHatAll[nFd + b0 + i];
            }
            alpha1.boundaryFieldRef()[patchi] == aB;
            alphaPhi1.boundaryFieldRef()[patchi] == fB;
            nH.boundaryFieldRef()[patchi] == nB2;
        }
        // twoPhaseSolver: alpha2 = 1 - alpha1; the mixture's density
        alpha2 == scalar(1) - alpha1;
        rho == alpha1*rho1 + alpha2*rho2;
    };

    const auto tStart = std::chrono::steady_clock::now();
    while (runTime.run())
    {
        runTime++;
        Info<< "Time = " << runTime.userTimeName() << nl << endl;
        gsVoFReport rep;
        if (gsVoFAlphaStep(vof, runTime.deltaTValue(), &rep))
        {
            FatalErrorInFunction << "GPU time step failed: " << gsLastError() << exit(FatalError);
        }
        if (vc.MULESCorr)
        {
            Info<< "GPU Jacobi:  Solving for " << alpha1.name() << ", Initial residual = " << rep.solveInitial
                << ", Final residual = " << rep.solveFinal << ", No Iterations " << rep.solveIters << nl;
        }
        Info<< "Phase-1 volume fraction = " << rep.volume/gSum(mesh.V())
            << "  Min(" << alpha1.name() << ") = " << rep.alphaMin
            << "  Max(" << alpha1.name() << ") = " << rep.alphaMax
            << "  MULES limiter iterations " << rep.limiterIters << nl;
        if (runTime.writeTime())
        {
            download();
            runTime.write();
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        Info<< "ExecutionTime = " << el << " s  ClockTime = " << label(el + 0.5) << " s" << nl << endl;
    }
    gsVoFDestroy(vof);
    gsDestroy(gs);

    Info<< "End" << nl << endl;
    return 0;
}
