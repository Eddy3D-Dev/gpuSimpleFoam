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
#include "findRefCell.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "directionMixedFvPatchFields.H"
#include "uniformDimensionedFields.H"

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
    // foamRun's setDeltaT/adjustDeltaT with VoFSolver::maxDeltaT
    const bool adjustTimeStep = runTime.controlDict().lookupOrDefault<Switch>("adjustTimeStep", false);
    const scalar maxCo = runTime.controlDict().lookupOrDefault<scalar>("maxCo", vGreat);
    const scalar maxDeltaTUser =
        runTime.controlDict().found("maxDeltaT")
      ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
      : vGreat;
    const scalar maxAlphaCo =
        adjustTimeStep ? runTime.controlDict().lookup<scalar>("maxAlphaCo") : vGreat;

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
    const bool flow = pimpleDict.lookupOrDefault<Switch>("flow", true);
    int convection = GS_LINEAR_UPWIND;
    if (flow)
    {
        if (pimpleDict.lookupOrDefault<Switch>("momentumPredictor", true))
        {
            refuse("momentumPredictor yes (no, for now)");
        }
        if (pimpleDict.lookupOrDefault<label>("nOuterCorrectors", 1) != 1)
        {
            refuse("nOuterCorrectors other than 1");
        }
        if (pimpleDict.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0) != 0)
        {
            refuse("nNonOrthogonalCorrectors other than 0");
        }
        if (pimpleDict.lookupOrDefault<label>("nCorrectors", 1) > 8)
        {
            refuse("nCorrectors above 8");
        }
        const string lap = entryText(schemesDict.subDict("laplacianSchemes"), "default");
        if (lap != "Gauss linear uncorrected") refuse("laplacianSchemes " + lap + " (Gauss linear uncorrected)");
        const string sng = entryText(schemesDict.subDict("snGradSchemes"), "default");
        if (sng != "uncorrected") refuse("snGradSchemes " + sng + " (uncorrected)");
        const string ip = entryText(schemesDict.subDict("interpolationSchemes"), "default");
        if (ip != "linear") refuse("interpolationSchemes " + ip + " (linear)");
        const dictionary& dd = schemesDict.subDict("divSchemes");
        const string du = entryText(dd, "div(rhoPhi,U)");
        if (du == "Gauss linearUpwind grad(U)") convection = GS_LINEAR_UPWIND;
        else if (du == "Gauss upwind") convection = GS_UPWIND;
        else if (du == "Gauss linear") convection = GS_LINEAR;
        else refuse("div(rhoPhi,U) " + du + " (Gauss linearUpwind grad(U), upwind or linear)");
        const string dv = entryText(dd, "div(((rho*nuEff)*dev2(T(grad(U)))))");
        if (dv != "Gauss linear") refuse("div(((rho*nuEff)*dev2(T(grad(U))))) " + dv + " (Gauss linear)");
        IOdictionary mt
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word st = mt.lookup<word>("simulationType");
        if (st != "laminar") refuse("simulationType " + st + " (laminar, for now)");
        const word lm = mt.optionalSubDict("laminar").lookupOrDefault<word>("model", "Stokes");
        if (lm != "Stokes") refuse("laminar model " + lm + " (Stokes)");
    }

    // -------------------------------------- OpenFOAM's own solver and fields
    solver::load(solverName);
    autoPtr<solver> solverPtr(solver::New(solverName, mesh));

    wordList phases;
    scalar sigma = 0;
    {
        IOdictionary pp
        (
            IOobject("phaseProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        phases = pp.lookup<wordList>("phases");
        if (flow)
        {
            if (pp.isDict("sigma")) refuse("a sigma model (a constant sigma only, for now)");
            ITstream& is = pp.lookup("sigma");
            if (!is[is.size() - 1].isNumber()) refuse("sigma " + entryText(pp, "sigma"));
            sigma = is[is.size() - 1].number();
        }
    }
    volScalarField& alpha1 = mesh.lookupObjectRef<volScalarField>(IOobject::groupName("alpha", phases[0]));
    volScalarField& alpha2 = mesh.lookupObjectRef<volScalarField>(IOobject::groupName("alpha", phases[1]));
    surfaceScalarField& alphaPhi1 =
        mesh.lookupObjectRef<surfaceScalarField>(IOobject::groupName("alphaPhi", phases[0]));
    const surfaceScalarField& phi = mesh.lookupObject<surfaceScalarField>("phi");
    const surfaceScalarField& nHatf = mesh.lookupObject<surfaceScalarField>("nHatf");
    volScalarField& rho = mesh.lookupObjectRef<volScalarField>("rho");
    dimensionedScalar rho1("rho", dimDensity, 0), rho2("rho", dimDensity, 0);
    scalar nu1 = 0, nu2 = 0;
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
        if (flow)
        {
            for (const IOdictionary* pd : {&p1, &p2})
            {
                const word vm = pd->lookupOrDefault<word>("viscosityModel", "constant");
                if (vm != "constant") refuse("viscosityModel " + vm + " (constant)");
            }
            nu1 = dimensionedScalar("nu", dimKinematicViscosity, p1).value();
            nu2 = dimensionedScalar("nu", dimKinematicViscosity, p2).value();
        }
    }
    volVectorField& U = mesh.lookupObjectRef<volVectorField>("U");
    volScalarField& p_rgh = mesh.lookupObjectRef<volScalarField>("p_rgh");
    volScalarField& p = mesh.lookupObjectRef<volScalarField>("p");
    const volScalarField& gh = mesh.lookupObject<volScalarField>("gh");
    const surfaceScalarField& ghf = mesh.lookupObject<surfaceScalarField>("ghf");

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
    std::vector<double> Ub(3*nB, 0.0), prghB(nB, 0.0), ghB(nB, 0.0), ghfAll(nFd + nB), pB(nB), rhoB(nB);
    std::vector<double> p0B(nB, 0.0), ghPB(nB, 0.0);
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
        if (flow)
        {
            const word ut = U.boundaryField()[patchi].type();
            int uType = GS_FIXED_VALUE;
            if (ut == "pressureInletOutletVelocity")
            {
                if
                (
                    gMax(mag(refCast<const directionMixedFvPatchVectorField>
                    (
                        U.boundaryField()[patchi]
                    ).refValue())) != 0
                )
                {
                    refuse("pressureInletOutletVelocity with a tangentialVelocity");
                }
                uType = GS_VOF_PIOV;
            }
            else if (ut != "noSlip" && ut != "fixedValue")
            {
                refuse("patch " + fvp.name() + " with U " + ut
                  + " (noSlip, fixedValue or pressureInletOutletVelocity)");
            }
            const word pt = p_rgh.boundaryField()[patchi].type();
            int pType = GS_ZERO_GRADIENT;
            scalarField p0(fvp.size(), 0.0), ghP(fvp.size(), 0.0);
            if (pt == "prghTotalPressure")
            {
                OStringStream os;
                p_rgh.boundaryField()[patchi].write(os);
                IStringStream is(os.str());
                const dictionary pd(is);
                if
                (
                    pd.lookupOrDefault<word>("rho", "rho") != "rho"
                 || pd.lookupOrDefault<word>("U", "U") != "U"
                 || pd.lookupOrDefault<word>("phi", "phi") != "phi"
                 || pd.lookupOrDefault<word>("psi", "none") != "none"
                )
                {
                    refuse("prghTotalPressure other than with rho, U, phi and psi none");
                }
                pType = GS_FIXED_VALUE;
                p0 = scalarField("p0", p_rgh.dimensions(), pd, fvp.size());
                const uniformDimensionedVectorField& g =
                    mesh.lookupObject<uniformDimensionedVectorField>("g");
                const uniformDimensionedScalarField& hRef =
                    mesh.lookupObject<uniformDimensionedScalarField>("hRef");
                const dimensionedScalar ghRef(- mag(g)*hRef);
                ghP = (g.value() & fvp.Cf()) - ghRef.value();
            }
            else if (pt != "fixedFluxPressure")
            {
                refuse("patch " + fvp.name() + " with p_rgh " + pt + " (fixedFluxPressure or prghTotalPressure)");
            }
            forAll(fvp, i)
            {
                const label b = b0 + i;
                bUType[b] = uType;
                bPType[b] = pType;
                p0B[b] = p0[i];
                ghPB[b] = ghP[i];
            }
        }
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
            prghB[b] = p_rgh.boundaryField()[patchi][i];
            ghB[b] = gh.boundaryField()[patchi][i];
            ghfAll[nFd + b] = ghf.boundaryField()[patchi][i];
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
                Ub[3*b+j] = U.boundaryField()[patchi][i][j];
                bURef[3*b+j] = Ub[3*b+j];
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
            ghfAll[f] = ghf[f];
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
    gm.dCell = dC.data();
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
    ctl.convection = convection;
    ctl.pRefCell = -1;
    ctl.UTolerance = 1e-6;
    ctl.UMaxIter = 1000;
    ctl.pTolerance = 1e-6;
    ctl.pMaxIter = 1000;
    ctl.pSetupInterval = 20;
    ctl.pAdaptFactor = 3;
    ctl.pGpuAmg = 1;
    gsVoFFlowControls fcv;
    std::memset(&fcv, 0, sizeof(fcv));
    if (flow)
    {
        label refCell = -1;
        scalar refValue = 0;
        if (setRefCell(p, p_rgh, pimpleDict, refCell, refValue))
        {
            ctl.pRefCell = refCell;
            fcv.pRefValue = refValue;
        }
        const dictionary& sp = mesh.solution().solverDict("p_rgh");
        ctl.pTolerance = sp.lookup<scalar>("tolerance");
        ctl.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        ctl.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        ctl.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        ctl.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        ctl.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        ctl.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        // gpuAMG by default: far fewer kernel launches and host
        // synchronisations per solve than AmgX's passes
        ctl.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", true);
        const dictionary& sf = mesh.solution().solverDict("p_rghFinal");
        fcv.pTolFinal = sf.lookup<scalar>("tolerance");
        fcv.pRelTolFinal = sf.lookupOrDefault<scalar>("relTol", 0);
        fcv.pMaxIterFinal = sf.lookupOrDefault<label>("maxIter", 1000);
        fcv.rho1 = rho1.value();
        fcv.rho2 = rho2.value();
        fcv.nu1 = nu1;
        fcv.nu2 = nu2;
        fcv.sigma = sigma;
        fcv.nCorr = pimpleDict.lookupOrDefault<label>("nCorrectors", 1);
        // fvMatrix::relaxationFactor(): one outer corrector, the final iteration
        fcv.UEqnRelax =
            mesh.solution().relaxEquation("UFinal") ? mesh.solution().equationRelaxationFactor("UFinal")
          : mesh.solution().relaxEquation("U") ? mesh.solution().equationRelaxationFactor("U")
          : 0;
    }

    Info<< gsName << ": " << nC << " cells, " << alpha1.name()
        << ", Gauss interfaceCompression vanLeer " << cAlpha
        << (vc.MULESCorr ? ", semi-implicit MULES (MULESCorr, nAlphaCorr " : ", explicit MULES (nAlphaCorr ") << vc.nAlphaCorr << ", nIter " << vc.nIter
        << ", tolerance " << vc.tol << ")";
    if (flow)
    {
        Info<< ", laminar, sigma " << sigma << ", PISO nCorrectors " << fcv.nCorr
            << (ctl.pRefCell >= 0 ? ", p_rgh reference cell " + Foam::name(ctl.pRefCell) : string("")).c_str();
    }
    else
    {
        Info<< ", the flow fixed (PIMPLE flow no)";
    }
    Info<< nl << endl;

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
    std::vector<double> Uc(3*nC);
    for (label c = 0; c < nC; c++)
    {
        for (direction j = 0; j < 3; j++) Uc[3*c+j] = U[c][j];
    }
    if
    (
        flow
     && (
            gsSetFields(gs, Uc.data(), p_rgh.primitiveField().cdata(), phiAll.data(), Ub.data(), prghB.data())
         || gsVoFFlowInit
            (
                vof, &fcv, gh.primitiveField().cdata(), ghB.data(), ghfAll.data(), prghB.data(),
                p0B.data(), ghPB.data()
            )
        )
    )
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    std::vector<double> ac(nC), prghC(nC), pC(nC), rhoC(nC);
    auto download = [&]()
    {
        if (flow)
        {
            if
            (
                gsVoFGetFlow
                (
                    vof, Uc.data(), Ub.data(), prghC.data(), prghB.data(), phiAll.data(),
                    pC.data(), pB.data(), rhoC.data(), rhoB.data()
                )
            )
            {
                FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
            }
            surfaceScalarField& phiW = const_cast<surfaceScalarField&>(phi);
            for (label c = 0; c < nC; c++)
            {
                U.primitiveFieldRef()[c] = vector(Uc[3*c], Uc[3*c+1], Uc[3*c+2]);
                p_rgh.primitiveFieldRef()[c] = prghC[c];
                p.primitiveFieldRef()[c] = pC[c];
            }
            for (label f = 0; f < nFd; f++) phiW.primitiveFieldRef()[f] = phiAll[f];
            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& fvp = mesh.boundary()[patchi];
                if (!fvp.size()) continue;
                const label b0 = fvp.start() - nFd;
                const label n = fvp.size();
                vectorField uB(n);
                scalarField prB(n), pBp(n), fB(n);
                for (label i = 0; i < n; i++)
                {
                    const label b = b0 + i;
                    uB[i] = vector(Ub[3*b], Ub[3*b+1], Ub[3*b+2]);
                    prB[i] = prghB[b]; pBp[i] = pB[b]; fB[i] = phiAll[nFd + b];
                }
                U.boundaryFieldRef()[patchi] == uB;
                if (isA<fixedFluxPressureFvPatchScalarField>(p_rgh.boundaryField()[patchi]))
                {
                    fixedFluxPressureFvPatchScalarField& ffp =
                        refCast<fixedFluxPressureFvPatchScalarField>(p_rgh.boundaryFieldRef()[patchi]);
                    const scalarField pin(ffp.patchInternalField());
                    ffp.gradient() = (prB - pin)*fvp.deltaCoeffs();
                    ffp == prB;
                }
                else
                {
                    p_rgh.boundaryFieldRef()[patchi] == prB;
                }
                p.boundaryFieldRef()[patchi] == pBp;
                phiW.boundaryFieldRef()[patchi] == fB;
            }
        }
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

    // foamRun's setDeltaT: the solver's own maxDeltaT before the first step
    if (runTime.timeIndex() == 0 && adjustTimeStep && solverPtr->transient())
    {
        const scalar deltaT = min(solverPtr->maxDeltaT(), runTime.functionObjects().maxDeltaT());
        if (deltaT < rootVGreat)
        {
            runTime.setDeltaT(min(runTime.deltaTValue(), deltaT));
        }
    }
    const scalar sumV = gSum(mesh.V().primitiveField());

    const auto tStart = std::chrono::steady_clock::now();
    while (runTime.run())
    {
        // VoFSolver::preSolve: correctCoNum
        {
            double co[4];
            if (gsVoFCourant(vof, co))
            {
                FatalErrorInFunction << "GPU Courant number failed: " << gsLastError() << exit(FatalError);
            }
            const scalar dt = runTime.deltaTValue();
            const scalar CoNum = 0.5*co[0]*dt;
            const scalar alphaCoNum = 0.5*co[1]*dt;
            Info<< "Courant Number mean: " << 0.5*(co[2]/sumV)*dt << " max: " << CoNum << endl;
            Info<< "Interface Courant Number mean: " << 0.5*(co[3]/sumV)*dt << " max: " << alphaCoNum << endl;
            if (adjustTimeStep)
            {
                // basicFluidSolver::maxDeltaT, VoFSolver::maxDeltaT (no fvModels)
                scalar deltaT = min(vGreat, maxDeltaTUser);
                if (maxCo < vGreat && CoNum > small)
                {
                    deltaT = min(deltaT, maxCo/CoNum*dt);
                }
                if (alphaCoNum > small)
                {
                    deltaT = min(deltaT, maxAlphaCo/alphaCoNum*dt);
                }
                deltaT = min(deltaT, runTime.functionObjects().maxDeltaT());
                if (deltaT < rootVGreat)
                {
                    runTime.setDeltaT(min(solver::deltaTFactor*dt, deltaT));
                    Info<< "deltaT = " << runTime.deltaTValue() << endl;
                }
            }
        }
        runTime++;
        Info<< "Time = " << runTime.userTimeName() << nl << endl;
        gsVoFReport rep;
        gsVoFFlowReport frep;
        if
        (
            flow
          ? gsVoFStep(vof, runTime.deltaTValue(), &rep, &frep)
          : gsVoFAlphaStep(vof, runTime.deltaTValue(), &rep)
        )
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
        if (flow)
        {
            for (int k = 0; k < fcv.nCorr; k++)
            {
                Info<< "GPU " << (ctl.pGpuAmg ? "gpuAMG" : "AmgX") << ":  Solving for p_rgh, Initial residual = "
                    << frep.pInitial[k] << ", Final residual = " << frep.pFinal[k]
                    << ", No Iterations " << frep.pIters[k] << nl;
            }
        }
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
