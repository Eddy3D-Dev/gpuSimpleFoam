/*---------------------------------------------------------------------------*\
  gpuSpeciesFoam: foamRun -solver multicomponentFluid with the time step on
  an NVIDIA GPU

  OpenFOAM 14's `multicomponentFluid` module for inert species in a closed
  box: heRhoThermo, multicomponentMixture (the mixture by coefficients),
  const transport, hConst or eConst, rhoConst, sensibleInternalEnergy (or
  sensibleEnthalpy with hConst, with the thermo's dpdt), laminar,
  unityLewisFourier, transient (Euler or backward, PISO correctors), with the
  mass fractions' div(phi,Yi_h) Gauss multivariateIndependent and upwind or
  vanLeer per specie. The default specie is not solved (1 - the sum of the
  others), as in OpenFOAM.

  The case is read and set up by OpenFOAM's own `multicomponentFluid` solver
  object (thermo, the mass fractions, p, p_rgh, rho, phi, netForce, gh, ghf
  exactly as foamRun makes them), then every time step (momentum, mass
  fractions, energy, buoyant pressure correctors) runs on the GPU in
  libgpuSimple, and the fields come back to be written by OpenFOAM. The
  momentum, energy and pressure kernels are gpuFluidFoam's.

  Anything else is refused by name at start-up.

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
#include "uniformDimensionedFields.H"
#include "findRefCell.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "thermodynamicConstants.H"
#include "fvcSurfaceIntegrate.H"
#include "mixedFvPatchFields.H"
#include "directionMixedFvPatchFields.H"
#include "DynamicList.H"

#include "gpuSimple.h"

#include <chrono>
#include <cstdlib>
#include <sstream>
#include <cstring>
#include <string>
#include <vector>

using namespace Foam;

namespace
{

const char* const gsName = "gpuSpeciesFoam";
const char* const gsMatrix =
    "https://github.com/dhanninacs/gpuSimpleFoam#gpuspeciesfoam-species-experimental";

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
        << "Use foamRun -solver multicomponentFluid for this case."
        << exit(FatalError);
}

void notice(const char* tag, const string& what)
{
    Info<< "[" << tag << "] " << what.c_str() << endl;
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

//- A patch field's entries, as it writes them
dictionary patchFieldDict(const fvPatchScalarField& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}

void requireWord(const dictionary& d, const word& key, const word& want, const string& where)
{
    const word got = d.lookup<word>(key);
    if (got != want)
    {
        refuse(where + " " + key + " " + got + " (only " + want + ")");
    }
}

} // namespace

#include "gasPath.H"


int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"

    const word solverName
    (
        runTime.controlDict().lookupOrDefault("solver", word::null)
    );
    if (solverName != "multicomponentFluid")
    {
        refuse("solver " + solverName + " (only multicomponentFluid)");
    }

    #include "createMesh.H"

    // the ideal-gas mixture without buoyancy has its own path (gasPath.H)
    {
        IOdictionary physType
        (
            IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        if (physType.subDict("thermoType").lookup<word>("type") == "hePsiThermo")
        {
            return gasMain(runTime, mesh, solverName);
        }
    }
    if (!isFile(runTime.timePath()/"p_rgh"))
    {
        refuse("a case without p_rgh (no buoyancy) with heRhoThermo (hePsiThermo has that path)");
    }

    // ---------------------------------------------------------------- refusals
    IOdictionary schemes
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    const string ddtScheme = entryText(schemes.subDict("ddtSchemes"), "default");
    if (ddtScheme != "Euler" && ddtScheme != "backward")
    {
        refuse("ddtSchemes " + ddtScheme + " (Euler or backward: transient runs only, for now)");
    }
    const bool backward = ddtScheme == "backward";
    {
        const dictionary& d = schemes.subDict("ddtSchemes");
        forAllConstIter(dictionary, d, iter)
        {
            if (iter().keyword() != "default")
            {
                refuse("ddtSchemes " + iter().keyword() + " (the default only)");
            }
        }
    }
    IOdictionary phys
    (
        IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    const wordList species(phys.lookupOrDefault<wordList>("species", wordList()));
    if (species.size() < 2)
    {
        refuse
        (
            "physicalProperties with " + Foam::name(species.size())
          + " species (two or more: a default specie and at least one to solve)"
        );
    }
    if (backward)
    {
        // foamRun would read the old-old levels it finds and take a full
        // backward step at once; the GPU keeps none across a restart
        wordList olds(species);
        olds.append("U");
        forAll(olds, i)
        {
            if (isFile(runTime.timePath()/word(olds[i] + "_0")))
            {
                refuse
                (
                    "a backward restart from old time levels (" + olds[i] + "_0 in "
                  + runTime.name() + "); without the *_0 files foamRun and " + gsName
                  + " both restart with backward's first step"
                );
            }
        }
    }
    // foamRun's setDeltaT/adjustDeltaT with basicFluidSolver::maxDeltaT
    const bool adjustTimeStep =
        runTime.controlDict().lookupOrDefault<Switch>("adjustTimeStep", false);
    const scalar maxCo = runTime.controlDict().lookupOrDefault<scalar>("maxCo", vGreat);
    const scalar maxDeltaTUser =
        runTime.controlDict().found("maxDeltaT")
      ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
      : vGreat;

    // --------------------------------------------------------------- thermo
    bool hConst = false;
    bool enthalpy = false;
    {
        const dictionary& tt = phys.subDict("thermoType");
        requireWord(tt, "type", "heRhoThermo", "thermoType");
        requireWord(tt, "mixture", "multicomponentMixture", "thermoType");
        requireWord(tt, "transport", "const", "thermoType");
        const word th = tt.lookup<word>("thermo");
        if (th != "hConst" && th != "eConst")
        {
            refuse("thermoType thermo " + th + " (hConst or eConst)");
        }
        hConst = th == "hConst";
        requireWord(tt, "equationOfState", "rhoConst", "thermoType");
        requireWord(tt, "specie", "specie", "thermoType");
        const word en = tt.lookup<word>("energy");
        if (en == "sensibleEnthalpy" && !hConst)
        {
            refuse("thermoType energy sensibleEnthalpy with eConst (with hConst only)");
        }
        else if (en != "sensibleInternalEnergy" && en != "sensibleEnthalpy")
        {
            refuse
            (
                "thermoType energy " + en + " with heRhoThermo (sensibleInternalEnergy"
                " or sensibleEnthalpy)"
            );
        }
        enthalpy = en == "sensibleEnthalpy";
    }
    const word heName(enthalpy ? "h" : "e");
    const label N = species.size();
    const word defaultName
    (
        phys.found("defaultSpecie")
      ? phys.lookup<word>("defaultSpecie")
      : phys.lookupOrDefault<word>("inertSpecie", word::null)
    );
    label defaultSpecie = -1;
    forAll(species, i)
    {
        if (species[i] == defaultName) defaultSpecie = i;
    }
    if (defaultSpecie < 0)
    {
        refuse("physicalProperties without a defaultSpecie among its species");
    }
    std::vector<double> sRho(N), sCp(N), sHsRef(N), sMu(N), sRPr(N);
    scalar Tref = constant::thermodynamic::Tstd;
    forAll(species, i)
    {
        if (!phys.isDict(species[i]))
        {
            refuse("the specie " + species[i] + " without its dictionary in physicalProperties");
        }
        const dictionary& sd = phys.subDict(species[i]);
        if (sd.subDict("specie").found("massFraction"))
        {
            refuse("specie massFraction (" + species[i] + ")");
        }
        const dictionary& td = sd.subDict("thermodynamics");
        const dictionary& trd = sd.subDict("transport");
        if (trd.found("kappa"))
        {
            refuse("constTransport with kappa (only a constant Pr), specie " + species[i]);
        }
        sRho[i] = sd.subDict("equationOfState").lookup<scalar>("rho");
        sCp[i] = td.lookup<scalar>(hConst ? "Cp" : "Cv");
        sHsRef[i] = td.lookupOrDefault<scalar>(hConst ? "hsRef" : "esRef", 0);
        sMu[i] = trd.lookup<scalar>("mu");
        sRPr[i] = 1.0/trd.lookup<scalar>("Pr");
        if (i == 0)
        {
            // the mixture starts as Y[0]*specieThermos[0] and keeps its Tref
            Tref = td.lookupOrDefault<scalar>("Tref", constant::thermodynamic::Tstd);
        }
    }

    // --------------------------------------------------------------- schemes
    {
        const dictionary& d = schemes.subDict("gradSchemes");
        forAllConstIter(dictionary, d, iter)
        {
            if (entryText(d, iter().keyword()) != "Gauss linear")
            {
                refuse("gradSchemes " + iter().keyword() + " " + entryText(d, iter().keyword()) + " (Gauss linear)");
            }
        }
        if (entryText(d, "default") != "Gauss linear")
        {
            refuse("gradSchemes default " + entryText(d, "default") + " (Gauss linear)");
        }
    }
    bool boundedU = false, boundedK = false, upwindK = false, upwindWork = false;
    int convectionU = GS_UPWIND;
    std::vector<int> limiter(N, GS_SPECIES_UPWIND);
    {
        const dictionary& d = schemes.subDict("divSchemes");
        {
            // upwind, or linearUpwind with the gradient scheme of grad(U)
            const string s = entryText(d, "div(phi,U)");
            const string lu = "Gauss linearUpwind grad(U)";
            if (s == lu || s == "bounded " + lu)
            {
                convectionU = GS_LINEAR_UPWIND;
                boundedU = s != lu;
            }
            else if (s == "Gauss upwind" || s == "bounded Gauss upwind")
            {
                boundedU = s != "Gauss upwind";
            }
            else
            {
                refuse
                (
                    "divSchemes div(phi,U) " + s
                  + " (Gauss upwind or Gauss linearUpwind grad(U), bounded or not)"
                );
            }
        }
        {
            const string s = entryText(d, "div(phi,K)");
            if (s == "Gauss linear" || s == "bounded Gauss linear")
            {
                boundedK = s != "Gauss linear";
            }
            else if (s == "Gauss upwind" || s == "bounded Gauss upwind")
            {
                upwindK = true;
                boundedK = s != "Gauss upwind";
            }
            else
            {
                refuse("divSchemes div(phi,K) " + s + " (Gauss linear or Gauss upwind, bounded or not)");
            }
        }
        {
            const string s = entryText(d, "div(((rho*nuEff)*dev2(T(grad(U)))))");
            if (s != "Gauss linear")
            {
                refuse("divSchemes div(((rho*nuEff)*dev2(T(grad(U))))) " + s + " (Gauss linear)");
            }
        }
        // the mass fractions, the energy and its pressure work: one
        // multivariate scheme, a table of limited schemes by field name
        const word mvKey("div(phi,Yi_h)");
        const string full = entryText(d, mvKey);
        if (!d.found(mvKey) && !d.found("default"))
        {
            refuse("divSchemes without div(phi,Yi_h)");
        }
        ITstream& is = d.lookup(d.found(mvKey) ? mvKey : word("default"));
        if (is.size() < 3 || !is[0].isWord() || !is[1].isWord()
         || is[0].wordToken() != "Gauss" || is[1].wordToken() != "multivariateIndependent")
        {
            refuse("divSchemes div(phi,Yi_h) " + full + " (Gauss multivariateIndependent { ... })");
        }
        const word gauss(is), mv(is);
        const dictionary table(is);
        auto tableScheme = [&](const word& field)
        {
            if (!table.found(field))
            {
                refuse("divSchemes div(phi,Yi_h): no scheme for " + field + " in " + full);
            }
            ITstream& ts = table.lookup(field);
            OStringStream os;
            forAll(ts, i)
            {
                if (i) os << ' ';
                os << ts[i];
            }
            return string(os.str());
        };
        forAll(species, i)
        {
            if (i == defaultSpecie) continue;
            const string s = tableScheme(species[i]);
            if (s == "upwind") limiter[i] = GS_SPECIES_UPWIND;
            else if (s == "vanLeer") limiter[i] = GS_SPECIES_VANLEER;
            else refuse("div(phi,Yi_h) " + species[i] + " " + s + " (upwind or vanLeer)");
        }
        if (tableScheme(heName) != "upwind")
        {
            refuse("div(phi,Yi_h) " + heName + " " + tableScheme(heName) + " (upwind)");
        }
        if (!enthalpy)
        {
            // the internal energy's pressure work; the enthalpy has -dpdt
            const string s = tableScheme("(p|rho)");
            if (s == "upwind") upwindWork = true;
            else if (s != "linear") refuse("div(phi,Yi_h) (p|rho) " + s + " (upwind or linear)");
        }
    }
    int laplacianCorrected = 0;
    {
        const dictionary& ld = schemes.subDict("laplacianSchemes");
        const dictionary& sd = schemes.subDict("snGradSchemes");
        const dictionary& id = schemes.subDict("interpolationSchemes");
        for (const dictionary* dp : {&ld, &sd, &id})
        {
            forAllConstIter(dictionary, *dp, iter)
            {
                if (iter().keyword() != "default")
                {
                    refuse(dp->dictName() + " " + iter().keyword() + " (the default only)");
                }
            }
        }
        const string l = entryText(ld, "default");
        const string s = entryText(sd, "default");
        if (l == "Gauss linear corrected" && s == "corrected") laplacianCorrected = 1;
        else if (l == "Gauss linear uncorrected" && s == "uncorrected") laplacianCorrected = 0;
        else refuse("laplacianSchemes " + l + " with snGradSchemes " + s);
        if (entryText(id, "default") != "linear")
        {
            refuse("interpolationSchemes " + entryText(id, "default"));
        }
    }

    // ------------------------------------------------- models and controls
    {
        IOdictionary mt
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word st = mt.lookup<word>("simulationType");
        if (st != "laminar")
        {
            refuse("simulationType " + st + " (laminar only, for now)");
        }
        if (mt.found("laminar") && mt.subDict("laminar").lookupOrDefault<word>("model", "Stokes") != "Stokes")
        {
            refuse("laminar model " + mt.subDict("laminar").lookup<word>("model"));
        }
    }
    if (isFile(runTime.path()/runTime.constant()/"thermophysicalTransport"))
    {
        IOdictionary tt
        (
            IOobject("thermophysicalTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        if (tt.found("laminar") && tt.subDict("laminar").lookup<word>("model") != "unityLewisFourier")
        {
            refuse
            (
                "laminar thermophysical transport " + tt.subDict("laminar").lookup<word>("model")
              + " (unityLewisFourier)"
            );
        }
    }
    for (const word f : {"reactionProperties", "combustionProperties"})
    {
        if (isFile(runTime.path()/runTime.constant()/f))
        {
            IOdictionary rd
            (
                IOobject(f, runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
            );
            for (const word key : {"reactionModel", "combustionModel"})
            {
                if (rd.found(key) && rd.lookup<word>(key) != "none")
                {
                    refuse(key + " " + rd.lookup<word>(key) + " (inert species only: none)");
                }
            }
        }
    }
    if (hasEntries(runTime, runTime.constant(), "fvModels")) refuse("fvModels");
    if (hasEntries(runTime, runTime.system(), "fvModels")) refuse("fvModels");
    if (hasEntries(runTime, runTime.system(), "fvConstraints")) refuse("fvConstraints");
    if (hasEntries(runTime, runTime.constant(), "MRFProperties")) refuse("MRF");
    if (isFile(runTime.path()/runTime.constant()/"dynamicMeshDict")) refuse("a moving or changing mesh");

    const dictionary& pimpleDict = mesh.solution().subDict("PIMPLE");
    if (pimpleDict.lookupOrDefault<label>("nOuterCorrectors", 1) != 1) refuse("nOuterCorrectors > 1");
    const label nCorr = pimpleDict.lookupOrDefault<label>("nCorrectors", 1);
    if (nCorr < 1) refuse("nCorrectors < 1");
    if (nCorr > GS_FLUID_MAX_CORR) refuse("nCorrectors > " + Foam::name(label(GS_FLUID_MAX_CORR)));
    if (pimpleDict.lookupOrDefault<Switch>("transonic", false)) refuse("transonic");
    if (pimpleDict.lookupOrDefault<Switch>("consistent", false)) refuse("consistent");
    if (!pimpleDict.lookupOrDefault<Switch>("momentumPredictor", true)) refuse("momentumPredictor no");
    if (pimpleDict.lookupOrDefault<Switch>("hydrostaticInitialisation", false))
    {
        refuse("hydrostaticInitialisation");
    }
    if (pimpleDict.found("residualControl"))
    {
        notice("ignored", "PIMPLE residualControl: the run goes to endTime");
    }
    for (const word f : {"rho", "p", "p_rgh", "p_rghFinal"})
    {
        if (mesh.solution().relaxField(f) && mesh.solution().fieldRelaxationFactor(f) != 1)
        {
            refuse("field relaxation of " + f);
        }
    }
    // one outer corrector, which is the final iteration: fvMatrix::relax()
    // takes the factor of <name>Final where there is one, else <name>'s
    auto relaxation = [&](const word& name, scalar& factor)
    {
        const solution& sol = mesh.solution();
        if (sol.relaxEquation(name + "Final"))
        {
            factor = sol.equationRelaxationFactor(name + "Final");
            return true;
        }
        if (sol.relaxEquation(name))
        {
            factor = sol.equationRelaxationFactor(name);
            return true;
        }
        return false;
    };
    for (const word& f : {word("U"), heName})
    {
        scalar a = 1;
        if (relaxation(f, a) && a != 1) refuse("equation relaxation of " + f);
    }
    forAll(species, i)
    {
        if (i == defaultSpecie) continue;
        scalar a = 1;
        if (relaxation(species[i], a) && (a != 1 || limiter[i] != GS_SPECIES_UPWIND))
        {
            refuse("equation relaxation of " + species[i]);
        }
    }
    auto sel = [&](const word& n) { return word(n + "Final"); };
    for (const word& f : {word("U"), heName, word("Yi")})
    {
        const dictionary& sd = mesh.solution().solverDict(sel(f));
        if (sd.lookupOrDefault<label>("minIter", 0) > 0) refuse(f + " minIter");
    }

    // ------------------------------------------------- OpenFOAM's own set-up
    solver::load(solverName);
    autoPtr<solver> solverPtr(solver::New(solverName, mesh));

    volVectorField& U = mesh.lookupObjectRef<volVectorField>("U");
    volScalarField& p = mesh.lookupObjectRef<volScalarField>("p");
    volScalarField& p_rgh = mesh.lookupObjectRef<volScalarField>("p_rgh");
    volScalarField& rho = mesh.lookupObjectRef<volScalarField>("rho");
    volScalarField& T = mesh.lookupObjectRef<volScalarField>("T");
    const volScalarField& h = mesh.lookupObject<volScalarField>(heName);
    surfaceScalarField& phi = mesh.lookupObjectRef<surfaceScalarField>("phi");
    const volScalarField& gh = mesh.lookupObject<volScalarField>("gh");
    const surfaceScalarField& ghf = mesh.lookupObject<surfaceScalarField>("ghf");
    const volVectorField& netForce = mesh.lookupObject<volVectorField>("netForce");
    const uniformDimensionedVectorField& g =
        mesh.lookupObject<uniformDimensionedVectorField>("g");
    const scalar pRef =
        mesh.foundObject<uniformDimensionedScalarField>("pRef")
      ? mesh.lookupObject<uniformDimensionedScalarField>("pRef").value()
      : 0;
    UPtrList<volScalarField> Y(N);
    forAll(species, i)
    {
        Y.set(i, &mesh.lookupObjectRef<volScalarField>(species[i]));
    }

    // --------------------------------------------------------- boundaries
    // an empty patch (a 2D case's front and back) has no finite-volume
    // faces: it adds nothing to any equation and is left out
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
        if (fvp.type() != "wall" && fvp.type() != "patch" && fvp.type() != "empty")
        {
            refuse("patch " + fvp.name() + " of type " + fvp.type());
        }
        if (fvp.size() && fvp.start() - nFd != nB)
        {
            refuse("boundary faces out of patch order");
        }
        nB += fvp.size();
    }
    std::vector<int> bUType(nB), bPType(nB), bTFixed(nB), bCell(nB);
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), bD(3*nB), bURef(3*nB);
    std::vector<double> Ub(3*nB), prghB(nB), Tb(nB), hb(nB), pb(nB), rhob(nB), ghB(nB);
    std::vector<double> Yc(size_t(N)*nC), Yb(size_t(N)*nB);
    const volVectorField& C = mesh.C();
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!fvp.size()) continue;
        const word ut = U.boundaryField()[patchi].type();
        if (ut != "noSlip" && ut != "fixedValue" && ut != "slip")
        {
            refuse("U " + ut + " on " + fvp.name() + " (noSlip, slip or a constant fixedValue)");
        }
        // slip: basicSymmetry's coefficients, on a wall or a plain patch
        const int uType = ut == "slip" ? GS_SYMMETRY : GS_FIXED_VALUE;
        const word pt = p_rgh.boundaryField()[patchi].type();
        if (pt != "fixedFluxPressure")
        {
            refuse("p_rgh " + pt + " on " + fvp.name() + " (fixedFluxPressure)");
        }
        const fvPatchScalarField& Tp = T.boundaryField()[patchi];
        int tFixed = 0;
        if (Tp.type() == "zeroGradient")
        {
            tFixed = 0;
        }
        else if
        (
            Tp.fixesValue()
         && (Tp.type() == "fixedValue" || Tp.type() == "functionalFixedValue")
        )
        {
            tFixed = 1;
        }
        else
        {
            refuse("T " + Tp.type() + " on " + fvp.name() + " (a constant fixed value or zeroGradient)");
        }
        forAll(species, i)
        {
            const word yt = Y[i].boundaryField()[patchi].type();
            if (yt != "zeroGradient")
            {
                refuse(species[i] + " " + yt + " on " + fvp.name() + " (zeroGradient: a closed box)");
            }
        }
        const scalarField deltas(fvp.deltaCoeffs());
        const vectorField pCf(fvp.Cf());
        const label b0 = fvp.start() - nFd;
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bUType[b] = uType;
            bPType[b] = GS_ZERO_GRADIENT;
            bTFixed[b] = tFixed;
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            prghB[b] = p_rgh.boundaryField()[patchi][i];
            Tb[b] = Tp[i];
            hb[b] = h.boundaryField()[patchi][i];
            pb[b] = p.boundaryField()[patchi][i];
            rhob[b] = rho.boundaryField()[patchi][i];
            ghB[b] = gh.boundaryField()[patchi][i];
            forAll(species, si)
            {
                Yb[size_t(si)*nB + b] = Y[si].boundaryField()[patchi][i];
            }
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                Ub[3*b+j] = U.boundaryField()[patchi][i][j];
                bURef[3*b+j] = Ub[3*b+j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
            }
        }
    }
    forAll(species, si)
    {
        for (label c = 0; c < nC; c++) Yc[size_t(si)*nC + c] = Y[si][c];
    }

    // ---------------------------------------------------------------- mesh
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
            // the limiter's d, as LimitedScheme::calcLimiter takes it
            const vector d(C[neighbour[f]] - C[owner[f]]);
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

    // ------------------------------------------------------------ controls
    gsControls ctl;
    std::memset(&ctl, 0, sizeof(ctl));
    ctl.nu = 0;
    ctl.convection = convectionU;
    ctl.bounded = boundedU ? 1 : 0;
    ctl.laplacianCorrected = laplacianCorrected;
    ctl.nNonOrthCorr = pimpleDict.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
    ctl.alphaU = 0;
    ctl.alphaP = 0;
    {
        // rhoConst is incompressible: OpenFOAM's pressureReference sets the
        // reference cell of a closed domain
        label refCell = -1;
        scalar refValue = 0;
        ctl.pRefCell = -1;
        if (setRefCell(p, p_rgh, pimpleDict, refCell, refValue))
        {
            ctl.pRefCell = refCell;
            ctl.pRefValue = refValue;
        }
    }
    {
        const dictionary& sU = mesh.solution().solverDict(sel("U"));
        ctl.UTolerance = sU.lookup<scalar>("tolerance");
        ctl.URelTol = sU.lookupOrDefault<scalar>("relTol", 0);
        ctl.UMaxIter = sU.lookupOrDefault<label>("maxIter", 1000);
        const dictionary& sp = mesh.solution().solverDict("p_rgh");
        ctl.pTolerance = sp.lookup<scalar>("tolerance");
        ctl.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        ctl.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        ctl.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        ctl.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        ctl.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        ctl.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        // gpuAMG by default, as for gpuFluidFoam's transient runs
        ctl.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", true);
        ctl.pAmgxConfig = nullptr;
    }

    gsFluidControls fc;
    std::memset(&fc, 0, sizeof(fc));
    // the first specie's coefficients; the mixture replaces them cell by cell
    fc.Cp = sCp[0];
    fc.Tref = Tref;
    fc.hsRef = sHsRef[0];
    fc.internalE = enthalpy ? 0 : 1;
    // the enthalpy's pressureWork(-dpdt), unless the thermo has dpdt no
    fc.dpdt = enthalpy && phys.lookupOrDefault<Switch>("dpdt", true) ? 1 : 0;
    fc.rho0 = sRho[0];
    fc.T0 = 0;
    fc.beta = 0;
    fc.mu = sMu[0];
    fc.rPr = sRPr[0];
    fc.Ttol = 1e-4;
    fc.TmaxIter = 100;
    for (direction j = 0; j < 3; j++) fc.g[j] = g.value()[j];
    fc.pRef = pRef;
    fc.alphaH = 0;
    fc.alphaNetForce = 1;
    fc.boundedH = 0;
    fc.boundedK = boundedK ? 1 : 0;
    {
        const dictionary& sh = mesh.solution().solverDict(sel(heName));
        fc.hTolerance = sh.lookup<scalar>("tolerance");
        fc.hRelTol = sh.lookupOrDefault<scalar>("relTol", 0);
        fc.hMaxIter = sh.lookupOrDefault<label>("maxIter", 1000);
    }
    fc.turbulence = 0;
    fc.turbBounded = 1;
    fc.transient = 1;
    fc.backward = backward ? 1 : 0;
    fc.nCorr = nCorr;
    {
        const dictionary& sp = mesh.solution().solverDict(sel("p_rgh"));
        fc.pTolFinal = sp.lookup<scalar>("tolerance");
        fc.pRelTolFinal = sp.lookupOrDefault<scalar>("relTol", 0);
        fc.pMaxIterFinal = sp.lookupOrDefault<label>("maxIter", 1000);
    }
    fc.adjustMass = 0;
    fc.initialMass = gSum(mesh.V().primitiveField()*rho.primitiveField());
    fc.Prt = 1;
    fc.PrtWall = -1;

    gsSpeciesControls sc;
    std::memset(&sc, 0, sizeof(sc));
    sc.nSpecies = N;
    sc.defaultSpecie = defaultSpecie;
    sc.rho = sRho.data();
    sc.Cp = sCp.data();
    sc.hsRef = sHsRef.data();
    sc.mu = sMu.data();
    sc.rPr = sRPr.data();
    sc.limiter = limiter.data();
    sc.hConstE = hConst && !enthalpy ? 1 : 0;
    sc.upwindK = upwindK ? 1 : 0;
    sc.upwindWork = upwindWork ? 1 : 0;
    {
        // fvc::reconstruct's inv(tensorField): the directions without faces
        // (a 2D or 1D mesh), found from cell 0's surfaceSum(SfHat*Sf)
        const tensor T0
        (
            fvc::surfaceSum((mesh.Sf()/mesh.magSf())*mesh.Sf())()[0]
        );
        const scalar scale = magSqr(T0);
        sc.rm[0] = magSqr(T0.xx())/scale < small ? 1 : 0;
        sc.rm[1] = magSqr(T0.yy())/scale < small ? 1 : 0;
        sc.rm[2] = magSqr(T0.zz())/scale < small ? 1 : 0;
    }
    {
        const dictionary& sy = mesh.solution().solverDict(sel("Yi"));
        sc.YTolerance = sy.lookup<scalar>("tolerance");
        sc.YRelTol = sy.lookupOrDefault<scalar>("relTol", 0);
        sc.YMaxIter = sy.lookupOrDefault<label>("maxIter", 1000);
    }

    Info<< gsName << ": " << nC << " cells, " << N << " species (";
    forAll(species, i)
    {
        Info<< (i ? ", " : "") << species[i]
            << (i == defaultSpecie ? " default" : limiter[i] == GS_SPECIES_VANLEER ? " vanLeer" : " upwind");
    }
    Info<< "), rhoConst, " << (hConst ? "hConst" : "eConst")
        << (enthalpy ? (fc.dpdt ? ", sensibleEnthalpy (dpdt yes)" : ", sensibleEnthalpy (dpdt no)") : ", sensibleInternalEnergy")
        << ", laminar, transient ("
        << ddtScheme.c_str() << ", nCorrectors " << nCorr << "), pRefCell " << ctl.pRefCell
        << ", Laplacian " << (laplacianCorrected ? "corrected" : "uncorrected")
        << ", div(phi,U) " << (convectionU == GS_LINEAR_UPWIND ? "linearUpwind" : "upwind")
        << ", div(phi,K) " << (upwindK ? "upwind" : "linear")
        << (enthalpy ? "" : upwindWork ? ", (p|rho) upwind" : ", (p|rho) linear")
        << nl << endl;

    // ------------------------------------------------------------- upload
    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    std::vector<double> Uc(3*nC), phiAll(nFd + nB), ghfAll(nFd + nB), nfc(3*nC);
    for (label c = 0; c < nC; c++)
    {
        for (direction j = 0; j < 3; j++)
        {
            Uc[3*c+j] = U[c][j];
            nfc[3*c+j] = netForce[c][j];
        }
    }
    for (label f = 0; f < nFd; f++)
    {
        phiAll[f] = phi[f];
        ghfAll[f] = ghf[f];
    }
    forAll(mesh.boundary(), patchi)
    {
        const label b0 = mesh.boundary()[patchi].start() - nFd;
        forAll(mesh.boundary()[patchi], i)
        {
            phiAll[nFd + b0 + i] = phi.boundaryField()[patchi][i];
            ghfAll[nFd + b0 + i] = ghf.boundaryField()[patchi][i];
        }
    }
    if
    (
        gsSetFields(gs, Uc.data(), p_rgh.primitiveField().cdata(), phiAll.data(), Ub.data(), prghB.data())
     || gsFluidInit
        (
            gs, &fc, bTFixed.data(),
            T.primitiveField().cdata(), Tb.data(), h.primitiveField().cdata(), hb.data(),
            p.primitiveField().cdata(), pb.data(), prghB.data(),
            rho.primitiveField().cdata(), rhob.data(),
            gh.primitiveField().cdata(), ghB.data(), ghfAll.data(), nfc.data()
        )
     || gsSpeciesInit(gs, &sc, Yc.data(), Yb.data(), dC.data())
    )
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    // ---------------------------------------------------------------- run
    std::vector<double> prghC(nC), Tc(nC), pc(nC), rhoc(nC);
    auto download = [&]()
    {
        if
        (
            gsFluidGetFields
            (
                gs, Uc.data(), Ub.data(), prghC.data(), prghB.data(), phiAll.data(),
                Tc.data(), Tb.data(), pc.data(), pb.data(), rhoc.data(), rhob.data()
            )
         || gsSpeciesGetFields(gs, Yc.data(), Yb.data())
        )
        {
            FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
        }
        for (label c = 0; c < nC; c++)
        {
            U.primitiveFieldRef()[c] = vector(Uc[3*c], Uc[3*c+1], Uc[3*c+2]);
            p_rgh.primitiveFieldRef()[c] = prghC[c];
            T.primitiveFieldRef()[c] = Tc[c];
            p.primitiveFieldRef()[c] = pc[c];
            rho.primitiveFieldRef()[c] = rhoc[c];
        }
        forAll(species, si)
        {
            scalarField& yi = Y[si].primitiveFieldRef();
            for (label c = 0; c < nC; c++) yi[c] = Yc[size_t(si)*nC + c];
        }
        for (label f = 0; f < nFd; f++) phi.primitiveFieldRef()[f] = phiAll[f];
        forAll(mesh.boundary(), patchi)
        {
            const label n = mesh.boundary()[patchi].size();
            if (!n) continue;
            const label b0 = mesh.boundary()[patchi].start() - nFd;
            vectorField uB(n);
            scalarField prB(n), tB(n), pB(n), rB(n), fB(n), yB(n);
            for (label i = 0; i < n; i++)
            {
                const label b = b0 + i;
                uB[i] = vector(Ub[3*b], Ub[3*b+1], Ub[3*b+2]);
                prB[i] = prghB[b]; tB[i] = Tb[b]; pB[i] = pb[b]; rB[i] = rhob[b];
                fB[i] = phiAll[nFd + b];
            }
            U.boundaryFieldRef()[patchi] == uB;
            fixedFluxPressureFvPatchScalarField& ffp =
                refCast<fixedFluxPressureFvPatchScalarField>(p_rgh.boundaryFieldRef()[patchi]);
            const scalarField pin(ffp.patchInternalField());
            ffp.gradient() = (prB - pin)*mesh.boundary()[patchi].deltaCoeffs();
            ffp == prB;
            if (!T.boundaryField()[patchi].fixesValue())
            {
                T.boundaryFieldRef()[patchi] == tB;
            }
            p.boundaryFieldRef()[patchi] == pB;
            rho.boundaryFieldRef()[patchi] == rB;
            phi.boundaryFieldRef()[patchi] == fB;
            forAll(species, si)
            {
                for (label i = 0; i < n; i++) yB[i] = Yb[size_t(si)*nB + b0 + i];
                Y[si].boundaryFieldRef()[patchi] == yB;
            }
        }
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
    std::vector<double> yInit(N, 0.0), yFinal(N, 0.0);
    std::vector<int> yIters(N, 0);

    const auto tStart = std::chrono::steady_clock::now();
    while (runTime.run())
    {
        {
            // isothermalFluid::preSolve: basicFluidSolver::correctCoNum(rho, phi)
            double co[2];
            if (gsFluidCourant(gs, co))
            {
                FatalErrorInFunction << "GPU Courant number failed: " << gsLastError() << exit(FatalError);
            }
            const scalar dt = runTime.deltaTValue();
            const scalar CoNum = 0.5*co[0]*dt;
            Info<< "Courant Number mean: " << 0.5*(co[1]/sumV)*dt << " max: " << CoNum << endl;
            if (adjustTimeStep)
            {
                // adjustDeltaT with basicFluidSolver::maxDeltaT (no fvModels)
                scalar deltaT = min(vGreat, maxDeltaTUser);
                if (maxCo < vGreat && CoNum > small)
                {
                    deltaT = min(deltaT, maxCo/CoNum*dt);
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
        gsReport rep;
        gsFluidReport frep;
        if
        (
            gsFluidStep(gs, runTime.deltaTValue(), runTime.deltaT0Value(), &rep, &frep)
         || gsSpeciesGetReport(gs, yInit.data(), yFinal.data(), yIters.data())
        )
        {
            FatalErrorInFunction << "GPU time step failed: " << gsLastError() << exit(FatalError);
        }
        const char* cn[3] = {"Ux", "Uy", "Uz"};
        for (int k = 0; k < 3; k++)
        {
            // a 2D case's empty direction is not solved by foamRun
            if (mesh.solutionD()[k] < 0) continue;
            Info<< "GPU Jacobi:  Solving for " << cn[k] << ", Initial residual = " << rep.UInitial[k]
                << ", Final residual = " << rep.UFinal[k] << ", No Iterations " << rep.UIters[k] << nl;
        }
        forAll(species, i)
        {
            if (i == defaultSpecie) continue;
            Info<< "GPU Jacobi:  Solving for " << species[i] << ", Initial residual = " << yInit[i]
                << ", Final residual = " << yFinal[i] << ", No Iterations " << yIters[i] << nl;
        }
        Info<< "GPU Jacobi:  Solving for " << heName << ", Initial residual = " << frep.hInitial
            << ", Final residual = " << frep.hFinal << ", No Iterations " << frep.hIters << nl;
        // one line per PISO corrector, as foamRun
        for (label corr = 0; corr < nCorr; corr++)
        {
            Info<< "GPU " << (ctl.pGpuAmg ? "gpuAMG" : "AmgX") << ":  Solving for p_rgh, Initial residual = "
                << frep.pInitialC[corr] << ", Final residual = " << frep.pFinalC[corr]
                << ", No Iterations " << frep.pItersC[corr] << nl;
        }
        Info
            << "time step continuity errors : sum local = " << rep.contLocal
            << ", global = " << rep.contGlobal << nl;
        if (runTime.writeTime())
        {
            download();
            runTime.write();
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        Info<< "ExecutionTime = " << el << " s  ClockTime = " << label(el + 0.5) << " s" << nl << endl;
    }
    gsDestroy(gs);

    Info<< "End" << nl << endl;
    return 0;
}
