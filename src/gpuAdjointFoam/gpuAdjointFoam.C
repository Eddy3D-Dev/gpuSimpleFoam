/*---------------------------------------------------------------------------*\
  gpuAdjointFoam: OpenFOAM 14's legacy adjointShapeOptimisationFoam with the
  whole iteration on an NVIDIA GPU (experimental)

  The continuous adjoint of Othmer, de Villiers and Weller (AIAA-2007-3947)
  for the total-pressure loss of a ducted flow, as openfoam.org v14 ships it
  in applications/legacy/incompressible/adjointShapeOptimisationFoam: each
  iteration is one primal SIMPLE pass (U, p, phi) and then one adjoint SIMPLE
  pass (Ua, pa, phia), with the outlet conditions adjointOutletVelocity and
  adjointOutletPressure.  Both passes run in libgpuSimple; the fields come
  back to be written by OpenFOAM.

  So far: laminar, and no porosity (lambda 0 and alphaMax 0, so alpha stays
  zero and the solver computes the flow and its adjoint, nothing else).
  Anything else is refused by name at start-up.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvc.H"
#include "IOdictionary.H"
#include "OStringStream.H"
#include "Switch.H"
#include "emptyFvPatch.H"
#include "fixedValueFvPatchFields.H"
#include "mixedFvPatchFields.H"
#include "addToRunTimeSelectionTable.H"
#include "fieldMapper.H"
#include "Residuals.H"

#include "gpuSimple.h"

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

//- The two outlet conditions of adjointShapeOptimisationFoam, under its
//  names, so that its cases are read and its fields written as it does.
//  Here they only hold the value: the GPU computes it (gsAdjoint.cuh,
//  kOutletUa and kOutletPa) and the front end assigns it before a write.
#define gpuAdjointOutletPatchField(Class, Type, Name)                          \
class Class                                                                    \
:                                                                              \
    public fixedValueFvPatchField<Type>                                        \
{                                                                              \
public:                                                                        \
                                                                               \
    TypeName(Name);                                                            \
                                                                               \
    Class                                                                      \
    (                                                                          \
        const fvPatch& p,                                                      \
        const DimensionedField<Type, fvMesh>& iF,                              \
        const dictionary& dict                                                 \
    )                                                                          \
    :                                                                          \
        fixedValueFvPatchField<Type>(p, iF, dict)                              \
    {}                                                                         \
                                                                               \
    Class                                                                      \
    (                                                                          \
        const Class& ptf,                                                      \
        const fvPatch& p,                                                      \
        const DimensionedField<Type, fvMesh>& iF,                              \
        const fieldMapper& mapper                                              \
    )                                                                          \
    :                                                                          \
        fixedValueFvPatchField<Type>(ptf, p, iF, mapper)                       \
    {}                                                                         \
                                                                               \
    Class(const Class& ptf, const DimensionedField<Type, fvMesh>& iF)          \
    :                                                                          \
        fixedValueFvPatchField<Type>(ptf, iF)                                  \
    {}                                                                         \
                                                                               \
    virtual tmp<fvPatchField<Type>> clone                                      \
    (                                                                          \
        const DimensionedField<Type, fvMesh>& iF                               \
    ) const                                                                    \
    {                                                                          \
        return tmp<fvPatchField<Type>>(new Class(*this, iF));                  \
    }                                                                          \
                                                                               \
    virtual void write(Ostream& os) const                                      \
    {                                                                          \
        fvPatchField<Type>::write(os);                                         \
        writeEntry(os, "value", *this);                                        \
    }                                                                          \
                                                                               \
    using fixedValueFvPatchField<Type>::operator=;                             \
};

gpuAdjointOutletPatchField
(
    gpuAdjointOutletVelocityFvPatchVectorField, vector, "adjointOutletVelocity"
)
gpuAdjointOutletPatchField
(
    gpuAdjointOutletPressureFvPatchScalarField, scalar, "adjointOutletPressure"
)

makePatchTypeField(fvPatchVectorField, gpuAdjointOutletVelocityFvPatchVectorField);
makePatchTypeField(fvPatchScalarField, gpuAdjointOutletPressureFvPatchScalarField);

} // namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

using namespace Foam;

namespace
{

const char* const gsName = "gpuAdjointFoam";
const char* const gsMatrix =
    "https://github.com/dhanninacs/gpuSimpleFoam#gpuadjointfoam-the-adjoint-experimental";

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
        << "Use adjointShapeOptimisationFoam for this case."
        << exit(FatalError);
}

//- A start-up notice, as gpuSimpleFoam's: [approximated] related but not
//  the same as the reference solver; [ignored] read and not acted on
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

//- The solver (and smoother or preconditioner) a solver dictionary names
string solverText(const dictionary& d)
{
    string s(d.lookupOrDefault<word>("solver", "(none)"));
    if (d.found("smoother"))
    {
        s += " " + entryText(d, "smoother");
    }
    else if (d.found("preconditioner"))
    {
        s += " " + entryText(d, "preconditioner");
    }
    return s;
}

//- div(phi,U) or div(-phi,Ua): bounded Gauss upwind | linear |
//  linearUpwind grad(<field>).  Without `bounded` the first iterations agree
//  with adjointShapeOptimisationFoam like the others, then the two drift
//  apart (1e-6 of range by iteration 27 on the laminar pitzDaily), so it is
//  refused until that is understood.
void convectionScheme
(
    const dictionary& divSchemes, const word& key, const word& field, int& convection, int& bounded
)
{
    if (!divSchemes.found(key) && !divSchemes.found("default"))
    {
        refuse("divSchemes without " + key);
    }
    string text = entryText(divSchemes, key);
    const string all = text;
    bounded = 0;
    if (text.substr(0, 8) == "bounded ")
    {
        bounded = 1;
        text = text.substr(8);
    }
    if (bounded && text == "Gauss upwind") convection = GS_UPWIND;
    else if (bounded && text == "Gauss linear") convection = GS_LINEAR;
    else if (bounded && text == "Gauss linearUpwind grad(" + field + ")") convection = GS_LINEAR_UPWIND;
    else
    {
        refuse
        (
            key + " " + all + " (bounded Gauss upwind, linear or linearUpwind grad("
          + field + "))"
        );
    }
}

} // namespace


int main(int argc, char *argv[])
{
    argList::noParallel();
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    for (const word f : {"fvModels", "fvConstraints"})
    {
        if (hasEntries(runTime, runTime.constant(), f) || hasEntries(runTime, runTime.system(), f))
        {
            refuse(f + " entries");
        }
    }

    // ------------------------------------------------------------ the model
    {
        IOdictionary mt
        (
            IOobject("momentumTransport", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word st = mt.lookup<word>("simulationType");
        if (st != "laminar")
        {
            refuse("simulationType " + st + " (laminar: no frozen turbulence yet)");
        }
        const word lm = mt.optionalSubDict("laminar").lookupOrDefault<word>("model", "Stokes");
        if (lm != "Stokes")
        {
            refuse("laminar model " + lm + " (Stokes)");
        }
    }
    scalar nu = 0;
    {
        IOdictionary pp
        (
            IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
        );
        const word vm = pp.lookupOrDefault<word>("viscosityModel", "constant");
        if (vm != "constant")
        {
            refuse("viscosityModel " + vm + " (constant)");
        }
        nu = dimensionedScalar("nu", dimKinematicViscosity, pp).value();
        // The porosity alpha grows by lambda (Ua & U) up to alphaMax: with
        // both zero it stays zero, which is all this solver does so far
        const scalar lambda = dimensionedScalar("lambda", dimless/dimKinematicViscosity, pp).value();
        const scalar alphaMax = dimensionedScalar("alphaMax", dimless/dimTime, pp).value();
        if (lambda != 0)
        {
            refuse("lambda " + Foam::name(lambda) + " (0: no porosity update yet)");
        }
        if (alphaMax != 0)
        {
            refuse("alphaMax " + Foam::name(alphaMax) + " (0: no porosity update yet)");
        }
    }

    // ---------------------------------------------------------- the schemes
    IOdictionary schemes
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    int convU = 0, boundedU = 0, convUa = 0, boundedUa = 0, lapCorrected = 0;
    {
        const dictionary& dd = schemes.subDict("ddtSchemes");
        forAllConstIter(dictionary, dd, iter)
        {
            if (entryText(dd, iter().keyword()) != "steadyState")
            {
                refuse("ddtSchemes " + iter().keyword() + " " + entryText(dd, iter().keyword()) + " (steadyState)");
            }
        }
        const dictionary& gd = schemes.subDict("gradSchemes");
        forAllConstIter(dictionary, gd, iter)
        {
            if (entryText(gd, iter().keyword()) != "Gauss linear")
            {
                refuse("gradSchemes " + iter().keyword() + " " + entryText(gd, iter().keyword()) + " (Gauss linear)");
            }
        }
        const dictionary& dv = schemes.subDict("divSchemes");
        convectionScheme(dv, "div(phi,U)", "U", convU, boundedU);
        convectionScheme(dv, "div(-phi,Ua)", "Ua", convUa, boundedUa);
        for (const word k : {"div((nuEff*dev2(T(grad(U)))))", "div((nuEff*dev2(T(grad(Ua)))))"})
        {
            if (entryText(dv, k) != "Gauss linear")
            {
                refuse(k + " " + entryText(dv, k) + " (Gauss linear)");
            }
        }
        // One Laplacian scheme for U, p, Ua and pa
        const dictionary& ld = schemes.subDict("laplacianSchemes");
        const string lap = entryText(ld, "laplacian(nuEff,U)");
        if (lap == "Gauss linear corrected") lapCorrected = 1;
        else if (lap == "Gauss linear uncorrected") lapCorrected = 0;
        else
        {
            refuse("laplacianSchemes " + lap + " (Gauss linear corrected or uncorrected)");
        }
        for
        (
            const word k :
            {"laplacian(nuEff,Ua)", "laplacian((1|A(U)),p)", "laplacian((1|A(Ua)),pa)"}
        )
        {
            if (entryText(ld, k) != lap)
            {
                refuse("different Laplacian schemes (" + k + " " + entryText(ld, k) + ", laplacian(nuEff,U) " + lap + ")");
            }
        }
        const dictionary& id = schemes.subDict("interpolationSchemes");
        forAllConstIter(dictionary, id, iter)
        {
            if (entryText(id, iter().keyword()) != "linear")
            {
                refuse("interpolationSchemes " + iter().keyword() + " " + entryText(id, iter().keyword()) + " (linear)");
            }
        }
    }

    // ----------------------------------------------------------- the fields
    Info<< "Reading fields U, p, Ua, pa\n" << endl;
    volVectorField U
    (
        IOobject("U", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh
    );
    volScalarField p
    (
        IOobject("p", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh
    );
    surfaceScalarField phi
    (
        IOobject("phi", runTime.name(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        fvc::flux(U)
    );
    volScalarField pa
    (
        IOobject("pa", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh
    );
    volVectorField Ua
    (
        IOobject("Ua", runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh
    );
    surfaceScalarField phia
    (
        IOobject("phia", runTime.name(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        linearInterpolate(Ua) & mesh.Sf()
    );
    // The porosity, written as adjointShapeOptimisationFoam writes it
    volScalarField alpha
    (
        IOobject("alpha", runTime.name(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        mesh,
        dimensionedScalar(dimless/dimTime, 0)
    );
    if (gMax(mag(alpha.primitiveField())) != 0)
    {
        refuse("a non-zero alpha in the start time (no porosity yet)");
    }

    // -------------------------------------------------- mesh and boundaries
    const label nC = mesh.nCells();
    const label nFd = mesh.nInternalFaces();
    label nB = 0;
    label inletPatch = -1;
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
        if (fvp.start() - nFd != nB && fvp.size())
        {
            refuse("boundary faces out of patch order");
        }
        if (fvp.name() == "inlet")
        {
            inletPatch = patchi;
        }
        nB += fvp.size();
    }
    if (inletPatch < 0)
    {
        // adjointShapeOptimisationFoam itself stops without it
        refuse("a case without a patch named inlet (its cells take no transpose convection)");
    }
    std::vector<int> inletCell(nC, 0);
    forAll(mesh.boundary()[inletPatch].faceCells(), i)
    {
        inletCell[mesh.boundary()[inletPatch].faceCells()[i]] = 1;
    }

    const vectorField& C = mesh.C();
    std::vector<int> bCell(nB), bUType(nB, GS_FIXED_VALUE), bPType(nB, GS_ZERO_GRADIENT);
    std::vector<int> bUaOutlet(nB, 0), bPaType(nB, GS_ZERO_GRADIENT), bPaOutlet(nB, 0);
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), bD(3*nB), bURef(3*nB, 0.0);
    std::vector<double> hUb(3*nB), hpb(nB), hUab(3*nB), hpab(nB);
    std::vector<double> hphi(nFd + nB), hphia(nFd + nB);
    bool pFixed = false, paFixed = false;
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!fvp.size()) continue;
        const label b0 = fvp.start() - nFd;
        const word pn = fvp.name();

        const word ut = U.boundaryField()[patchi].type();
        int uType = GS_FIXED_VALUE;
        vectorField uRef(U.boundaryField()[patchi]);
        if (ut == "zeroGradient") uType = GS_ZERO_GRADIENT;
        else if (ut == "inletOutlet")
        {
            uType = GS_INLET_OUTLET;
            uRef = refCast<const mixedFvPatchVectorField>(U.boundaryField()[patchi]).refValue();
        }
        else if (ut != "fixedValue" && ut != "noSlip")
        {
            refuse("patch " + pn + " with U " + ut + " (fixedValue, noSlip, zeroGradient or inletOutlet)");
        }

        const word pt = p.boundaryField()[patchi].type();
        int pType = GS_ZERO_GRADIENT;
        if (pt == "fixedValue") pType = GS_FIXED_VALUE;
        else if (pt != "zeroGradient")
        {
            refuse("patch " + pn + " with p " + pt + " (fixedValue or zeroGradient)");
        }
        pFixed = pFixed || pType == GS_FIXED_VALUE;

        const word uat = Ua.boundaryField()[patchi].type();
        const int uaOutlet = uat == "adjointOutletVelocity" ? 1 : 0;
        if (!uaOutlet && uat != "fixedValue" && uat != "noSlip")
        {
            refuse("patch " + pn + " with Ua " + uat + " (fixedValue, noSlip or adjointOutletVelocity)");
        }

        const word pat = pa.boundaryField()[patchi].type();
        const int paOutlet = pat == "adjointOutletPressure" ? 1 : 0;
        int paType = GS_ZERO_GRADIENT;
        if (paOutlet || pat == "fixedValue") paType = GS_FIXED_VALUE;
        else if (pat != "zeroGradient")
        {
            refuse("patch " + pn + " with pa " + pat + " (zeroGradient, fixedValue or adjointOutletPressure)");
        }
        paFixed = paFixed || paType == GS_FIXED_VALUE;

        const scalarField deltas(fvp.deltaCoeffs());
        const vectorField pCf(fvp.Cf());
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bUType[b] = uType;
            bPType[b] = pType;
            bUaOutlet[b] = uaOutlet;
            bPaType[b] = paType;
            bPaOutlet[b] = paOutlet;
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            hpb[b] = p.boundaryField()[patchi][i];
            hpab[b] = pa.boundaryField()[patchi][i];
            hphi[nFd + b] = phi.boundaryField()[patchi][i];
            hphia[nFd + b] = phia.boundaryField()[patchi][i];
            for (direction j = 0; j < 3; j++)
            {
                bSf[3*b+j] = fvp.Sf()[i][j];
                bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
                hUb[3*b+j] = U.boundaryField()[patchi][i][j];
                bURef[3*b+j] = uRef[i][j];
                hUab[3*b+j] = Ua.boundaryField()[patchi][i][j];
            }
        }
    }
    // Without a fixed-value patch the pressure needs a reference cell and
    // adjustPhi; neither is here yet
    if (!pFixed)
    {
        refuse("p without a fixedValue patch (a pressure reference)");
    }
    if (!paFixed)
    {
        refuse("pa without a fixedValue or adjointOutletPressure patch (a pressure reference)");
    }

    std::vector<int> owner(nFd), neighbour(nFd);
    std::vector<double> Sf(3*nFd), fWeights(nFd), fMagSf(nFd), fNonOrthDelta(nFd);
    std::vector<double> corr(3*nFd), dO(3*nFd), dN(3*nFd);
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
            hphi[f] = phi[f];
            hphia[f] = phia[f];
            for (direction j = 0; j < 3; j++)
            {
                Sf[3*f+j] = mesh.Sf()[f][j];
                corr[3*f+j] = corrVec[f][j];
                dO[3*f+j] = Cf[f][j] - C[owner[f]][j];
                dN[3*f+j] = Cf[f][j] - C[neighbour[f]][j];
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

    // --------------------------------------------------------- the controls
    const dictionary& simple = mesh.solution().subDict("SIMPLE");
    scalar resU = -1, resP = -1, resUa = -1, resPa = -1;
    bool residualControl = false;
    if (simple.found("residualControl"))
    {
        // simpleControl: converged when the initial residual of every field
        // named here is below its tolerance
        const dictionary& rc = simple.subDict("residualControl");
        residualControl = rc.size() > 0;
        resU = rc.lookupOrDefault<scalar>("U", -1);
        resP = rc.lookupOrDefault<scalar>("p", -1);
        resUa = rc.lookupOrDefault<scalar>("Ua", -1);
        resPa = rc.lookupOrDefault<scalar>("pa", -1);
    }

    // The two passes' controls: the primal's from U and p, the adjoint's
    // from Ua and pa
    auto controls = [&]
    (
        const word& UName, const word& pName, const int convection, const int bounded
    )
    {
        gsControls c;
        std::memset(&c, 0, sizeof(c));
        c.nu = nu;
        c.convection = convection;
        c.bounded = bounded;
        c.laplacianCorrected = lapCorrected;
        c.nNonOrthCorr = simple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
        c.alphaU =
            mesh.solution().relaxEquation(UName)
          ? mesh.solution().equationRelaxationFactor(UName) : 0;
        c.alphaP =
            mesh.solution().relaxField(pName)
          ? mesh.solution().fieldRelaxationFactor(pName) : 0;
        c.pRefCell = -1;
        const dictionary& sU = mesh.solution().solverDict(UName);
        c.UTolerance = sU.lookupOrDefault<scalar>("tolerance", 1e-6);
        c.URelTol = sU.lookupOrDefault<scalar>("relTol", 0);
        c.UMaxIter = sU.lookupOrDefault<label>("maxIter", 1000);
        const dictionary& sp = mesh.solution().solverDict(pName);
        c.pTolerance = sp.lookupOrDefault<scalar>("tolerance", 1e-6);
        c.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        c.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        c.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        c.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        c.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        c.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        c.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", true);
        for (const word& f : {UName, pName})
        {
            const dictionary& sd = mesh.solution().solverDict(f);
            notice
            (
                "approximated",
                f + ": the case names " + solverText(sd) + "; " + gsName + " solves " + f + " with "
              + (
                    f == UName ? string("Jacobi sweeps")
                  : c.pGpuAmg ? string("gpuAMG (aggregation AMG, single-precision V-cycle, double-precision CG)")
                  : string("AmgX PCG and classical AMG (L1-Jacobi smoothing)")
                )
              + " to the case's tolerance, relTol and maxIter"
            );
            if (sd.lookupOrDefault<label>("minIter", 0) > 0)
            {
                notice("ignored", f + ": minIter (" + gsName + " stops at the tolerance)");
            }
        }
        return c;
    };
    const gsControls ctl = controls("U", "p", convU, boundedU);
    const gsControls actl = controls("Ua", "pa", convUa, boundedUa);

    Info<< nl << gsName << ": " << nC << " cells, laminar, nu " << nu
        << ", lambda 0, alphaMax 0 (no porosity)" << nl
        << "    primal:  div(phi,U) " << entryText(schemes.subDict("divSchemes"), "div(phi,U)").c_str()
        << ", U relaxation " << ctl.alphaU << ", p relaxation " << ctl.alphaP << nl
        << "    adjoint: div(-phi,Ua) " << entryText(schemes.subDict("divSchemes"), "div(-phi,Ua)").c_str()
        << ", Ua relaxation " << actl.alphaU << ", pa relaxation " << actl.alphaP << nl
        << "    Laplacians Gauss linear " << (lapCorrected ? "corrected" : "uncorrected")
        << ", nNonOrthogonalCorrectors " << ctl.nNonOrthCorr << nl << endl;

    // ----------------------------------------------------------- the device
    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    std::vector<double> hU(3*nC), hp(nC), hUa(3*nC), hpa(nC);
    for (label c = 0; c < nC; c++)
    {
        for (direction j = 0; j < 3; j++)
        {
            hU[3*c+j] = U[c][j];
            hUa[3*c+j] = Ua[c][j];
        }
        hp[c] = p[c];
        hpa[c] = pa[c];
    }
    if (gsSetFields(gs, hU.data(), hp.data(), hphi.data(), hUb.data(), hpb.data()))
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    gsAdjoint adj = gsAdjointCreate
    (
        gs, &actl, bUaOutlet.data(), bPaType.data(), bPaOutlet.data(), inletCell.data(),
        hUa.data(), hUab.data(), hpa.data(), hpab.data(), hphia.data()
    );
    if (!adj)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    // The fields back on the host, for a write or a function object
    auto download = [&]()
    {
        if
        (
            gsGetFields(gs, hU.data(), hp.data(), hphi.data())
         || gsAdjointGetFields(adj, hUa.data(), hUab.data(), hpa.data(), hpab.data(), hphia.data())
        )
        {
            FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
        }
        for (label c = 0; c < nC; c++)
        {
            U.primitiveFieldRef()[c] = vector(hU[3*c], hU[3*c+1], hU[3*c+2]);
            Ua.primitiveFieldRef()[c] = vector(hUa[3*c], hUa[3*c+1], hUa[3*c+2]);
            p.primitiveFieldRef()[c] = hp[c];
            pa.primitiveFieldRef()[c] = hpa[c];
        }
        for (label f = 0; f < nFd; f++)
        {
            phi.primitiveFieldRef()[f] = hphi[f];
            phia.primitiveFieldRef()[f] = hphia[f];
        }
        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& fvp = mesh.boundary()[patchi];
            if (!fvp.size()) continue;
            const label b0 = fvp.start() - nFd;
            const label n = fvp.size();
            vectorField uaB(n);
            scalarField paB(n), fB(n), faB(n);
            for (label i = 0; i < n; i++)
            {
                const label b = b0 + i;
                uaB[i] = vector(hUab[3*b], hUab[3*b+1], hUab[3*b+2]);
                paB[i] = hpab[b];
                fB[i] = hphi[nFd + b];
                faB[i] = hphia[nFd + b];
            }
            phi.boundaryFieldRef()[patchi] == fB;
            phia.boundaryFieldRef()[patchi] == faB;
            // the outlet conditions' values, and pa's as pa.relax() left them
            Ua.boundaryFieldRef()[patchi] == uaB;
            pa.boundaryFieldRef()[patchi] == paB;
        }
        // inletOutlet from the new flux, zero-gradient faces from the cells
        U.correctBoundaryConditions();
        p.correctBoundaryConditions();
    };

    // ------------------------------------------------------------- the loop
    Info<< "\nStarting time loop\n" << endl;
    const char* cmpt[3] = {"x", "y", "z"};
    // The directions solved (not an empty patch's), as OpenFOAM reports and
    // checks them
    const Vector<label>& solved = mesh.solutionD();
    const word pSolver(ctl.pGpuAmg ? "gpuAMG" : "AmgX");
    const word paSolver(actl.pGpuAmg ? "gpuAMG" : "AmgX");
    label iter = 0;
    bool converged = false;
    const auto tStart = std::chrono::steady_clock::now();

    runTime.functionObjects().start();
    const bool hostReads = !runTime.functionObjects().empty();
    if (hostReads)
    {
        notice("approximated", "function objects: the fields are copied back from the GPU every iteration for them");
    }
    while (runTime.run())
    {
        runTime++;
        iter++;
        Info<< "Time = " << runTime.userTimeName() << nl << endl;

        gsReport rep, arep;
        if (gsIterate(gs, &rep))
        {
            FatalErrorInFunction << "GPU primal pass failed: " << gsLastError() << exit(FatalError);
        }
        if (gsAdjointIterate(adj, &arep))
        {
            FatalErrorInFunction << "GPU adjoint pass failed: " << gsLastError() << exit(FatalError);
        }

        // OpenFOAM's per-time-step store, which the residuals function
        // object reads
        Residuals<vector>::append
        (
            mesh,
            SolverPerformance<vector>
            (
                "GPUJacobi", "U",
                vector(rep.UInitial[0], rep.UInitial[1], rep.UInitial[2]),
                vector(rep.UFinal[0], rep.UFinal[1], rep.UFinal[2]),
                Vector<label>(rep.UIters[0], rep.UIters[1], rep.UIters[2])
            )
        );
        Residuals<scalar>::append
        (
            mesh, SolverPerformance<scalar>(pSolver, "p", rep.pInitial, rep.pFinal, rep.pIters)
        );
        Residuals<vector>::append
        (
            mesh,
            SolverPerformance<vector>
            (
                "GPUJacobi", "Ua",
                vector(arep.UInitial[0], arep.UInitial[1], arep.UInitial[2]),
                vector(arep.UFinal[0], arep.UFinal[1], arep.UFinal[2]),
                Vector<label>(arep.UIters[0], arep.UIters[1], arep.UIters[2])
            )
        );
        Residuals<scalar>::append
        (
            mesh, SolverPerformance<scalar>(paSolver, "pa", arep.pInitial, arep.pFinal, arep.pIters)
        );

        for (int k = 0; k < 3; k++)
        {
            if (solved[k] == -1) continue;
            Info<< "GPUJacobi:  Solving for U" << cmpt[k]
                << ", Initial residual = " << rep.UInitial[k]
                << ", Final residual = " << rep.UFinal[k]
                << ", No Iterations " << rep.UIters[k] << endl;
        }
        Info<< pSolver << ":  Solving for p, Initial residual = " << rep.pInitial
            << ", Final residual = " << rep.pFinal
            << ", No Iterations " << rep.pIters << endl;
        Info<< "time step continuity errors : sum local = " << rep.contLocal
            << ", global = " << rep.contGlobal << endl;
        for (int k = 0; k < 3; k++)
        {
            if (solved[k] == -1) continue;
            Info<< "GPUJacobi:  Solving for Ua" << cmpt[k]
                << ", Initial residual = " << arep.UInitial[k]
                << ", Final residual = " << arep.UFinal[k]
                << ", No Iterations " << arep.UIters[k] << endl;
        }
        Info<< paSolver << ":  Solving for pa, Initial residual = " << arep.pInitial
            << ", Final residual = " << arep.pFinal
            << ", No Iterations " << arep.pIters << endl;
        Info<< "Adjoint continuity errors : sum local = " << arep.contLocal
            << ", global = " << arep.contGlobal << endl;
        Info<< "gpuAdjoint timing: primal " << rep.tMomentum + rep.tPressure + rep.tCorrect
            << " s (" << pSolver << " " << rep.tPSolve << " s), adjoint "
            << arep.tMomentum + arep.tPressure + arep.tCorrect
            << " s (" << paSolver << " " << arep.tPSolve << " s)" << endl;

        if (residualControl)
        {
            double uMax = 0, uaMax = 0;
            for (int k = 0; k < 3; k++)
            {
                if (solved[k] == -1) continue;
                uMax = max(uMax, rep.UInitial[k]);
                uaMax = max(uaMax, arep.UInitial[k]);
            }
            converged =
                (resU > 0 || resP > 0 || resUa > 0 || resPa > 0)
             && (resU <= 0 || uMax < resU)
             && (resP <= 0 || rep.pInitial < resP)
             && (resUa <= 0 || uaMax < resUa)
             && (resPa <= 0 || arep.pInitial < resPa);
        }

        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
            << "  ClockTime = " << runTime.elapsedClockTime() << " s"
            << "  LoopTime = " << wall << " s" << nl << endl;

        const bool last = converged || !runTime.running();
        if (last || runTime.writeTime() || hostReads)
        {
            download();
        }
        if (converged)
        {
            Info<< "SIMPLE solution converged in " << iter << " iterations" << nl << endl;
        }
        if (last)
        {
            runTime.writeNow();
        }
        else if (runTime.writeTime())
        {
            runTime.write();
        }
        if (converged)
        {
            // the break skips the run() that would execute and end them
            runTime.functionObjects().execute();
            runTime.functionObjects().end();
            break;
        }
    }

    gsAdjointDestroy(adj);
    gsDestroy(gs);

    Info<< "End" << nl << endl;
    return 0;
}
