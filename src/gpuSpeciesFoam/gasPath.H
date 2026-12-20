/*---------------------------------------------------------------------------*\
  gpuSpeciesFoam, the ideal-gas path: hePsiThermo, multicomponentMixture or
  coefficientWilkeMulticomponentMixture, sutherland, janaf, perfectGas, sensibleEnthalpy, in a case without p_rgh
  (isothermalFluid::correctPressure), with inlets and outlets. Included by
  gpuSpeciesFoam.C after its helpers.

  This file is part of gpuSimpleFoam, GPL-3.0-or-later, like OpenFOAM.
\*---------------------------------------------------------------------------*/

namespace
{

//- A convection scheme's tokens after "Gauss" (or "bounded Gauss"): the
//  scheme code and its coefficient; -1 if it is not one of the allowed
int gasScheme
(
    const string& s, const bool vector, const bool allowLinear,
    const bool allowLinearUpwind, scalar& k, bool& bounded
)
{
    DynamicList<string> toks;
    {
        std::istringstream ss(s);
        std::string x;
        while (ss >> x) toks.append(string(x));
    }
    label i = 0;
    bounded = false;
    if (toks.size() > i && toks[i] == "bounded")
    {
        bounded = true;
        i++;
    }
    if (toks.size() <= i + 1 || toks[i] != "Gauss") return -1;
    i++;
    const string name = toks[i++];
    const label left = toks.size() - i;
    k = 1;
    if (name == "upwind" && left == 0) return GS_GAS_UPWIND;
    if (name == "linear" && left == 0 && allowLinear) return GS_GAS_LINEAR;
    if (name == "linearUpwind" && allowLinearUpwind && left == 1 && toks[i] == "grad(U)")
    {
        return GS_GAS_LINEAR_UPWIND;
    }
    if (name == (vector ? "limitedLinearV" : "limitedLinear") && left == 1)
    {
        k = std::atof(toks[i].c_str());
        if (k < 0 || k > 1) return -1;
        return GS_GAS_LIMITED_LINEAR;
    }
    if (name == (vector ? "vanLeerV" : "vanLeer") && left == 0) return GS_GAS_VANLEER;
    return -1;
}

int gasMain(Time& runTime, fvMesh& mesh, const word& solverName)
{
    // ---------------------------------------------------------------- refusals
    IOdictionary schemes
    (
        IOobject("fvSchemes", runTime.system(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    const string ddtScheme = entryText(schemes.subDict("ddtSchemes"), "default");
    if (ddtScheme != "Euler")
    {
        refuse("ddtSchemes " + ddtScheme + " with hePsiThermo (Euler only, for now)");
    }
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
    if (isFile(runTime.timePath()/"p_rgh"))
    {
        refuse("buoyancy (a p_rgh field) with hePsiThermo (for now)");
    }
    IOdictionary phys
    (
        IOobject("physicalProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
    );
    bool wilke = false;
    {
        const dictionary& tt = phys.subDict("thermoType");
        const word mx = tt.lookup<word>("mixture");
        if (mx != "multicomponentMixture" && mx != "coefficientWilkeMulticomponentMixture")
        {
            refuse
            (
                "thermoType mixture " + mx + " with hePsiThermo (multicomponentMixture"
                " or coefficientWilkeMulticomponentMixture)"
            );
        }
        wilke = mx == "coefficientWilkeMulticomponentMixture";
        requireWord(tt, "transport", "sutherland", "thermoType (hePsiThermo)");
        requireWord(tt, "thermo", "janaf", "thermoType (hePsiThermo)");
        requireWord(tt, "equationOfState", "perfectGas", "thermoType (hePsiThermo)");
        requireWord(tt, "specie", "specie", "thermoType");
        requireWord(tt, "energy", "sensibleEnthalpy", "thermoType (hePsiThermo)");
    }
    const bool dpdt = phys.lookupOrDefault<Switch>("dpdt", true);
    const wordList species(phys.lookupOrDefault<wordList>("species", wordList()));
    if (species.size() < 2)
    {
        refuse
        (
            "physicalProperties with " + Foam::name(species.size())
          + " species (two or more: a default specie and at least one to solve)"
        );
    }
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
    const scalar RR = constant::thermodynamic::RR;
    std::vector<double> sW(N), sTlow(N), sThigh(N), sTcommon(N), sHi(7*N), sLo(7*N), sAs(N), sTs(N);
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
        if (!trd.found("As") || !trd.found("Ts"))
        {
            refuse("sutherland transport without As and Ts, specie " + species[i]);
        }
        sW[i] = sd.subDict("specie").lookup<scalar>("molWeight");
        sTlow[i] = td.lookup<scalar>("Tlow");
        sThigh[i] = td.lookup<scalar>("Thigh");
        sTcommon[i] = td.lookup<scalar>("Tcommon");
        const scalarList hi(td.lookup("highCpCoeffs"));
        const scalarList lo(td.lookup("lowCpCoeffs"));
        if (hi.size() != 7 || lo.size() != 7)
        {
            refuse("janaf coefficients that are not 7 and 7, specie " + species[i]);
        }
        // janafThermo's constructor: the coefficients to a mass basis
        const scalar R = RR/sW[i];
        for (label k = 0; k < 7; k++)
        {
            scalar h = hi[k], l = lo[k];
            h *= R;
            l *= R;
            sHi[7*i + k] = h;
            sLo[7*i + k] = l;
        }
        sAs[i] = trd.lookup<scalar>("As");
        sTs[i] = trd.lookup<scalar>("Ts");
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
    int schemeU = 0, schemeY = 0, schemeK = 0;
    scalar kU = 1, kY = 1, kK = 1;
    bool boundedU = false, boundedK = false;
    {
        const dictionary& d = schemes.subDict("divSchemes");
        bool b = false;
        schemeU = gasScheme(entryText(d, "div(phi,U)"), true, true, true, kU, boundedU);
        if (schemeU < 0)
        {
            refuse
            (
                "divSchemes div(phi,U) " + entryText(d, "div(phi,U)")
              + " (Gauss upwind, linear, linearUpwind grad(U), limitedLinearV k or vanLeerV,"
                " bounded or not)"
            );
        }
        schemeY = gasScheme(entryText(d, "div(phi,Yi_h)"), false, false, false, kY, b);
        if (schemeY < 0 || b)
        {
            refuse
            (
                "divSchemes div(phi,Yi_h) " + entryText(d, "div(phi,Yi_h)")
              + " with hePsiThermo (Gauss upwind, limitedLinear k or vanLeer: one limiter"
                " for the species and h)"
            );
        }
        schemeK = gasScheme(entryText(d, "div(phi,K)"), false, true, false, kK, boundedK);
        if (schemeK < 0)
        {
            refuse
            (
                "divSchemes div(phi,K) " + entryText(d, "div(phi,K)")
              + " (Gauss upwind, linear, limitedLinear k or vanLeer, bounded or not)"
            );
        }
        const string s = entryText(d, "div(((rho*nuEff)*dev2(T(grad(U)))))");
        if (s != "Gauss linear")
        {
            refuse("divSchemes div(((rho*nuEff)*dev2(T(grad(U))))) " + s + " (Gauss linear)");
        }
    }
    int laplacianCorrected = 0;
    bool orthogonal = false;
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
        else if (l == "Gauss linear orthogonal" && s == "orthogonal") orthogonal = true;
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
    if (pimpleDict.lookupOrDefault<Switch>("simpleRho", false)) refuse("simpleRho");
    const bool momentumPredictor = pimpleDict.lookupOrDefault<Switch>("momentumPredictor", true);
    if (pimpleDict.found("residualControl"))
    {
        notice("ignored", "PIMPLE residualControl: the run goes to endTime");
    }
    for (const word f : {"rho", "p", "pFinal", "rhoFinal"})
    {
        if (mesh.solution().relaxField(f))
        {
            refuse("field relaxation of " + f);
        }
    }
    {
        // fvMatrix::relax(1) is not the identity for these matrices (limited
        // weights, pressureInletOutletVelocity): no factor at all
        wordList eqns(species);
        eqns.append("U");
        eqns.append("h");
        forAll(eqns, i)
        {
            if
            (
                mesh.solution().relaxEquation(eqns[i] + "Final")
             || mesh.solution().relaxEquation(eqns[i])
            )
            {
                refuse("equation relaxation of " + eqns[i]);
            }
        }
    }
    auto sel = [&](const word& n) { return word(n + "Final"); };
    for (const word& f : {word("h"), word("Yi")})
    {
        const dictionary& sd = mesh.solution().solverDict(sel(f));
        if (sd.lookupOrDefault<label>("minIter", 0) > 0) refuse(f + " minIter");
    }
    if (momentumPredictor && mesh.solution().solverDict(sel("U")).lookupOrDefault<label>("minIter", 0) > 0)
    {
        refuse("U minIter");
    }
    const bool adjustTimeStep =
        runTime.controlDict().lookupOrDefault<Switch>("adjustTimeStep", false);
    const scalar maxCo = runTime.controlDict().lookupOrDefault<scalar>("maxCo", vGreat);
    const scalar maxDeltaTUser =
        runTime.controlDict().found("maxDeltaT")
      ? runTime.controlDict().lookup<scalar>("maxDeltaT", runTime.userUnits())
      : vGreat;

    // ------------------------------------------------- OpenFOAM's own set-up
    solver::load(solverName);
    autoPtr<solver> solverPtr(solver::New(solverName, mesh));

    volVectorField& U = mesh.lookupObjectRef<volVectorField>("U");
    volScalarField& p = mesh.lookupObjectRef<volScalarField>("p");
    volScalarField& rho = mesh.lookupObjectRef<volScalarField>("rho");
    volScalarField& T = mesh.lookupObjectRef<volScalarField>("T");
    const volScalarField& h = mesh.lookupObject<volScalarField>("h");
    surfaceScalarField& phi = mesh.lookupObjectRef<surfaceScalarField>("phi");
    UPtrList<volScalarField> Y(N);
    forAll(species, i)
    {
        Y.set(i, &mesh.lookupObjectRef<volScalarField>(species[i]));
    }

    // --------------------------------------------------------- boundaries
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
    std::vector<int> bUType(nB), bPDummy(nB, GS_ZERO_GRADIENT), bTType(nB), bPType(nB), bCell(nB);
    std::vector<int> yType(size_t(N)*nB);
    std::vector<double> yRef(size_t(N)*nB, 0.0), bTRef(nB, 0.0), bPRef(nB, 0.0);
    std::vector<double> bSf(3*nB), bMagSf(nB), bDelta(nB), bD(3*nB), bURef(3*nB);
    std::vector<double> Ub(3*nB), pB(nB), Tb(nB), hb(nB), rhob(nB);
    std::vector<double> Yc(size_t(N)*nC), Yb(size_t(N)*nB);
    const volVectorField& C = mesh.C();
    forAll(mesh.boundary(), patchi)
    {
        const fvPatch& fvp = mesh.boundary()[patchi];
        if (!fvp.size()) continue;
        const label n = fvp.size();
        const label b0 = fvp.start() - nFd;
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
                refuse("pressureInletOutletVelocity with a tangentialVelocity on " + fvp.name());
            }
            uType = GS_VOF_PIOV;
        }
        else if (ut == "zeroGradient")
        {
            uType = GS_ZERO_GRADIENT;
        }
        else if (ut != "noSlip" && ut != "fixedValue")
        {
            refuse
            (
                "U " + ut + " on " + fvp.name()
              + " (noSlip, a constant fixedValue, zeroGradient or pressureInletOutletVelocity)"
            );
        }
        const fvPatchScalarField& pp = p.boundaryField()[patchi];
        const word pt = pp.type();
        int pType = GS_GAS_P_ZERO_GRADIENT;
        scalarField p0(n, 0.0);
        if (pt == "totalPressure")
        {
            const dictionary pd(patchFieldDict(pp));
            if
            (
                pd.lookupOrDefault<word>("rho", "rho") != "rho"
             || pd.lookupOrDefault<word>("U", "U") != "U"
             || pd.lookupOrDefault<word>("phi", "phi") != "phi"
             || pd.lookupOrDefault<word>("psi", "none") != "none"
            )
            {
                refuse("totalPressure on " + fvp.name() + " other than with rho, U, phi and psi none");
            }
            pType = GS_GAS_P_TOTAL;
            p0 = scalarField("p0", p.dimensions(), pd, n);
        }
        else if (pt == "fixedValue")
        {
            pType = GS_GAS_P_FIXED;
        }
        else if (pt != "zeroGradient")
        {
            refuse("p " + pt + " on " + fvp.name() + " (zeroGradient, fixedValue or totalPressure)");
        }
        const fvPatchScalarField& Tp = T.boundaryField()[patchi];
        int tType = GS_GAS_T_ZERO_GRADIENT;
        scalarField tRef(n, 0.0);
        if (Tp.type() == "fixedValue")
        {
            tType = GS_GAS_T_FIXED;
        }
        else if (Tp.type() == "inletOutlet")
        {
            tType = GS_GAS_T_INLET_OUTLET;
            tRef = refCast<const mixedFvPatchScalarField>(Tp).refValue();
        }
        else if (Tp.type() != "zeroGradient")
        {
            refuse("T " + Tp.type() + " on " + fvp.name() + " (fixedValue, zeroGradient or inletOutlet)");
        }
        forAll(species, si)
        {
            const fvPatchScalarField& yp = Y[si].boundaryField()[patchi];
            const word yt = yp.type();
            int t = GS_GAS_Y_ZERO_GRADIENT;
            scalarField ref(n, 0.0);
            if (yt == "fixedValue")
            {
                t = GS_GAS_Y_FIXED;
                ref = yp;
            }
            else if (yt == "inletOutlet")
            {
                t = GS_GAS_Y_INLET_OUTLET;
                ref = refCast<const mixedFvPatchScalarField>(yp).refValue();
            }
            else if (yt != "zeroGradient")
            {
                refuse(species[si] + " " + yt + " on " + fvp.name() + " (fixedValue, zeroGradient or inletOutlet)");
            }
            for (label i = 0; i < n; i++)
            {
                yType[size_t(si)*nB + b0 + i] = t;
                yRef[size_t(si)*nB + b0 + i] = ref[i];
                Yb[size_t(si)*nB + b0 + i] = yp[i];
            }
        }
        const scalarField deltas(fvp.deltaCoeffs());
        const vectorField pCf(fvp.Cf());
        forAll(fvp, i)
        {
            const label b = b0 + i;
            bCell[b] = fvp.faceCells()[i];
            bUType[b] = uType;
            bPType[b] = pType;
            bPRef[b] = p0[i];
            bTType[b] = tType;
            bTRef[b] = tRef[i];
            bMagSf[b] = fvp.magSf()[i];
            bDelta[b] = deltas[i];
            pB[b] = pp[i];
            Tb[b] = Tp[i];
            hb[b] = h.boundaryField()[patchi][i];
            rhob[b] = rho.boundaryField()[patchi][i];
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
    std::vector<double> Sf(3*nFd), fWeights(nFd), fMagSf(nFd), fDelta(nFd);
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
            // the orthogonal schemes take deltaCoeffs
            fDelta[f] = orthogonal ? mesh.deltaCoeffs()[f] : mesh.nonOrthDeltaCoeffs()[f];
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
    gm.nonOrthDeltaCoeffs = fDelta.data();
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
    gm.bPType = bPDummy.data();
    gm.bD = bD.data();
    gm.bURef = bURef.data();

    // ------------------------------------------------------------ controls
    gsControls ctl;
    std::memset(&ctl, 0, sizeof(ctl));
    ctl.convection = GS_UPWIND;
    ctl.bounded = boundedU ? 1 : 0;
    ctl.laplacianCorrected = laplacianCorrected;
    ctl.nNonOrthCorr = pimpleDict.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
    ctl.pRefCell = -1;
    {
        const dictionary& sp = mesh.solution().solverDict("p");
        ctl.pTolerance = sp.lookup<scalar>("tolerance");
        ctl.pRelTol = sp.lookupOrDefault<scalar>("relTol", 0);
        ctl.pMaxIter = sp.lookupOrDefault<label>("maxIter", 1000);
        ctl.pSetupInterval = sp.lookupOrDefault<label>("amgxSetupInterval", 20);
        ctl.pResetup = sp.lookupOrDefault<Switch>("amgxResetup", false);
        ctl.pAdaptive = sp.lookupOrDefault<Switch>("amgxAdaptiveSetup", false);
        ctl.pAdaptFactor = sp.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        ctl.pGpuAmg = sp.lookupOrDefault<Switch>("gpuAMG", true);
        ctl.pAmgxConfig = nullptr;
        ctl.UTolerance = 1e-6;
        ctl.UMaxIter = 1000;
        if (momentumPredictor)
        {
            const dictionary& sU = mesh.solution().solverDict(sel("U"));
            ctl.UTolerance = sU.lookup<scalar>("tolerance");
            ctl.URelTol = sU.lookupOrDefault<scalar>("relTol", 0);
            ctl.UMaxIter = sU.lookupOrDefault<label>("maxIter", 1000);
        }
    }

    gsFluidControls fc;
    std::memset(&fc, 0, sizeof(fc));
    // gpuFluidFoam's single-fluid thermo is not used on this path
    fc.Cp = 1; fc.Tref = 0; fc.rho0 = 1; fc.mu = 1; fc.rPr = 1;
    fc.Ttol = 1e-4;
    fc.TmaxIter = 100;
    fc.alphaNetForce = 1;
    fc.boundedK = boundedK ? 1 : 0;
    {
        const dictionary& sh = mesh.solution().solverDict(sel("h"));
        fc.hTolerance = sh.lookup<scalar>("tolerance");
        fc.hRelTol = sh.lookupOrDefault<scalar>("relTol", 0);
        fc.hMaxIter = sh.lookupOrDefault<label>("maxIter", 1000);
    }
    fc.turbBounded = 1;
    fc.transient = 1;
    fc.nCorr = nCorr;
    {
        const dictionary& sp = mesh.solution().solverDict(sel("p"));
        fc.pTolFinal = sp.lookup<scalar>("tolerance");
        fc.pRelTolFinal = sp.lookupOrDefault<scalar>("relTol", 0);
        fc.pMaxIterFinal = sp.lookupOrDefault<label>("maxIter", 1000);
    }
    fc.initialMass = gSum(mesh.V().primitiveField()*rho.primitiveField());
    fc.Prt = 1;
    fc.PrtWall = -1;

    gsGasControls gc;
    std::memset(&gc, 0, sizeof(gc));
    gc.nSpecies = N;
    gc.defaultSpecie = defaultSpecie;
    gc.W = sW.data(); gc.Tlow = sTlow.data(); gc.Thigh = sThigh.data();
    gc.Tcommon = sTcommon.data(); gc.highCp = sHi.data(); gc.lowCp = sLo.data();
    gc.As = sAs.data(); gc.Ts = sTs.data();
    gc.RR = RR;
    gc.Tstd = constant::thermodynamic::Tstd;
    gc.schemeY = schemeY; gc.kY = kY;
    gc.schemeK = schemeK; gc.kK = kK; gc.boundedK = boundedK ? 1 : 0;
    gc.schemeU = schemeU; gc.kU = kU;
    gc.momentumPredictor = momentumPredictor ? 1 : 0;
    gc.dpdt = dpdt ? 1 : 0;
    gc.wilke = wilke ? 1 : 0;
    {
        const dictionary& sy = mesh.solution().solverDict(sel("Yi"));
        gc.YTolerance = sy.lookup<scalar>("tolerance");
        gc.YRelTol = sy.lookupOrDefault<scalar>("relTol", 0);
        gc.YMaxIter = sy.lookupOrDefault<label>("maxIter", 1000);
    }

    const char* schemeNames[5] = {"upwind", "limitedLinear", "vanLeer", "linear", "linearUpwind"};
    Info<< gsName << ": " << nC << " cells, " << N << " species (";
    forAll(species, i)
    {
        Info<< (i ? ", " : "") << species[i] << (i == defaultSpecie ? " default" : "");
    }
    Info<< "), hePsiThermo, " << (wilke ? "coefficientWilkeMulticomponentMixture" : "multicomponentMixture")
        << ", janaf, sutherland, perfectGas, laminar, transient (Euler, nCorrectors "
        << nCorr << "), momentumPredictor " << (momentumPredictor ? "yes" : "no")
        << ", dpdt " << (dpdt ? "yes" : "no")
        << ", Laplacian " << (orthogonal ? "orthogonal" : laplacianCorrected ? "corrected" : "uncorrected")
        << ", div(phi,U) " << schemeNames[schemeU] << ", div(phi,Yi_h) " << schemeNames[schemeY]
        << ", div(phi,K) " << schemeNames[schemeK]
        << nl << endl;

    // ------------------------------------------------------------- upload
    gsSolver gs = gsCreate(&gm, &ctl);
    if (!gs)
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }
    std::vector<double> Uc(3*nC), phiAll(nFd + nB), zeroF(nFd + nB, 0.0), zeroC(3*nC, 0.0), zeroB(nB, 0.0);
    for (label c = 0; c < nC; c++)
    {
        for (direction j = 0; j < 3; j++) Uc[3*c+j] = U[c][j];
    }
    for (label f = 0; f < nFd; f++) phiAll[f] = phi[f];
    forAll(mesh.boundary(), patchi)
    {
        const label b0 = mesh.boundary()[patchi].start() - nFd;
        forAll(mesh.boundary()[patchi], i)
        {
            phiAll[nFd + b0 + i] = phi.boundaryField()[patchi][i];
        }
    }
    if
    (
        gsSetFields(gs, Uc.data(), p.primitiveField().cdata(), phiAll.data(), Ub.data(), pB.data())
     || gsFluidInit
        (
            gs, &fc, bTType.data(),
            T.primitiveField().cdata(), Tb.data(), h.primitiveField().cdata(), hb.data(),
            p.primitiveField().cdata(), pB.data(), pB.data(),
            rho.primitiveField().cdata(), rhob.data(),
            zeroC.data(), zeroB.data(), zeroF.data(), zeroC.data()
        )
     || gsGasInit
        (
            gs, &gc, Yc.data(), Yb.data(), yType.data(), yRef.data(),
            bTType.data(), bTRef.data(), bPType.data(), bPRef.data(), dC.data()
        )
    )
    {
        FatalErrorInFunction << "GPU set-up failed: " << gsLastError() << exit(FatalError);
    }

    // ---------------------------------------------------------------- run
    std::vector<double> pC(nC), Tc(nC), pcU(nC), pbU(nB), rhoc(nC);
    auto download = [&]()
    {
        if
        (
            gsFluidGetFields
            (
                gs, Uc.data(), Ub.data(), pC.data(), pB.data(), phiAll.data(),
                Tc.data(), Tb.data(), pcU.data(), pbU.data(), rhoc.data(), rhob.data()
            )
         || gsSpeciesGetFields(gs, Yc.data(), Yb.data())
        )
        {
            FatalErrorInFunction << "GPU read-back failed: " << gsLastError() << exit(FatalError);
        }
        for (label c = 0; c < nC; c++)
        {
            U.primitiveFieldRef()[c] = vector(Uc[3*c], Uc[3*c+1], Uc[3*c+2]);
            p.primitiveFieldRef()[c] = pC[c];
            T.primitiveFieldRef()[c] = Tc[c];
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
            scalarField ppB(n), tB(n), rB(n), fB(n), yB(n);
            for (label i = 0; i < n; i++)
            {
                const label b = b0 + i;
                uB[i] = vector(Ub[3*b], Ub[3*b+1], Ub[3*b+2]);
                ppB[i] = pB[b]; tB[i] = Tb[b]; rB[i] = rhob[b];
                fB[i] = phiAll[nFd + b];
            }
            U.boundaryFieldRef()[patchi] == uB;
            p.boundaryFieldRef()[patchi] == ppB;
            T.boundaryFieldRef()[patchi] == tB;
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
            gsGasStep(gs, runTime.deltaTValue(), &rep, &frep)
         || gsSpeciesGetReport(gs, yInit.data(), yFinal.data(), yIters.data())
        )
        {
            FatalErrorInFunction << "GPU time step failed: " << gsLastError() << exit(FatalError);
        }
        const char* cn[3] = {"Ux", "Uy", "Uz"};
        for (int k = 0; momentumPredictor && k < 3; k++)
        {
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
        Info<< "GPU Jacobi:  Solving for h, Initial residual = " << frep.hInitial
            << ", Final residual = " << frep.hFinal << ", No Iterations " << frep.hIters << nl;
        for (label corr = 0; corr < nCorr; corr++)
        {
            Info<< "GPU " << (ctl.pGpuAmg ? "gpuAMG" : "AmgX") << ":  Solving for p, Initial residual = "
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

} // namespace
