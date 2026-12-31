// Case reading that gpuSimpleFoam and gpuFluidFoam share: what a function
// object reads of the fields the GPU holds, the porosityForce fvModel and the
// meanVelocityForce fvConstraint.
//
// Included inside each front end's anonymous namespace, after refuse(), whose
// message names that front end.

//- What a function object reads of the fields the GPU holds
enum class hostReads
{
    never,    //!< nothing
    write,    //!< in write() only; its execute() does nothing
    always    //!< in execute() or write(), or the type is not listed below
};

//- From the OpenFOAM 14 sources.  A type goes in here only after reading its
//  execute() and write(), and only if it does not use old-time fields (those
//  would need the copy of the iteration before as well).
hostReads functionObjectReads(const word& type)
{
    for (const char* t : {"stopAtFile", "stopAtClockTime", "stopAtTimeStep",
        "residuals", "time", "timeStep", "userTimeStep"})
    {
        if (type == t) return hostReads::never;
    }
    for (const char* t : {"volFieldValue", "surfaceFieldValue", "probes",
        "patchProbes", "sets", "surfaces", "forces", "forceCoeffs"})
    {
        if (type == t) return hostReads::write;
    }
    return hostReads::always;
}

//- May this control fire at the current time?  Asked without calling
//  timeControl::execute(), which advances its state.  True for every control
//  whose answer is not certain.
bool controlMayFire
(
    const Foam::timeControl& control,
    const dictionary& dict,
    const word& prefix,
    const Time& runTime
)
{
    if (!control.active())
    {
        return false;
    }
    switch (control.control())
    {
        case Foam::timeControl::timeControls::timeStep:
        {
            if (prefix == "write" && dict.found("outputControl"))
            {
                return true;    // the deprecated names
            }
            const label n = dict.lookupOrDefault<label>(prefix + "Interval", 0);
            return n <= 1 || runTime.timeIndex() % n == 0;
        }
        case Foam::timeControl::timeControls::writeTime:
        case Foam::timeControl::timeControls::outputTime:
        {
            return
                runTime.writeTime()
             || runTime.timeIndex() == runTime.startTimeIndex();
        }
        case Foam::timeControl::timeControls::none:
        {
            return false;
        }
        default:
        {
            return true;
        }
    }
}

//- Does any function object read the fields when the list executes at the
//  current time?
bool functionObjectsReadFields(const Time& runTime)
{
    const functionObjectList& fos = runTime.functionObjects();
    for (label i = 0; i < fos.size(); i++)
    {
        const functionObject& fo = fos[i];
        if (!isA<functionObjects::timeControl>(fo))
        {
            // no control: execute() and write() run every iteration
            if (functionObjectReads(fo.type()) != hostReads::never) return true;
            continue;
        }
        const functionObjects::timeControl& tc =
            refCast<const functionObjects::timeControl>(fo);
        const hostReads reads = functionObjectReads(tc.filter().type());
        if (reads == hostReads::never) continue;
        if
        (
            reads == hostReads::always
         || functionObject::postProcess
         || !fos.isDict(fo.name())
         || controlMayFire(tc.writeControl(), fos.subDict(fo.name()), "write", runTime)
        )
        {
            return true;
        }
    }
    return false;
}

//- A Function1 entry's value where it is a constant, else NaN
scalar constantEntry
(
    const Time& runTime, const dictionary& d, const word& key, const dimensionSet& dims
)
{
    const autoPtr<Function1<scalar>> f
    (
        Function1<scalar>::New(key, runTime.userUnits(), dims, d)
    );
    return f->constant() ? f->value(0) : NaN;
}

//- A named cellZone's cells, or every cell for "all"
labelList zoneCells(const fvMesh& mesh, const word& zone, const string& what)
{
    if (zone == "all")
    {
        return identityMap(mesh.nCells());
    }
    const label zi = mesh.cellZones().findIndex(zone);
    if (zi < 0)
    {
        refuse("the " + what + " cellZone " + zone + " (not found)");
    }
    return labelList(static_cast<const labelList&>(mesh.cellZones()[zi]));
}

//- OpenFOAM's fvModel::coeffs()/fvConstraint::coeffs(): <type> or
//  <type>Coeffs, else the dictionary itself
const dictionary& modelCoeffs(const dictionary& md, const word& type)
{
    return
        md.found(type) ? md.subDict(type)
      : md.found(type + "Coeffs") ? md.subDict(type + "Coeffs")
      : md;
}

//- A porosityForce fvModel's DarcyForchheimer tensors, added to each cell
//  of its zone (porCell, porD, porF: sized here on the first one)
void readPorosity
(
    const fvMesh& mesh, const word& name, const dictionary& md,
    std::vector<int>& porCell, std::vector<double>& porD, std::vector<double>& porF
)
{
    const dictionary& pd = modelCoeffs(md, "porosityForce");
    const word ptype(pd.lookup("type"));
    if (ptype != "DarcyForchheimer")
    {
        refuse("the porosity model " + ptype);
    }
    const dictionary& cd = pd.optionalSubDict(ptype + "Coeffs");
    const vector dXYZ = dimensionedVector("d", dimless/sqr(dimLength), cd).value();
    const vector fXYZ = dimensionedVector("f", dimless/dimLength, cd).value();
    if (cmptMin(dXYZ) < 0 || cmptMin(fXYZ) < 0)
    {
        refuse("negative porosity coefficients");
    }
    autoPtr<coordinateSystem> cs(coordinateSystem::New(mesh, cd));
    if (!cs->R().uniform())
    {
        refuse("a non-uniform porosity coordinate system");
    }
    tensor D(Zero), F(Zero);
    D.xx() = dXYZ.x(); D.yy() = dXYZ.y(); D.zz() = dXYZ.z();
    F.xx() = 0.5*fXYZ.x(); F.yy() = 0.5*fXYZ.y(); F.zz() = 0.5*fXYZ.z();
    D = cs->R().transform(Zero, D);
    F = cs->R().transform(Zero, F);
    const word zone(pd.lookup("cellZone"));
    const label zi = mesh.cellZones().findIndex(zone);
    if (zi < 0)
    {
        refuse("the porous cellZone " + zone + " (not found)");
    }
    if (porD.empty())
    {
        porD.assign(9*mesh.nCells(), 0);
        porF.assign(9*mesh.nCells(), 0);
        porCell.assign(mesh.nCells(), 0);
    }
    for (const label c : mesh.cellZones()[zi])
    {
        porCell[c] = 1;
        for (direction k = 0; k < 9; k++)
        {
            porD[9*c + k] += D[k];
            porF[9*c + k] += F[k];
        }
    }
    Info<< "porosityForce " << name << ": zone " << zone
        << " (" << mesh.cellZones()[zi].size() << " cells), D " << D
        << ", F " << F << endl;
}

//- The case's meanVelocityForce constraints, in the file's order, as
//  gsSetMeanVelocityForces takes them
struct meanVelocityForces
{
    std::vector<word> names;
    std::vector<int> start, cells;
    std::vector<double> Ubar, relax, gradP;

    meanVelocityForces() : start(1, 0) {}

    bool empty() const { return names.empty(); }
    int size() const { return int(names.size()); }

    void read(const fvMesh& mesh, const word& name, const dictionary& md)
    {
        const dictionary& cd = modelCoeffs(md, "meanVelocityForce");
        if (cd.lookupOrDefault<word>("U", "U") != "U")
        {
            refuse("meanVelocityForce on a field other than U");
        }
        if (cd.isDict("cellZone"))
        {
            refuse("a dictionary meanVelocityForce cellZone (a name or \"all\" only)");
        }
        const word zone(cd.lookup("cellZone"));
        const labelList zc(zoneCells(mesh, zone, "meanVelocityForce"));
        if (zc.empty())
        {
            refuse("the meanVelocityForce cellZone " + zone + " (it has no cells)");
        }
        for (const label c : zc) cells.push_back(int(c));
        start.push_back(int(cells.size()));
        const vector Ub(cd.lookup<vector>("Ubar"));
        for (direction j = 0; j < 3; j++) Ubar.push_back(Ub[j]);
        relax.push_back(cd.lookupOrDefault<scalar>("relaxation", 1));
        // the gradient a restart continues from, as OpenFOAM reads it
        scalar g = 0;
        IFstream props(mesh.time().timePath()/"uniform"/(name + "Properties"));
        if (props.good())
        {
            dictionary(dictionary::null, props).lookup("gradient") >> g;
        }
        gradP.push_back(g);
        names.push_back(name);
        Info<< "meanVelocityForce " << name << ": zone " << zone << " ("
            << zc.size() << " cells), Ubar " << Ub
            << ", initial pressure gradient " << g << endl;
    }

    //- OpenFOAM's log line, with the gradient the GPU holds
    void report(gsSolver gs)
    {
        if (empty()) return;
        std::vector<double> ave(names.size());
        gsGetMeanVelocityForces(gs, ave.data(), gradP.data());
        for (size_t i = 0; i < names.size(); i++)
        {
            Info<< "Pressure gradient source " << names[i] << ": uncorrected Ubar = " << ave[i]
                << ", pressure gradient = " << gradP[i] << endl;
        }
    }

    //- uniform/<name>Properties, as OpenFOAM writes it for a restart
    void write(const fvMesh& mesh) const
    {
        for (size_t i = 0; i < names.size(); i++)
        {
            timeIOdictionary props
            (
                IOobject
                (
                    names[i] + "Properties", mesh.time().name(), "uniform", mesh,
                    IOobject::NO_READ, IOobject::NO_WRITE
                )
            );
            props.add("gradient", gradP[i]);
            props.regIOobject::write();
        }
    }
};
