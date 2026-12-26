// timedSolver: "solver timed; timedSolver GAMG;" runs the named solver and
// prints its wall time per solve, the construction included (GAMG coarsens
// its matrix there), between two barriers. For the GAMG/gpuAMG comparison.
//
// This file is part of gpuSimpleFoam (GPL v3, see the LICENSE file).
#include "lduMatrix.H"
#include "addToRunTimeSelectionTable.H"
#include "PstreamReduceOps.H"

#include <chrono>
#include <cmath>

namespace Foam
{

class timedSolver
:
    public lduMatrix::solver
{
    static scalar now()
    {
        label sync = 0;
        reduce(sync, sumOp<label>());
        return std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
    }

public:

    TypeName("timed");

    timedSolver
    (
        const word& fieldName,
        const lduMatrix& matrix,
        const FieldField<Field, scalar>& bou,
        const FieldField<Field, scalar>& inter,
        const lduInterfaceFieldPtrsList& interfaces,
        const dictionary& controls
    )
    :
        lduMatrix::solver(fieldName, matrix, bou, inter, interfaces, controls)
    {}

    virtual solverPerformance solve
    (
        scalarField& psi, const scalarField& source, const direction cmpt = 0
    ) const
    {
        dictionary d(controlDict_);
        d.set("solver", word(controlDict_.lookup("timedSolver")));
        const scalar t0 = now();
        const solverPerformance p = lduMatrix::solver::New
        (
            fieldName_, matrix_, interfaceBouCoeffs_, interfaceIntCoeffs_, interfaces_, d
        )->solve(psi, source, cmpt);
        const scalar t1 = now();
        Info<< "timedSolver " << fieldName_ << " ms " << t1 - t0 << " at " << std::fmod(t1, 1e8) << endl;
        return p;
    }
};

defineTypeNameAndDebug(timedSolver, 0);
lduMatrix::solver::addsymMatrixConstructorToTable<timedSolver>
    addtimedSolverSymMatrixConstructorToTable_;

}
