#!/bin/sh
# run.sh WORK [double|single]: a warm, ventilated room with everything gpuFluidFoam takes in
# a steady run, solved by foamRun and by gpuFluidFoam from the same start, and compared.
#   double  tolerances 1e-13, 5 iterations: the fields agree to round-off (a card, tests/cpu)
#   single  tolerances 1e-6, 5 iterations: the Metal build, which has no double precision
# Needs OpenFOAM 14 sourced and gpuFluidFoam on PATH. WORK must not exist.
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: run.sh WORK [double|single]}
mode=${2:-double}
case $mode in
    double) tol=1e-13; limit=1e-9 ;;
    single) tol=1e-6; limit=1e-3 ;;
    *) echo "double or single, not $mode"; exit 2 ;;
esac
for x in python3 foamRun gpuFluidFoam; do
    command -v $x > /dev/null || { echo "$x is not on PATH"; exit 2; }
done
mkdir -p "$(dirname "$work")"
mkdir "$work"
cp -R "$here/case" "$work/foamRun"
cd "$work"
foamDictionary foamRun/system/fvSolution -entry pTol -set $tol > /dev/null
blockMesh -case foamRun > log.blockMesh
createZones -case foamRun > log.createZones
cp -R foamRun gpuFluidFoam
# the control: the same solver with 250 W in place of 300 W must fail the comparison
cp -R foamRun control
foamDictionary control/constant/fvModels -entry heatSource/Q -set 250 > /dev/null
foamRun -case foamRun > log.foamRun
foamRun -case control > log.control
(cd gpuFluidFoam && gpuFluidFoam) > log.gpuFluidFoam || { tail -30 log.gpuFluidFoam; exit 1; }
rc=0
python3 "$here/../validate/compare.py" foamRun control --tol $limit > log.compareControl || rc=$?
grep -q '^T ' log.compareControl || { cat log.compareControl; exit 1; }
[ $rc = 1 ] || { echo "the comparison does not see 250 W in place of 300 W"; exit 1; }
python3 "$here/../validate/compare.py" foamRun gpuFluidFoam --tol $limit || {
    # where it goes wrong, and from which iteration on
    for t in 1 2 3 4 5; do
        python3 "$here/../validate/compare.py" foamRun gpuFluidFoam --time $t --worst 4
    done
    exit 1
}
grep "Pressure gradient" log.foamRun | tail -1
grep "Pressure gradient" log.gpuFluidFoam | tail -1
