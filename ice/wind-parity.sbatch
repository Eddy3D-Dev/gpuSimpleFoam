#!/bin/bash
#SBATCH -J gsf-windpar
#SBATCH -N 1 -c 4 --mem=24G
#SBATCH -t 00:45:00
#SBATCH -p ice-gpu --gres=gpu:1 -C "L40S|A40|A100-40GB|A100-80GB"
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/windpar-%j.log
# The wind-only GPU solver against OpenFOAM's own incompressibleFluid on upstream's tutorial. The
# CPU solver runs N0 iterations; from that state both advance by 1 and by N1 iterations with every
# linear solve converged (1e-11), and the cell fields are compared. This is the control for the
# buoyant comparison in urbanMicroclimateFoam: what the unmodified solver path differs by.
# The N1 comparison is read against the CPU run repeated with another smoother (still 1e-11):
# what a round-off-size change grows to in N1 iterations of this case.
# Expected on the faces: epsilon on wall-function faces whose cell the nut cap raised. The driver
# writes the cell value there, OpenFOAM keeps the wall-function value; both are overwritten in
# the next iteration before anything reads them.
set -uo pipefail
R=$HOME/scratch/gsf; N0=${N0:-300}; N1=${N1:-200}
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
export AMGX_DIR=$R/amgx-install
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/gpuSimpleFoam-fork && GS_CUDA_ARCH="80 86 89" ./Allwmake > $R/windpar-build.log 2>&1; echo "Allwmake rc=$?"
W=$(mktemp -d /tmp/gsfw.XXXXXX); cp -r tutorials/windAroundBuildingsPorous $W/base; cd $W/base
for a in surfaceFeatures blockMesh snappyHexMesh createZones; do $a > log.$a 2>&1 || { echo "$a failed"; tail -5 log.$a; exit 1; }; done
set_ctl() { foamDictionary system/controlDict -entry endTime -set $1 > /dev/null; foamDictionary system/controlDict -entry writeInterval -set $2 > /dev/null; }
set_ctl $N0 $N0
s=$(date +%s); foamRun > log.cpu0 2>&1; echo "CPU start run rc=$? $N0 iterations $(( $(date +%s) - s )) s, $(grep -c '^Time =' log.cpu0) steps, cells $(grep -m1 -oE 'cells: +[0-9]+' log.snappyHexMesh | tail -1)"
ls -d [0-9]* | tr '\n' ' '; echo
# every linear solve to 1e-11, and no early stop on residualControl
sed -i -E -e 's/(tolerance +)[0-9.e-]+;/\11e-11;/' -e 's/(relTol +)[0-9.e-]+;/\10;/' -e 's/ 1e-5;/ 1e-30;/g' system/fvSolution
for n in 1 $N1; do
    for side in cpu gpu; do
        d=$W/$side$n; cp -r $W/base $d; cd $d; set_ctl $((N0 + n)) $((N0 + n))   # one write, at the end, by both solvers
        s=$(date +%s.%N)
        if [ $side = cpu ]; then foamRun > log.run 2>&1; else gpuSimpleFoam > log.run 2>&1; fi
        printf "%s +%d rc=%d wall %.1f s, wrote %s\n" $side $n $? $(echo "$(date +%s.%N) - $s" | bc) "$(ls -d [0-9]* | tr '\n' ' ')"
        grep -E "Solving for (Ux|p)," log.run | tail -2 | cut -c1-150
    done
    echo "--- +$n: GPU vs CPU"; python3 $R/umf-stage/ice/compare_fields.py $W/cpu$n $W/gpu$n $((N0 + n)) . U p k epsilon nut
    python3 $R/umf-stage/ice/bfdiff.py $W/cpu$n $W/gpu$n $((N0 + n)) . nut U k epsilon p | grep -v ' 0.000e+00 '
done
d=$W/ctl$N1; cp -r $W/base $d; cd $d; set_ctl $((N0 + N1)) $((N0 + N1)); sed -i 's/symGaussSeidel/GaussSeidel/' system/fvSolution
foamRun > log.run 2>&1; echo "ctl +$N1 rc=$? symGaussSeidel left: $(grep -c symGaussSeidel system/fvSolution)"
echo "--- +$N1: CPU with GaussSeidel vs CPU"; python3 $R/umf-stage/ice/compare_fields.py $W/cpu$N1 $W/ctl$N1 $((N0 + N1)) . U p k epsilon nut
cd $W/cpu1 && postProcess -func writeCellCentres -time $((N0 + 1)) > log.C 2>&1
rm -rf $R/windpar-keep; mkdir -p $R/windpar-keep; cp -r $W/cpu1 $W/gpu1 $R/windpar-keep/
python3 $R/umf-stage/ice/where.py $R/windpar-keep/cpu1 $R/windpar-keep/gpu1 $((N0 + 1)) . U p k epsilon nut 2>&1 | grep -v "^   cell" | cut -c1-260 | head -12
rm -rf $W
echo "DONE gsf-windpar"
