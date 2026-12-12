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
W=$(mktemp -d /tmp/gsfw.XXXXXX)
if [ -n "${CASE:-}" ]; then
    # CASE=<folder under $R>: an Eddy3D wind study of one direction (E3D build-case --write-scripts) in
    # place of the tutorial, meshed and initialised by the chains of its own scripts (mesh.sh and
    # prep.sh, written by ice/eddy3d-native.py). For COLD=1.
    cp -r $R/$CASE $W/study; export STUDY=$W/study
    for a in mesh prep; do bash $STUDY/$a.sh > $W/log.$a 2>&1 || { echo "$a failed"; tail -5 $W/log.$a; exit 1; }; done
    D=$(ls -d $STUDY/case_*); rm $D/constant/polyMesh; cp -r $STUDY/mesh/constant/polyMesh $D/constant/; mv $D $W/base; cd $W/base
    foamDictionary system/controlDict -entry writeFormat -set ascii > /dev/null   # compare_fields.py reads text
    foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null   # the +N runs continue; Eddy3D writes startTime 0
    cp $W/log.mesh log.snappyHexMesh
else
    cp -r tutorials/windAroundBuildingsPorous $W/base; cd $W/base
    for a in surfaceFeatures blockMesh snappyHexMesh createZones; do $a > log.$a 2>&1 || { echo "$a failed"; tail -5 log.$a; exit 1; }; done
fi
set_ctl() { foamDictionary system/controlDict -entry endTime -set $1 > /dev/null; foamDictionary system/controlDict -entry writeInterval -set $2 > /dev/null; }
# the yardstick run: the pressure smoother swapped for the other of the two
swap() { if grep -q symGaussSeidel system/fvSolution; then sed -i 's/symGaussSeidel/GaussSeidel/' system/fvSolution; else sed -i 's/GaussSeidel/symGaussSeidel/' system/fvSolution; fi; echo "yardstick p smoother: $(foamDictionary system/fvSolution -entry solvers/p/smoother -value)"; }
# PROBES="(x y z) ...": U and p at those points every iteration of every run, read by ice/probe_stats.py
if [ -n "${PROBES:-}" ]; then
    echo "probesWhere { type probes; libs (\"libsampling.so\"); writeControl timeStep; writeInterval 1; fields (U p); probeLocations ($PROBES); }" >> system/functions
fi
set_ctl $N0 ${WI:-$N0}
s=$(date +%s); foamRun > log.cpu0 2>&1; echo "CPU start run rc=$? $N0 iterations $(( $(date +%s) - s )) s, $(grep -c '^Time =' log.cpu0) steps, cells $(grep -oE 'cells: *[0-9]+' log.snappyHexMesh | tail -1 | tail -1)"
ls -d [0-9]* | tr '\n' ' '; echo
# COLD=1: the cold start itself, at the case's own tolerances, each run against the CPU start run:
# the GPU with the driver's default (one AMG hierarchy kept for 20 solves), the GPU with
# amgxAdaptiveSetup, and the CPU with another smoother as the yardstick. "longest lagged pass" is
# the most iterations a pressure pass took on a hierarchy that was not rebuilt for it.
# This tutorial does not converge: its pressure residual stays near 0.035 from iteration 500 on, so
# two runs at one iteration differ by where each is in its cycle. WI=<n> writes every n iterations
# and also compares the fields averaged over the writes of the last two thirds of the run.
# The first GPU run of a job pays the start-up (about 30 s): read "solver clock", not "wall".
if [ -n "${COLD:-}" ]; then
    # a run that residualControl ended early is compared at its own last iteration
    last() { L=$(ls -d [0-9]* | sort -g | tail -1); [ $L = $N0 ] || ln -s $L $N0; }
    last
    cold() {   # name, program, optional "key value" for the pressure solver
        d=$W/$1; mkdir $d; cp -r $W/base/0 $W/base/constant $W/base/system $d/; cd $d
        [ -n "${3:-}" ] && foamDictionary system/fvSolution -entry solvers/p/${3% *} -set ${3#* } > /dev/null
        [ $1 = coldctl ] && swap
        s=$(date +%s.%N); GS_DEBUG=1 $2 > log.run 2>&1
        printf "%s rc=%d wall %.1f s, %d iterations, solver clock %s s, wrote %d times\n" $1 $? $(echo "$(date +%s.%N) - $s" | bc) $(grep -c '^Time =' log.run) "$(grep -oE '^ExecutionTime = [0-9.]+' log.run | tail -1 | cut -d' ' -f3)" $(ls -d [0-9]* | wc -l)
        last
        if [ $2 = gpuSimpleFoam ]; then
            echo "$1 adaptive setups: $(grep -c 'adaptive setup' log.run), lagged passes: $(grep 'p pass' log.run | grep -vc 'fresh setup'), of 30 iterations or more: $(grep 'p pass' log.run | grep -v 'fresh setup' | awk '$4+0 >= 30' | wc -l), longest lagged pass: $(grep 'p pass' log.run | grep -v 'fresh setup' | awk '{ if ($4+0 > m) m = $4+0 } END { print m+0 }') iterations"
        fi
        both $W/base $d "$1 vs CPU"
    }
    both() {   # case A, case B, title: at the last iteration, and averaged over the writes when there are several
        echo "--- cold start, iteration $N0: $3"; python3 $R/umf-stage/ice/compare_fields.py $1 $2 $N0 . U p k epsilon nut
        [ -z "${WI:-}" ] && return
        echo "--- cold start, mean of iterations $((N0 / 3)) to $N0: $3"; python3 $R/umf-stage/ice/compare_fields.py $1 $2 $((N0 / 3)):$N0 . U p k epsilon nut
    }
    # cell centres, so each comparison names its worst cell (compare_fields.py, CENTRES)
    (cd $W/base && { foamPostProcess -func writeCellCentres -time 0 || postProcess -func writeCellCentres -time 0; } > log.C 2>&1)
    if [ -f $W/base/0/C ]; then export CENTRES=$W/base/0/C; else echo "no cell centres: $(tail -1 $W/base/log.C)"; fi
    # the second GPU run takes the other amgxAdaptiveSetup (Eddy3D writes yes; the driver's default is no)
    A2=true; grep -qE 'amgxAdaptiveSetup +(yes|true|on);' $W/base/system/fvSolution && A2=false
    cold coldgpu gpuSimpleFoam
    cold coldgpua gpuSimpleFoam "amgxAdaptiveSetup $A2"
    both $W/coldgpu $W/coldgpua "GPU as written vs GPU with amgxAdaptiveSetup $A2"
    cold coldctl foamRun
    # against the second CPU run too: a difference that is the GPU's shows against both
    both $W/coldctl $W/coldgpu "coldgpu vs the CPU with the other smoother"
    if [ -n "${PROBES:-}" ]; then   # a second CPU yardstick (a tighter pressure solve), and what every run did at the probes
        cold coldctl2 foamRun "relTol 0.05"
        python3 $R/gpuSimpleFoam-fork/ice/probe_stats.py $((N0 / 3)) $W/base $W/coldctl $W/coldctl2 $W/coldgpu $W/coldgpua
        mkdir -p $R/windpar-probes; for d in base coldctl coldctl2 coldgpu coldgpua; do cp $W/$d/postProcessing/probesWhere/0/U $R/windpar-probes/$d.U; done
    fi
    mkdir -p $R/windpar-out; for d in coldgpu coldgpua; do cp $W/$d/log.run $R/windpar-out/$d.log; done
    rm -rf $W; echo "DONE gsf-windpar cold"; exit 0
fi
# every linear solve to 1e-11, and no early stop on residualControl
sed -i -E -e 's/(tolerance +)[0-9.e-]+;/\11e-11;/' -e 's/(relTol +)[0-9.e-]+;/\10;/' -e 's/ 1e-5;/ 1e-30;/g' system/fvSolution
[ -n "${CASE:-}" ] && foamDictionary system/fvSolution -entry SIMPLE/residualControl -remove > /dev/null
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
d=$W/ctl$N1; cp -r $W/base $d; cd $d; set_ctl $((N0 + N1)) $((N0 + N1)); swap
foamRun > log.run 2>&1; echo "ctl +$N1 rc=$?"
echo "--- +$N1: CPU with the other smoother vs CPU"; python3 $R/umf-stage/ice/compare_fields.py $W/cpu$N1 $W/ctl$N1 $((N0 + N1)) . U p k epsilon nut
cd $W/cpu1 && postProcess -func writeCellCentres -time $((N0 + 1)) > log.C 2>&1
rm -rf $R/windpar-keep; mkdir -p $R/windpar-keep; cp -r $W/cpu1 $W/gpu1 $R/windpar-keep/
# where.py reads a text mesh; an Eddy3D study's mesh is binary
[ -z "${CASE:-}" ] && python3 $R/umf-stage/ice/where.py $R/windpar-keep/cpu1 $R/windpar-keep/gpu1 $((N0 + 1)) . U p k epsilon nut 2>&1 | grep -v "^   cell" | cut -c1-260 | head -12
rm -rf $W
echo "DONE gsf-windpar"
