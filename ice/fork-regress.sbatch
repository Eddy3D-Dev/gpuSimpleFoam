#!/bin/bash
#SBATCH -J gsf-fork
#SBATCH -N 1 -c 8 --mem=32G
#SBATCH -t 01:00:00
#SBATCH -p ice-gpu --gres=gpu:l40s:1
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/fork-%j.log
# Builds the fork (buoyant mode added) and reruns upstream's tutorial: the non-buoyant path must
# reproduce the upstream baseline (baseline-out/log.gpuSimpleFoam) line for line.
set -uo pipefail
R=$HOME/scratch/gsf; cd $R
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
export AMGX_DIR=$R/amgx-install
cd $R/gpuSimpleFoam-fork
GS_CUDA_ARCH="89" ./Allwmake 2>&1 | grep -v "ptxas warning" | tail -60
rc=${PIPESTATUS[0]}; echo "$(date) Allwmake rc=$rc"; [ $rc -eq 0 ] || { echo "DONE gsf-fork (build failed)"; exit 1; }
RUN=$(mktemp -d /tmp/gsf.XXXXXX); cp -r tutorials/windAroundBuildingsPorous $RUN/case; cd $RUN/case
./Allrun; echo "$(date) Allrun rc=$?"
strip() { grep -E "Solving for|continuity" "$1" | tail -2000; }
if diff <(strip log.gpuSimpleFoam) <(strip $R/baseline-out/log.gpuSimpleFoam) > $R/fork-diff.txt; then echo "REGRESSION OK: last 2000 residual lines identical to upstream"; else echo "REGRESSION DIFFERS: $(wc -l < $R/fork-diff.txt) diff lines"; head -12 $R/fork-diff.txt; fi
tail -6 log.gpuSimpleFoam
rm -rf $RUN
echo "DONE gsf-fork"
