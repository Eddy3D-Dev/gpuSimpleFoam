#!/bin/bash
#SBATCH -J gsf-baseline
#SBATCH -N 1 -c 8 --mem=32G
#SBATCH -t 01:30:00
#SBATCH -p ice-gpu --gres=gpu:l40s:1
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/baseline-%j.log
# Unmodified upstream gpuSimpleFoam on its own tutorial: the number to hold every later change against.
# Upstream's win.13 reference: 185,237 cells, 3000 iterations, mean |U| 7.1808, max 21.1285.
set -uo pipefail
R=$HOME/scratch/gsf; cd $R
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
export AMGX_DIR=$R/amgx-install
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
SRC=${SRC:-$R/gpuSimpleFoam-upstream}
[ -d $SRC ] || git clone https://github.com/dhanninacs/gpuSimpleFoam.git $SRC
cd $SRC && git log --oneline -1
GS_CUDA_ARCH="80 86 89" ./Allwmake 2>&1 | tail -15
rc=$?
echo "$(date) Allwmake rc=$rc"
RUN=$(mktemp -d /tmp/gsf.XXXXXX); cp -r tutorials/windAroundBuildingsPorous $RUN/case; cd $RUN/case
./Allrun
rc=$?
echo "$(date) Allrun rc=$rc"
for l in log.*; do echo "== $l: $(tail -3 $l | tr '\n' ' ' | cut -c1-200)"; done
grep -E "^\s+cells:|nCells" log.snappyHexMesh log.createZones 2>/dev/null | tail -3
tail -40 log.gpuSimpleFoam
mkdir -p $R/baseline-out && cp log.* $R/baseline-out/
rm -rf $RUN
echo "DONE gsf-baseline"
