#!/bin/bash
#SBATCH -J of14-build
#SBATCH -N 1 -c 24 --mem=64G
#SBATCH -t 05:00:00
#SBATCH -p ice-cpu
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/of14-build-%j.log
# OpenFOAM 14 (openfoam.org) from source on PACE ICE: the cluster ships only openfoam-org 9/10.
set -uo pipefail
R=$HOME/scratch/gsf; mkdir -p $R && cd $R
module load gcc/12.3.0 openmpi/4.1.5
[ -d OpenFOAM-14 ] || git clone --depth 1 https://github.com/OpenFOAM/OpenFOAM-14.git
[ -d ThirdParty-14 ] || git clone --depth 1 https://github.com/OpenFOAM/ThirdParty-14.git
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
echo "$(date) WM_PROJECT_DIR=$WM_PROJECT_DIR WM_OPTIONS=$WM_OPTIONS on $(hostname)"
(cd ThirdParty-14 && ./Allwmake -j 24) 2>&1 | tail -40
(cd OpenFOAM-14 && ./Allwmake -j 24 -q) 2>&1 | tail -150
rc=$?
echo "$(date) build rc=$rc"
which foamRun blockMesh snappyHexMesh && foamRun -help | head -5
echo "DONE of14-build"
