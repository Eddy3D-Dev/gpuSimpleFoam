#!/bin/bash
#SBATCH -J amgx-build
#SBATCH -N 1 -c 24 --mem=64G
#SBATCH -t 03:00:00
#SBATCH -p ice-cpu
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/amgx-build-%j.log
# AmgX 2.5 as a shared library, no MPI (gpuSimpleFoam is serial), for A100 / A40 / L40S.
set -uo pipefail
R=$HOME/scratch/gsf; mkdir -p $R && cd $R
module load gcc/12.3.0 cuda/12.6.1 cmake/3.30.2
[ -d AMGX ] || git clone --recursive --depth 1 -b v2.5.0 https://github.com/NVIDIA/AMGX.git
mkdir -p AMGX/build && cd AMGX/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_NO_MPI=ON -DCUDA_ARCH="80;86;89" \
  -DCMAKE_INSTALL_PREFIX=$R/amgx-install 2>&1 | tail -25
make -j 24 amgxsh 2>&1 | tail -40
rc=$?
echo "$(date) make rc=$rc"
mkdir -p $R/amgx-install/include $R/amgx-install/lib
cp -v ../include/amgx_c.h ../include/amgx_config.h $R/amgx-install/include/ 2>&1
find . -name "libamgxsh.so*" -exec cp -v {} $R/amgx-install/lib/ \;
echo "DONE amgx-build"
