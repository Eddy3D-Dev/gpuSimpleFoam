#!/usr/bin/env bash
# The OpenFOAM half of the Windows build: gpuSimpleFoam.exe, gpuPimpleFoam.exe and gpuFluidFoam.exe, cross-built
# from this checkout's commit by FoamWin's own scripts/build-gpusimple.sh against the DLLs of the pinned FoamWin
# release. Needs the output folder of build-dll.ps1 (the CUDA half). Pins: windows/pins.
#
#   GPU_DLL_DIR=<that folder> windows/build-exe.sh
#
# Writes dist/eddy3d-gpusimple-of14-win64-<foamwin tag>-<commit>.zip, to be unpacked into eddy3d-solvers\:
#   bin/amgx/{gpuSimpleFoam,gpuPimpleFoam,gpuFluidFoam}.exe  bin/amgx/gpuSimple.dll  manifest-gpu.txt  LICENSE-gpuSimpleFoam.txt
#
# Prerequisites (Ubuntu 24.04): g++-mingw-w64-x86-64-win32, libeigen3-dev, flex, curl, unzip, git, python3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pin() { sed -n "s/^$1=//p" "$SCRIPT_DIR/pins" | tr -d '\r'; }
FOAMWIN_TAG="$(pin FOAMWIN_TAG)"
FOAMWIN_ZIP_SHA256="$(pin FOAMWIN_ZIP_SHA256)"
GPUSIMPLE_REPO=https://github.com/Eddy3D-Dev/gpuSimpleFoam.git
GPUSIMPLE_COMMIT="$(git -C "$SCRIPT_DIR/.." rev-parse HEAD)"
WORK_DIR="${WORK_DIR:-/tmp/eddy3d-gpusimple-of14}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../dist}"
: "${GPU_DLL_DIR:?Set GPU_DLL_DIR to the output folder of build-dll.ps1}"
GPU_DLL_DIR="$(cd "$GPU_DLL_DIR" && pwd)"

# FoamWin links against the win32 thread-model MinGW runtime.
x86_64-w64-mingw32-g++ --version | head -1
[[ "$(x86_64-w64-mingw32-g++ --version)" == *win32* ]] || { echo "ERROR: x86_64-w64-mingw32-g++ must use the win32 thread model" >&2; exit 1; }

rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR" "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

# 1. FoamWin's DLLs to link against, and its source tree at the same tag for the headers and wmake
curl -fsSL "https://github.com/dhanninacs/foamWin/releases/download/$FOAMWIN_TAG/OF14-win.zip" -o "$WORK_DIR/OF14-win.zip"
echo "$FOAMWIN_ZIP_SHA256  $WORK_DIR/OF14-win.zip" | sha256sum -c -
unzip -q "$WORK_DIR/OF14-win.zip" -d "$WORK_DIR/dist"
SDK="$WORK_DIR/foamwin"
git clone -q --depth 1 --filter=blob:none --sparse --branch "$FOAMWIN_TAG" https://github.com/dhanninacs/foamWin.git "$SDK"
git -C "$SDK" sparse-checkout set OpenFOAM-14/bin OpenFOAM-14/wmake OpenFOAM-14/etc OpenFOAM-14/src scripts
PLATFORMS="$(find "$WORK_DIR/dist" -maxdepth 4 -type d -name platforms | head -1)"
ln -s "$PLATFORMS" "$SDK/OpenFOAM-14/platforms"

# 2. wmake's own helpers for the build machine (wmkdep, dirToString), then the header link folders
make -C "$SDK/OpenFOAM-14/wmake/src" WM_DIR="$SDK/OpenFOAM-14/wmake" WM_ARCH=linux64 WM_COMPILER=Gcc WM_CC=gcc \
    WM_ARCH_OPTION=64 WM_LINK_LANGUAGE=c++ WMAKE_BIN="$SDK/OpenFOAM-14/wmake/platforms/linuxmingw-w64Gcc"
export FOAM_INST_DIR="$SDK"
set +u
# shellcheck disable=SC1091
source "$SDK/OpenFOAM-14/etc/pre-bashrc-mingw_w64.sh"
set -u
[ -x "$WM_DIR/platforms/$WM_ARCH$WM_COMPILER/wmkdep" ] || { echo "ERROR: no native wmkdep" >&2; exit 1; }
[ -f "$FOAM_LIBBIN/libOpenFOAM.dll" ] || { echo "ERROR: FOAM_LIBBIN ($FOAM_LIBBIN) holds no libOpenFOAM.dll" >&2; exit 1; }
find "$SDK/OpenFOAM-14/src" -type d -name Make -prune -printf '%h\n' | xargs -P "$(nproc)" -I{} wmakeLnInclude {} > /dev/null

# 3. FoamWin's own build, with its pinned commit replaced by ours
git clone -q "$SCRIPT_DIR/.." "$WORK_DIR/gpusimple"
sed -i "s/^GPUSIMPLE_COMMIT=.*/GPUSIMPLE_COMMIT=$GPUSIMPLE_COMMIT/" "$SDK/scripts/build-gpusimple.sh"
grep -qx "GPUSIMPLE_COMMIT=$GPUSIMPLE_COMMIT" "$SDK/scripts/build-gpusimple.sh"
OF14_SOURCE="$SDK/OpenFOAM-14" FOAM_BUILD_JOBS="$(nproc)" GPUSIMPLE_SOURCE="$WORK_DIR/gpusimple" \
    GPUSIMPLE_BUILD_ROOT="$WORK_DIR/build" GPUSIMPLE_WINDOWS_BUILD="$GPU_DLL_DIR" \
    AMGX_WINDOWS_BUILD="$GPU_DLL_DIR" AMGX_INCLUDE="$GPU_DLL_DIR/amgx-include" \
    bash "$SDK/scripts/build-gpusimple.sh"
# FoamWin's script does not know gpuFluidFoam. Built as it builds gpuPimpleFoam. GS_CELL_DIVDEVTAU=1: Eddy3D runs
# foamRun with its own momentum transport DLLs first on the PATH, which carry OpenFOAM 12's cell product.
GS_CELL_DIVDEVTAU=1 FOAM_USER_APPBIN="$FOAM_APPBIN/amgx" GS_LIBDIR="$WORK_DIR/build/lib" GS_RPATH="" \
    AMGX_DIR="$WORK_DIR/build/amgx-prefix" AMGX_RPATH="" EIGEN_INC=-I/usr/include/eigen3 \
    wmake -j"$(nproc)" "$WORK_DIR/build/src/gpuFluidFoam"

# 4. The overlay
STAGE="$WORK_DIR/stage"
mkdir -p "$STAGE/bin/amgx"
cp "$FOAM_APPBIN"/amgx/{gpuSimpleFoam.exe,gpuPimpleFoam.exe,gpuFluidFoam.exe,gpuSimple.dll} "$STAGE/bin/amgx/"
x86_64-w64-mingw32-strip "$STAGE"/bin/amgx/gpu*Foam.exe
cp "$WORK_DIR/gpusimple/LICENSE" "$STAGE/LICENSE-gpuSimpleFoam.txt"
# Eddy3D finds out what a build can do by the text in the executable.
knows() { [ "$(grep -c "$2" "$STAGE/bin/amgx/$1.exe")" -gt 0 ] || { echo "ERROR: $1.exe does not know $2" >&2; exit 1; }; }
knows gpuSimpleFoam linearUpwindV; knows gpuSimpleFoam totalPressure; knows gpuSimpleFoam flowRateOutletVelocity
knows gpuPimpleFoam linearUpwindV; knows gpuFluidFoam flowRateOutletVelocity
cat > "$STAGE/manifest-gpu.txt" <<MANIFEST
foamWin=$FOAMWIN_TAG
gpusimple_repo=$GPUSIMPLE_REPO
gpusimple_commit=$GPUSIMPLE_COMMIT
amgx_commit=$(pin AMGX_COMMIT)
cuda_archs=$(pin CUDA_ARCHS)
cuda_nvcc=$(pin CUDA_NVCC_ZIP)
mingw_gcc=$(x86_64-w64-mingw32-g++ --version | head -1)
MANIFEST
ZIP="$OUT_DIR/eddy3d-gpusimple-of14-win64-$FOAMWIN_TAG-${GPUSIMPLE_COMMIT:0:7}.zip"
rm -f "$ZIP"
(cd "$STAGE" && python3 -m zipfile -c "$ZIP" bin manifest-gpu.txt LICENSE-gpuSimpleFoam.txt)
unzip -l "$ZIP"
sha256sum "$ZIP"
