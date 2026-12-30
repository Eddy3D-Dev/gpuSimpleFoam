#!/bin/sh
# Build the solver and pack it for Homebrew:  openfoam14 metal/package.sh <output folder>
#
# To release version 0.14.<n>:
#   1. run this in a fresh clone
#   2. gh release create v0.14.<n> <output folder>/gpuSimpleFoam-mac.zip --repo macfoam/gpuSimpleFoam
#   3. set version and sha256 in Casks/gpusimplefoam.rb of macfoam/homebrew-openfoam
# Also after every release of openfoam@14: the solver only fits the OpenFOAM it was compiled with.
set -e
mkdir -p "${1:?output folder missing}"
zip=$(cd "$1" && pwd)/gpuSimpleFoam-mac.zip
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
FOAM_USER_APPBIN="$stage/bin" FOAM_USER_LIBBIN="$stage/lib" "$(dirname "$0")/Allwmake"
cp "$(dirname "$0")/../LICENSE" "$stage"
rm -f "$zip"
(cd "$stage" && zip -qX "$zip" LICENSE bin/gpuSimpleFoam bin/gpuFluidFoam lib/libgpuSimple.dylib)
shasum -a 256 "$zip"
