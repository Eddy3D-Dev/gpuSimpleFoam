/*---------------------------------------------------------------------------*\
  gpuPimpleFoam - transient incompressible flow on one NVIDIA GPU: Euler time
  steps with PISO, the same front end and library as gpuSimpleFoam.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/

#define GS_PIMPLE
#include "../gpuSimpleFoam/gpuSimpleFoam.C"
