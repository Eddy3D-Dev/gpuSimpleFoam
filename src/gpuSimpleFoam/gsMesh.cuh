/*---------------------------------------------------------------------------*\
  gsMesh.cuh - part of gpuSimple.cu, included once by it (one translation unit).
  The mesh on the device: sizes, face addressing and the cell->face gather
  lists built once on the host.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#ifndef GS_GSMESH_CUH
#define GS_GSMESH_CUH

namespace
{

// ---------------------------------------------------------------- device mesh

struct DMesh
{
    int nC, nF, nB;
    int *own, *nei;
    double *w, *Sf, *magSf, *nodc, *corr, *dO, *dN, *dC, *V;
    int *bCell, *bUType, *bPType;
    //- 1 where U's GS_SYMMETRY face is a slip condition on a patch that is
    //  not a symmetry constraint (NULL: none)
    int *bUSlip = nullptr;
    double *bSf, *bMagSf, *bDelta, *bD, *bURef;
    //- 1 in a porous zone (NULL: no porosity), and D/F per cell (row-major
    //  9 per cell, F = f/2), summed over overlapping zones
    int *porCell;
    double *porD, *porF;
    //- 1 where fvConstraint limitMag applies (NULL: none)
    int *limCell;
    //- kEpsilon boundary types, values and wall data (NULL: laminar)
    int *bKType, *bEpsType, *bNutType, *wallCell;
    double *bKRef, *bEpsRef, *bY, *bZ0, *bCs;
    //- kOmegaSST: wall distance per cell and per boundary face (NULL otherwise)
    double *yCell, *yBound;
    //- cell -> faces: f for an owned face, ~f for a neighbour face
    int *cfStart, *cfFace;
    //- cell -> the cell across each of those faces
    int *cfNbr;
    //- cell -> boundary faces
    int *cbStart, *cbFace;
    double totalV;
};

} // anonymous namespace

#endif
