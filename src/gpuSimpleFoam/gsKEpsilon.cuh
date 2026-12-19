/*---------------------------------------------------------------------------*\
  gsKEpsilon.cuh - part of gpuSimple.cu, included once by it (one translation unit).
  kEpsilon and realizableKE: turbulence scalar boundaries, sources and
  wall functions.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.
\*---------------------------------------------------------------------------*/
#ifndef GS_GSKEPSILON_CUH
#define GS_GSKEPSILON_CUH

namespace
{

// ---------------------------------------------------------------- kEpsilon

//- Boundary values of a turbulence scalar, at the points where OpenFOAM
//  sets them.  which 0: correctBoundaryConditions() after the solve (fixed
//  values stay, inletOutlet takes refValue where phi < 0, everything else
//  the cell value); 1: the wall-function faces only (epsilonWallFunction's
//  updateCoeffs sets them to the new wall-cell values); 2: the assignable
//  zero-gradient/symmetry faces only (bounding assigns the bounded cell
//  value there and leaves the other conditions alone)
__global__ void kEvalS
(
    const DMesh m, const int* type, const double* ref, const double* phiB,
    const double* x, double* xb, const int which
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = type[b];
    if (t == GS_FIXED_VALUE || t == GS_KLOWRE) return;
    if (which == 1 && t != GS_WALL_FUNCTION) return;
    if (which == 2 && t != GS_ZERO_GRADIENT) return;
    const double xc = x[m.bCell[b]];
    if (t == GS_INLET_OUTLET)
    {
        const double vf = phiB[b] < 0 ? 1.0 : 0.0;
        xb[b] = vf*ref[b] + (1.0 - vf)*xc;
    }
    else
    {
        xb[b] = xc;
    }
}

//- cellLimitedGrad<scalar, minmod>::limitGradient
__global__ void kLimitGradSca
(
    const DMesh m, const double k, const double* x, const double* xb, double* g
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double xc = x[c];
    double mx = xc, mn = xc;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const double v = x[m.cfNbr[q]];
        mx = fmax(mx, v);
        mn = fmin(mn, v);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const double v = xb[m.cbFace[q]];
        mx = fmax(mx, v);
        mn = fmin(mn, v);
    }
    mx -= xc;
    mn -= xc;
    if (k < 1.0)
    {
        const double w = (1.0/k - 1.0)*(mx - mn);
        mx += w;
        mn -= w;
    }
    const double g0 = g[3*c], g1 = g[3*c+1], g2 = g[3*c+2];
    double lim = 1;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const double* d = e >= 0 ? m.dO + 3*e : m.dN + 3*(~e);
        limitFace(lim, mx, mn, d[0]*g0 + d[1]*g1 + d[2]*g2);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const double* d = m.bD + 3*m.cbFace[q];
        limitFace(lim, mx, mn, d[0]*g0 + d[1]*g1 + d[2]*g2);
    }
    g[3*c] = lim*g0;
    g[3*c+1] = lim*g1;
    g[3*c+2] = lim*g2;
}

//- G = nut (dev(twoSymm(grad U)) && grad U)
__global__ void kTurbProd(const DMesh m, const double* G, const double* nut, double* Gk)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double* g = G + 9*c;
    double s = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            s += (g[3*i+j] + g[3*j+i])*g[3*i+j];
    const double tr = g[0] + g[4] + g[8];
    Gk[c] = nut[c]*(s - (2.0/3.0)*tr*tr);
}

//- epsilonWallFunction::updateCoeffsMaster: G and epsilon of each wall cell
//  are the |Sf|-weighted averages of the face values (every wall cell is
//  wholly constrained: fraction 1)
__global__ void kWallFn
(
    const DMesh m, const gsControls ctl, const double* U, const double* Ub,
    const double* k, const double* nutb, double* Gk, double* eps
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC || !m.wallCell[c]) return;
    const double Cmu25 = pow(ctl.wfCmu, 0.25);
    const double Cmu75 = pow(ctl.wfCmu, 0.75);
    const double kc = k[c];
    const double sk = sqrt(kc);
    const double nuw = ctl.nu;
    double sA = 0, sG = 0, sE = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        if (m.bEpsType[b] != GS_WALL_FUNCTION) continue;
        const double y = m.bY[b];
        const double yPlus = Cmu25*y*sk/nuw;
        double G = 0, e;
        if (yPlus > ctl.wfYPlusLam)
        {
            double d2 = 0;
            for (int j = 0; j < 3; j++)
            {
                const double d = Ub[3*b+j] - U[3*c+j];
                d2 += d*d;
            }
            const double magGrad = m.bDelta[b]*sqrt(d2);
            G = (nutb[b] + nuw)*magGrad*Cmu25*sk/(ctl.wfKappa*y);
            e = Cmu75*kc*sk/(ctl.wfKappa*y);
        }
        else
        {
            e = 2.0*kc*nuw/(y*y);
        }
        const double A = m.bMagSf[b];
        sA += A;
        sG += A*G;
        sE += A*e;
    }
    sA = fmax(sA, 1e-300);
    Gk[c] = sG/sA;
    eps[c] = sE/sA;
}

} // anonymous namespace

#endif
