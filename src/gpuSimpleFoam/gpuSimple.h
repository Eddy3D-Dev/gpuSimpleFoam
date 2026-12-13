/*---------------------------------------------------------------------------*\
  gpuSimple - a steady incompressible SIMPLE solver whose whole outer
  iteration runs on one NVIDIA GPU.

  Copyright (C) 2026 dhanninacs
  This file is part of gpuSimpleFoam and is distributed under the GNU
  General Public License version 3; see the LICENSE file at the root of this
  repository.

  Plain C interface between the OpenFOAM front end (gpuSimpleFoam.C, built by
  wmake) and the CUDA library (gpuSimple.cu, built by nvcc), so that the two
  can be compiled by different toolchains, as AmgX itself is.

  The discretisation mirrors OpenFOAM 14's
  `foamRun -solver incompressibleFluid` for a steady case term by term (see
  README.md): Gauss linear (or cellLimited) gradients with
  OpenFOAM's boundary correction, bounded Gauss upwind / linear /
  linearUpwind convection, the linear-viscous-stress correction
  Sf & interpolate(nuEff * dev2(T(grad(U)))) (OpenFOAM 12's cell-product form;
  OpenFOAM 13/14's separate face interpolations blow up realizableKE at sharp
  building-ground corners, OpenFOAM-13#2), Gauss linear
  corrected (or uncorrected) Laplacians, fvMatrix::relax, H/A, Rhie-Chow by
  flux(HbyA), the pressure equation with OpenFOAM's reference cell, the
  explicit pressure relaxation, fixedValue / noSlip / zeroGradient / slip /
  inletOutlet / symmetry conditions, one or more DarcyForchheimer
  porosityForce models, a limitMag fvConstraint on U, and RAS kEpsilon or
  realizableKE with bounded Gauss limitedLinear or upwind transport, the
  standard wall functions (kqR, epsilon, nutk), nutUSpaldingWallFunction,
  the atmospheric-boundary-layer nut wall function, and OpenFOAM's bounding.
  Corrected, uncorrected and limited Laplacians are supported.
\*---------------------------------------------------------------------------*/

#ifndef gpuSimple_H
#define gpuSimple_H

/* Windows: the CUDA library is an MSVC/nvcc DLL (gpuSimple.dll) that the
   MinGW-built front end links through its import library */
#if defined(_WIN32) && defined(GS_BUILD_DLL)
#define GS_API __declspec(dllexport)
#else
#define GS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Boundary condition codes, per boundary face */
enum gsBc
{
    GS_FIXED_VALUE = 0,     /* value given (fixedValue, noSlip) */
    GS_ZERO_GRADIENT = 1,   /* value = cell value */
    GS_INLET_OUTLET = 2,    /* refValue where phi < 0, else zero gradient */
    GS_SYMMETRY = 3,        /* vectors: tangential part of the cell value;
                               scalars: zero gradient */
    GS_WALL_FUNCTION = 4,   /* k: kqRWallFunction, epsilon:
                               epsilonWallFunction, nut: nutkWallFunction */
    GS_ABL_WALL_FUNCTION = 5, /* nut: nutAtmosphericBoundaryLayerWallFunction
                                (rough wall, z0 per face) */
    GS_SPALDING_WALL_FUNCTION = 6, /* nut: nutUSpaldingWallFunction (Spalding's
                                      law of the wall, all y+) */
    GS_ROUGH_WALL_FUNCTION = 7, /* nut: nutkRoughWallFunction (sand-grain
                                  roughness Ks and constant Cs per face) */
    GS_FIXED_FLUX = 8,      /* p_rgh (buoyant): fixedFluxPressure, the
                               gradient that makes the face flux rho (Sf & U) */
    GS_SLIP = 9             /* vectors: slip on a patch that is not a symmetry
                               patch. As GS_SYMMETRY, except that grad(U)'s
                               face value is the cell's, not its reflection
                               average (only a symmetry PATCH gives the
                               gradient field that condition) */
};

/* Convection scheme of div(phi,U) */
enum gsConvection
{
    GS_UPWIND = 0,
    GS_LINEAR = 1,
    GS_LINEAR_UPWIND = 2
};

/* Mesh, as OpenFOAM sees it.  Vectors are interleaved xyz (3 per item). */
typedef struct
{
    int nCells;
    int nInternalFaces;
    int nBoundaryFaces;

    const int* owner;             /* nInternalFaces */
    const int* neighbour;         /* nInternalFaces */
    const double* weights;        /* linear interpolation weight (owner) */
    const double* Sf;             /* 3*nInternalFaces */
    const double* magSf;
    const double* nonOrthDeltaCoeffs;
    const double* nonOrthCorrectionVectors;  /* 3*nInternalFaces */
    const double* dOwner;         /* Cf - C[owner], 3*nInternalFaces */
    const double* dNeighbour;     /* Cf - C[neighbour], 3*nInternalFaces */
    const double* V;              /* nCells */

    const int* bCell;             /* nBoundaryFaces: the face's cell */
    const double* bSf;            /* 3*nBoundaryFaces */
    const double* bMagSf;
    const double* bDeltaCoeffs;   /* fvPatch::deltaCoeffs() */
    const int* bUType;            /* gsBc */
    const int* bPType;            /* gsBc */
    const double* bD;             /* Cf - C[bCell], 3*nBoundaryFaces */
    const double* bURef;          /* U fixed/inlet value, 3*nBoundaryFaces */

    const int* porCell;           /* nCells: 1 in a porous zone; NULL: none */
    const double* porD;           /* 9*nCells: D per cell, row-major; NULL: none */
    const double* porF;           /* 9*nCells: F = f/2 per cell */

    const int* limCell;           /* nCells: 1 where fvConstraint limitMag
                                     applies; NULL: none */

    /* kEpsilon (gsControls.turbulence), else NULL */
    const int* bKType;            /* gsBc per boundary face, for k */
    const int* bEpsType;          /* for epsilon */
    const int* bNutType;          /* GS_FIXED_VALUE: calculated (Cmu k^2/eps),
                                     GS_ZERO_GRADIENT: the cell value,
                                     GS_WALL_FUNCTION: nutkWallFunction,
                                     GS_ABL_WALL_FUNCTION:
                                     nutAtmosphericBoundaryLayerWallFunction,
                                     GS_SPALDING_WALL_FUNCTION:
                                     nutUSpaldingWallFunction,
                                     GS_ROUGH_WALL_FUNCTION:
                                     nutkRoughWallFunction */
    const double* bKRef;          /* k fixed/inlet value per boundary face */
    const double* bEpsRef;        /* epsilon fixed/inlet value */
    const double* bY;             /* near-wall distance (wall-function faces) */
    const double* bZ0;            /* surface roughness per face: z0 on ABL
                                     wall-function faces, the sand-grain
                                     height Ks on nutkRoughWallFunction
                                     faces */
    const double* bCs;            /* roughness constant Cs
                                     (nutkRoughWallFunction faces) */
    const int* wallCell;          /* nCells: 1 where epsilon is set by the
                                     wall function */
    /* buoyant (gsControls.buoyant), else NULL */
    const int* bEType;            /* gsBc per boundary face, for the energy e */
    const int* bWType;            /* for the humidity w */
    const double* bPrt;           /* turbulent Prandtl number of the heat flux per boundary face
                                     (alphatWallFunction walls carry their own); NULL = Prt */
    const double* gh;             /* nCells: (g & C) - ghRef */
    const double* ghf;            /* nInternalFaces + nBoundaryFaces:
                                     (g & Cf) - ghRef */
} gsMesh;

typedef struct
{
    double nu;
    double gradULimit;            /* cellLimited coefficient of grad(U); 0: none */
    int porosity;                 /* DarcyForchheimer on porCell */
    int limitMag;                 /* fvConstraint limitMag on U */
    int limitMagAll;              /* the constraint covers every cell */
    double limitMagMax;           /* limitMag maximum |U| */
    int convection;               /* gsConvection */
    int bounded;                  /* bounded Gauss ... */
    int laplacianCorrected;       /* 0 uncorrected, 1 corrected, 2 limited */
    double laplacianLimit;        /* limited coefficient (0..1) */
    int nNonOrthCorr;

    double alphaU;                /* equation relaxation of U (<= 0: none) */
    double alphaP;                /* field relaxation of p (<= 0: none) */

    int pRefCell;                 /* -1: p has a fixed-value patch */
    double pRefValue;

    /* U: smooth (Jacobi) sweeps to OpenFOAM's normalised criterion */
    double UTolerance, URelTol;
    int UMaxIter;

    /* p: AmgX, then OpenFOAM's normalised criterion re-checked */
    double pTolerance, pRelTol;
    int pMaxIter;
    int pSetupInterval;           /* full AMG setup every n solves */
    int pResetup;                 /* between full setups: resetup (1) or keep the lagged hierarchy (0) */
    int pAdaptive;                /* rebuild early when a pass needs many more iterations */
    double pAdaptFactor;          /* adaptive trigger: last iterations > factor * post-setup */
    const char* pAmgxConfig;      /* NULL: the built-in configuration */
    int verbose;

    /* kEpsilon / realizableKE */
    int turbulence;               /* 0 laminar, 1 turbulent */
    int realizable;               /* 0: kEpsilon, 1: realizableKE */
    double Cmu, C1, C2, C3, sigmak, sigmaEps;
    double A0;                    /* realizableKE */
    double boundCmu;              /* boundEpsilon's Cmu (0.09 for realizableKE) */
    double kMin, nutMaxCoeff;
    double wfCmu, wfKappa, wfE, wfYPlusLam;   /* nutkWallFunction */
    double ablCmu, ablKappa;                  /* ABL wall function (from
                                                 atmosphericBoundaryLayer) */
    double gradKLimit, gradEpsLimit;          /* cellLimited k; 0: none */
    double limitedLinearK;                    /* div(phi,k|epsilon) coefficient */
    int turbConvection;                       /* 0: bounded limitedLinear,
                                                 1: bounded upwind */
    double alphaK, alphaEps;
    double kTolerance, kRelTol, epsTolerance, epsRelTol;
    int kMaxIter, epsMaxIter;
    /* buoyant: the air loop of urbanMicroclimateFoam (density-weighted steady
       SIMPLE on p_rgh with a Boussinesq equation of state, sensible internal
       energy e and humidity w; the p of every call is then p_rgh and phi the
       mass flux).  Needs turbulence = 1. */
    int buoyant;
    double mu;                    /* dynamic viscosity; nu = mu/rho */
    double rho0, beta, T0;        /* rho = rho0 (1 - beta (T - T0)) */
    double Cv, eT0;               /* T = eT0 + e/Cv */
    double alphaLam;              /* kappa/Cv, laminar energy diffusivity */
    double Prt, Sct, Dm;          /* alphat = rho nut/Prt; w: rho (Dm + nut/Sct) */
    double g[3];
    double TMin, TMax;            /* fvConstraint limitTemperature; both 0: none */
    double alphaE, alphaW;        /* equation relaxation of e and w */
    double eTolerance, eRelTol, wTolerance, wRelTol;
    int eMaxIter, wMaxIter;
} gsControls;

typedef struct
{
    double UInitial[3], UFinal[3];
    int UIters[3];
    double pInitial, pFinal;
    int pIters;
    int pSetups;                  /* full AMG setups this iteration */
    double contLocal, contGlobal; /* continuity errors (OpenFOAM's) */
    /* wall times of this iteration's parts, seconds */
    double tMomentum, tPressure, tPSolve, tCorrect;
    double tPSetup;               /* AMG setup/resetup, part of tPSolve */
    double kInitial, kFinal, epsInitial, epsFinal;
    int kIters, epsIters;
    double tTurbulence;
    /* buoyant */
    double eInitial, eFinal, wInitial, wFinal;
    int eIters, wIters;
} gsReport;

typedef struct gsSolverImpl* gsSolver;

/* Upload the mesh and the boundary values; returns NULL on failure (the
   reason is in gsLastError()). */
GS_API gsSolver gsCreate(const gsMesh* mesh, const gsControls* ctrl);

/* Fields: U 3*nCells, p nCells, phi nInternalFaces + nBoundaryFaces,
   UBoundary 3*nBoundaryFaces, pBoundary nBoundaryFaces (fixed values; the
   zero-gradient entries are recomputed). */
GS_API int gsSetFields
(
    gsSolver s,
    const double* U, const double* p, const double* phi,
    const double* UBoundary, const double* pBoundary
);

/* One SIMPLE iteration */
GS_API int gsIterate(gsSolver s, gsReport* report);

GS_API int gsGetFields(gsSolver s, double* U, double* p, double* phi);

/* kEpsilon fields: cells (nCells) and boundary faces (nBoundaryFaces) of
   k, epsilon and nut, as validate() leaves them */
GS_API int gsSetTurbulence
(
    gsSolver s,
    const double* k, const double* eps, const double* nut,
    const double* kB, const double* epsB, const double* nutB
);

GS_API int gsGetTurbulence(gsSolver s, double* k, double* eps, double* nut);

/* nut on the boundary faces (nBoundaryFaces), as the solver computed it */
GS_API int gsGetNutBoundary(gsSolver s, double* nutB);


/* Buoyant fields.  e, w, rho: cells; the B arrays: boundary faces (fixed
   values are kept, the rest recomputed); eRef, wRef: the inlet value of
   inletOutlet faces; netForce 3*nCells, the relaxed
   reconstruct(ghGradRhof - snGrad(p_rgh) |Sf|) of the last iteration.
   Optional (NULL: none), all per cell and constant until the next call:
   drag, the coefficient Cf of -SuSp(Cf rho |U|, U); eSu/eSp and wSu/wSp,
   volume-integrated explicit and implicit sources of the e and w equations
   in fvMatrix convention (the equation gains eSp on its diagonal and eSu on
   its right-hand side). */
GS_API int gsSetBuoyant
(
    gsSolver s,
    const double* e, const double* eB, const double* eRef,
    const double* w, const double* wB, const double* wRef,
    const double* rho, const double* rhoB,
    const double* netForce, const double* drag,
    const double* eSu, const double* eSp,
    const double* wSu, const double* wSp
);
/* e, w, rho: nCells; netForce 3*nCells; pB, eB, wB, rhoB: nBoundaryFaces */
GS_API int gsGetBuoyant
(
    gsSolver s, double* e, double* w, double* rho, double* netForce,
    double* pB, double* eB, double* wB, double* rhoB
);
/* sizeof(gsMesh), sizeof(gsControls), sizeof(gsReport) of this library, for a
   front end that loads it at run time and carries its own copy of this header */
GS_API void gsSizes(int* mesh, int* controls, int* report);
GS_API void gsDestroy(gsSolver s);

GS_API const char* gsLastError(void);

#ifdef __cplusplus
}
#endif

#endif
