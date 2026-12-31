// gpuSimpleFoam: an ideal-gas mixture without buoyancy (OpenFOAM 14's
// `multicomponentFluid` module with hePsiThermo)
//
// The kernels gpuSpeciesFoam adds for
//   hePsiThermo, multicomponentMixture (the mixture by coefficients) or
//   coefficientWilkeMulticomponentMixture (Wilke's rule for mu and kappa),
//   sutherland transport, janaf thermodynamics, perfectGas, sensibleEnthalpy
// in a case without p_rgh: the mixture and the thermo update of
// PsiThermo::calculate, the limited convection schemes (limitedLinear,
// limitedLinearV, vanLeer; one limiter for all the species and the energy, as
// multivariateScheme takes it), mass fractions and energy with fixed-value,
// zero-gradient and inletOutlet conditions, the enthalpy equation's kinetic
// energy and dpdt terms, and isothermalFluid::correctPressure in its
// compressible form (psi*correction(fvm::ddt(p)), totalPressure,
// pressureInletOutletVelocity).  Each follows the OpenFOAM expression named
// beside it, in the same order of operations.

#pragma once

#include "gsSpecies.cuh"

//- The species' coefficients on the device (nSpecies each; hi and lo 7 per
//  specie, already on a mass basis: the file's values times RR/molWeight, as
//  janafThermo's constructor converts them). With wilke set, the transport
//  is coefficientWilkeMulticomponentMixture's: A and B its N x N matrices
//  (row i, column j), (4/sqrt(2.0))*sqrt(1 + M_i/M_j) and sqrt(M_j/M_i)
struct GasMix
{
    int N;
    const double *W, *Tlow, *Thigh, *Tcommon, *hi, *lo, *As, *Ts;
    double RR, Tstd, tol;
    int maxIter;
    int wilke;
    const double *A, *B;
};

//- The mixture of one cell or boundary face
struct GasThermo
{
    double R;                     // RR/molWeight
    double Tlow, Thigh, Tcommon;
    double hi[7], lo[7];
    double As, Ts;
    double Tstd, tol;
    int maxIter;
};

//- coefficientMulticomponentMixture::thermoMixture(Y) for
//  sutherlandTransport<janafThermo<perfectGas<specie>>>:
//      mixture_ = Y[0]*specieThermos[0];  mixture_ += Y[i]*specieThermos[i];
//  specie::operator+= (molWeight = Y/(Y1/W1 + Y2/W2)), janafThermo's (Tlow
//  the larger, Thigh the smaller, Tcommon the first specie's, the coefficients
//  by mass fraction) and sutherlandTransport's (As, Ts by mass fraction)
__device__ inline GasThermo fGasMix
(
    const GasMix& s, const double* Y, const size_t stride, const size_t c
)
{
    GasThermo t;
    double Ys = Y[c];
    double W = s.W[0];
    t.Tlow = s.Tlow[0]; t.Thigh = s.Thigh[0]; t.Tcommon = s.Tcommon[0];
    for (int k = 0; k < 7; k++)
    {
        t.hi[k] = s.hi[k];
        t.lo[k] = s.lo[k];
    }
    t.As = s.As[0]; t.Ts = s.Ts[0];
    for (int i = 1; i < s.N; i++)
    {
        const double Yi = Y[i*stride + c];
        const double sumY = Ys + Yi;
        if (fabs(sumY) > 2.220446049250313e-16)   // small
        {
            W = sumY/(Ys/W + Yi/s.W[i]);
            const double Y1 = Ys/sumY;
            const double Y2 = Yi/sumY;
            t.Tlow = t.Tlow > s.Tlow[i] ? t.Tlow : s.Tlow[i];
            t.Thigh = t.Thigh < s.Thigh[i] ? t.Thigh : s.Thigh[i];
            for (int k = 0; k < 7; k++)
            {
                t.hi[k] = Y1*t.hi[k] + Y2*s.hi[7*i + k];
                t.lo[k] = Y1*t.lo[k] + Y2*s.lo[7*i + k];
            }
            t.As = Y1*t.As + Y2*s.As[i];
            t.Ts = Y1*t.Ts + Y2*s.Ts[i];
        }
        Ys = sumY;
    }
    t.R = s.RR/W;
    t.Tstd = s.Tstd; t.tol = s.tol; t.maxIter = s.maxIter;
    return t;
}

//- janafThermo::Cp (perfectGas adds 0)
__device__ inline double gCp(const GasThermo& t, const double T)
{
    const double* a = T < t.Tcommon ? t.lo : t.hi;
    return ((((a[4]*T + a[3])*T + a[2])*T + a[1])*T + a[0]) + 0.0;
}

//- janafThermo::hs = ha - hf, hf from the low coefficients at Tstd
__device__ inline double gHs(const GasThermo& t, const double T)
{
    const double* a = T < t.Tcommon ? t.lo : t.hi;
    const double ha =
        (
            ((((a[4]/5.0*T + a[3]/4.0)*T + a[2]/3.0)*T + a[1]/2.0)*T + a[0])*T
          + a[5]
        ) + 0.0;
    const double* b = t.lo;
    const double Ts = t.Tstd;
    const double hf =
        (
            (
                (((b[4]/5.0*Ts + b[3]/4.0)*Ts + b[2]/3.0)*Ts + b[1]/2.0)*Ts
              + b[0]
            )*Ts + b[5]
        );
    return ha - hf;
}

//- janafThermo::limit: the temperature clipped to the mixture's range
//  (OpenFOAM also warns)
__device__ inline double gLimit(const GasThermo& t, const double T)
{
    if (T < t.Tlow || T > t.Thigh)
    {
        const double a = T > t.Tlow ? T : t.Tlow;
        return a < t.Thigh ? a : t.Thigh;
    }
    return T;
}

//- species::thermo::T with F = hs, dFdT = Cp and janafThermo::limit; NaN
//  when it does not converge in maxIter (OpenFOAM aborts)
__device__ inline double gT(const GasThermo& t, const double h, const double T0)
{
    double Test = T0;
    double Tnew = T0;
    const double Ttol = T0*t.tol;
    int iter = 0;
    do
    {
        Test = Tnew;
        Tnew = gLimit(t, Test - (gHs(t, Test) - h)/gCp(t, Test));
        if (iter++ > t.maxIter)
        {
            return nan("");
        }
    } while (fabs(Tnew - Test) > Ttol);
    return Tnew;
}

//- sutherlandTransport::mu of specie i
__device__ inline double gMuI(const GasMix& s, const int i, const double T)
{
    return s.As[i]*sqrt(T)/(1.0 + s.Ts[i]/T);
}

//- janafThermo::Cp of specie i (its own Tcommon and coefficients)
__device__ inline double gCpI(const GasMix& s, const int i, const double T)
{
    const double* a = T < s.Tcommon[i] ? s.lo + 7*i : s.hi + 7*i;
    return ((((a[4]*T + a[3])*T + a[2])*T + a[1])*T + a[0]) + 0.0;
}

//- coefficientWilkeMulticomponentMixture's transportMixture(Y, thermo) then
//  mu(p, T) and kappa(p, T), which take the same Wilke weights (muCached_):
//      X_i = (Y_i/W_i)/sum_k(Y_k/W_k)
//      phi_ij = sqr(1 + sqrt((mu_i/mu_j)*B_ij))/A_ij (i != j), phi_ii = 1
//      w_i = X_i/sum_j(X_j phi_ij)
//      mu = sum_i w_i mu_i,  kappa = sum_i w_i kappa_i
//  with each specie's sutherland mu_i and kappa_i = mu_i Cv_i (1.32 + 1.77
//  R_i/Cv_i), Cv_i = Cp_i - R_i. X_j and mu_j are recomputed where needed
//  (the same operations give the same bits) rather than stored per thread.
__device__ inline void gWilke
(
    const GasMix& s, const double* Y, const size_t stride, const size_t c,
    const double T, double& mu, double& kappa
)
{
    const int N = s.N;
    double sumX = 0;
    for (int i = 0; i < N; i++)
    {
        sumX += Y[i*stride + c]/s.W[i];
    }
    mu = 0;
    kappa = 0;
    for (int i = 0; i < N; i++)
    {
        const double mui = gMuI(s, i, T);
        double sumXphi = 0;
        for (int j = 0; j < N; j++)
        {
            const double Xj = (Y[j*stride + c]/s.W[j])/sumX;
            if (i != j)
            {
                const double r = sqrt((mui/gMuI(s, j, T))*s.B[i*N + j]);
                const double phiij = ((1 + r)*(1 + r))/s.A[i*N + j];
                sumXphi += Xj*phiij;
            }
            else
            {
                sumXphi += Xj;
            }
        }
        const double Xi = (Y[i*stride + c]/s.W[i])/sumX;
        const double wi = Xi/sumXphi;
        mu += wi*mui;
        const double Ri = s.RR/s.W[i];
        const double Cvi = gCpI(s, i, T) - Ri;
        const double kappai = mui*Cvi*(1.32 + 1.77*Ri/Cvi);
        kappa += wi*kappai;
    }
}

//- psi, mu and kappa/Cp at T: perfectGas::psi = 1/(R T); mu and kappa
//  either the mixture's own sutherland (multicomponentMixture: mu = As
//  sqrt(T)/(1 + Ts/T), kappa = mu Cv (1.32 + 1.77 R/Cv), Cv = Cp - R) or
//  Wilke's (gWilke); unityLewisFourier's kappa/Cp, Cp the mixture's, serves
//  the energy (Cpv = Cp) and the species (DEff)
__device__ inline void gProps
(
    const GasMix& s, const GasThermo& t, const double* Y, const size_t stride,
    const size_t c, const double T, double& psi, double& mu, double& alphahe
)
{
    psi = 1.0/(t.R*T);
    const double Cp = gCp(t, T);
    double kappa;
    if (s.wilke)
    {
        gWilke(s, Y, stride, c, T, mu, kappa);
    }
    else
    {
        mu = t.As*sqrt(T)/(1.0 + t.Ts/T);
        const double Cv = Cp - t.R;
        kappa = mu*Cv*(1.32 + 1.77*t.R/Cv);
    }
    alphahe = kappa/Cp;
}

//- The thermo's fields from T and the composition (the start of a run)
__global__ void kGasProps
(
    const int n, const GasMix mix, const double* Y, const double* T,
    double* psi, double* mu, double* alphahe
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const GasThermo th = fGasMix(mix, Y, n, i);
    double psiv, muv, alphav;   // Metal: no reference to device memory
    gProps(mix, th, Y, n, i, T[i], psiv, muv, alphav);
    psi[i] = psiv;
    mu[i] = muv;
    alphahe[i] = alphav;
}

//- PsiThermo::calculate(), cells
__global__ void kGasThermoCells
(
    const int n, const GasMix mix, const double* Y, const double* h,
    double* T, double* psi, double* mu, double* alphahe
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    const GasThermo th = fGasMix(mix, Y, n, c);
    const double Tc = gT(th, h[c], T[c]);
    T[c] = Tc;
    double psiv, muv, alphav;   // Metal: no reference to device memory
    gProps(mix, th, Y, n, c, Tc, psiv, muv, alphav);
    psi[c] = psiv;
    mu[c] = muv;
    alphahe[c] = alphav;
}

//- PsiThermo::calculate(), boundary faces: where T fixes its value, h from
//  T; elsewhere T from h. A mixed condition "fixes its value"
//  (mixedFvPatchField::fixesValue), so an inletOutlet face keeps the T its
//  last evaluation gave it (the cell's T before the energy solve where the
//  flow leaves) and h, psi, mu and kappa follow that T; only zeroGradient
//  faces take T from h.
__global__ void kGasThermoB
(
    const int nB, const GasMix mix, const int* bTType, const double* Yb,
    double* Tb, double* hb, double* psib, double* mub, double* alphaheb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nB) return;
    const GasThermo th = fGasMix(mix, Yb, nB, b);
    if (bTType[b] != GS_GAS_T_ZERO_GRADIENT)
    {
        hb[b] = gHs(th, Tb[b]);
    }
    else
    {
        Tb[b] = gT(th, hb[b], Tb[b]);
    }
    double psiv, muv, alphav;   // Metal: no reference to device memory
    gProps(mix, th, Yb, nB, b, Tb[b], psiv, muv, alphav);
    psib[b] = psiv;
    mub[b] = muv;
    alphaheb[b] = alphav;
}

//- The energy boundary conditions' updateCoeffs, as a mixed condition
//  (valueFraction, refValue, refGrad) per face:
//  fixedEnergy: h = hs(T_b);
//  gradientEnergy (T zeroGradient): T_b = T_c, the gradient
//    Cp*snGrad(T) (0) + deltaCoeffs*(he(T_b, patch) - he(T_b, faceCells)),
//    the second with the cell's composition;
//  mixedEnergy (T inletOutlet): valueFraction neg(phi), T_b evaluated,
//    refValue he(inletValue, patch), refGrad as the gradient above.
__global__ void kGasHBoundary
(
    const DMesh m, const GasMix mix, const int* bTType, const double* bTRef,
    const double* phiB, const double* Y, const double* Yb, const double* T,
    double* Tb, double* hb, double* hVf, double* hRef, double* hGrad
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const GasThermo thB = fGasMix(mix, Yb, m.nB, b);
    const int t = bTType[b];
    if (t == GS_GAS_T_FIXED)
    {
        hb[b] = gHs(thB, Tb[b]);
        hVf[b] = 1; hRef[b] = hb[b]; hGrad[b] = 0;
        return;
    }
    const int c = m.bCell[b];
    const GasThermo thC = fGasMix(mix, Y, m.nC, c);
    double vf = 0;
    if (t == GS_GAS_T_INLET_OUTLET)
    {
        vf = phiB[b] < 0 ? 1.0 : 0.0;
        Tb[b] = vf*bTRef[b] + (1.0 - vf)*(T[c] + 0.0/m.bDelta[b]);
        hRef[b] = gHs(thB, bTRef[b]);
    }
    else
    {
        Tb[b] = T[c];
        hRef[b] = 0;
    }
    hVf[b] = vf;
    hGrad[b] =
        gCp(thB, Tb[b])*0.0
      + m.bDelta[b]*(gHs(thB, Tb[b]) - gHs(thC, Tb[b]));
}

//- fvc::grad of a scalar, Gauss linear, added up as gaussGrad does and
//  without fused multiply-adds (OpenFOAM's build has none), so that a
//  uniform field gives OpenFOAM's bits: the limiters' sign tests see them
__global__ void kGasGrad(const DMesh m, const double* y, const double* yb, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double s0 = 0, s1 = 0, s2 = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double yn = y[m.nei[f]];
        const double yf = __dadd_rn(__dmul_rn(m.w[f], y[m.own[f]] - yn), yn);
        const double t0 = __dmul_rn(m.Sf[3*f], yf);
        const double t1 = __dmul_rn(m.Sf[3*f+1], yf);
        const double t2 = __dmul_rn(m.Sf[3*f+2], yf);
        if (e >= 0)
        {
            s0 = __dadd_rn(s0, t0); s1 = __dadd_rn(s1, t1); s2 = __dadd_rn(s2, t2);
        }
        else
        {
            s0 = __dadd_rn(s0, -t0); s1 = __dadd_rn(s1, -t1); s2 = __dadd_rn(s2, -t2);
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        s0 = __dadd_rn(s0, __dmul_rn(m.bSf[3*b], yb[b]));
        s1 = __dadd_rn(s1, __dmul_rn(m.bSf[3*b+1], yb[b]));
        s2 = __dadd_rn(s2, __dmul_rn(m.bSf[3*b+2], yb[b]));
    }
    const double V = m.V[c];
    g[3*c] = s0/V; g[3*c+1] = s1/V; g[3*c+2] = s2/V;
}

//- NVDTVD::r
__device__ inline double gasR
(
    const double ph, const double gradf, const double gradcf
)
{
    if (fabs(gradcf) >= 1000*fabs(gradf))
    {
        return 2*1000*spSign(gradcf)*spSign(gradf) - 1;
    }
    return 2*(gradcf/gradf) - 1;
}

//- limitedLinearLimiter (twoByk = 2/max(k, small)) or vanLeerLimiter
__device__ inline double gasLimiter(const int kind, const double twoByk, const double r)
{
    if (kind == GS_GAS_VANLEER)
    {
        return (r + fabs(r))/(1 + fabs(r));
    }
    const double a = twoByk*r;
    const double b = a < 1 ? a : 1.0;
    return b > 0 ? b : 0.0;
}

__global__ void kGasFill(const int n, const double v, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

//- lim = min(lim, limiter of this field): LimitedScheme::calcLimiter on the
//  internal faces, and multivariateScheme's minimum over its fields
__global__ void kGasLimMin
(
    const DMesh m, const int kind, const double twoByk, const double* dC,
    const double* phi, const double* y, const double* gY, double* lim
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double gradf = y[n] - y[o];
    const double* gc = ph > 0 ? gY + 3*o : gY + 3*n;
    const double* d = dC + 3*f;
    const double gradcf =
        __dadd_rn
        (
            __dadd_rn(__dmul_rn(d[0], gc[0]), __dmul_rn(d[1], gc[1])),
            __dmul_rn(d[2], gc[2])
        );
    const double l = gasLimiter(kind, twoByk, gasR(ph, gradf, gradcf));
    lim[f] = lim[f] < l ? lim[f] : l;
}

//- The V schemes' limiter for U (NVDVTVDV::r): gradf = dU & dU,
//  gradcf = dU & (d & grad(U)) of the upwind cell
__global__ void kGasLimV
(
    const DMesh m, const int kind, const double twoByk, const double* dC,
    const double* phi, const double* U, const double* G, double* lim
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double dU[3] = {U[3*n] - U[3*o], U[3*n+1] - U[3*o+1], U[3*n+2] - U[3*o+2]};
    const double gradf = dU[0]*dU[0] + dU[1]*dU[1] + dU[2]*dU[2];
    const double* gc = ph > 0 ? G + 9*o : G + 9*n;
    const double* d = dC + 3*f;
    double gradcf = 0;
    for (int j = 0; j < 3; j++)
    {
        const double dg = d[0]*gc[j] + d[1]*gc[3+j] + d[2]*gc[6+j];
        gradcf += dU[j]*dg;
    }
    lim[f] = gasLimiter(kind, twoByk, gasR(ph, gradf, gradcf));
}

//- The scheme's weights: limiter*lambda + (1 - limiter)*pos0(phi); upwind
//  pos0(phi); linear lambda
__global__ void kGasWeights
(
    const DMesh m, const int kind, const double* phi, const double* lim, double* w
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const double up = phi[f] >= 0 ? 1.0 : 0.0;
    if (kind == GS_GAS_UPWIND || kind == GS_GAS_LINEAR_UPWIND) w[f] = up;
    else if (kind == GS_GAS_LINEAR) w[f] = m.w[f];
    else w[f] = lim[f]*m.w[f] + (1.0 - lim[f])*up;
}

//- A scalar transport matrix, internal faces: fvmDiv with the weights
//  (lower = -w*phi, upper = lower + phi) minus the Laplacian's
//  deltaCoeffs*(interpolate(D)*|Sf|), and (corrected) the explicit e from
//  this field's gradient
__global__ void kGasSFaces
(
    const DMesh m, const int corrected, const double* phi, const double* w,
    const double* D, const double* gY, double* lower, double* upper, double* e
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    const double gf = wf*(D[o] - D[n]) + D[n];
    const double gMagSf = gf*m.magSf[f];
    const double g = m.nodc[f]*gMagSf;
    const double lo = -w[f]*ph;
    lower[f] = lo - g;
    upper[f] = (lo + ph) - g;
    double ef = 0;
    if (corrected)
    {
        double s = 0;
        for (int j = 0; j < 3; j++)
        {
            s += m.corr[3*f+j]*(wf*(gY[3*o+j] - gY[3*n+j]) + gY[3*n+j]);
        }
        ef = gMagSf*s;
    }
    e[f] = ef;
}

__device__ inline double gasYVf(const int type, const double ph)
{
    return type == GS_GAS_Y_FIXED ? 1.0 : type == GS_GAS_Y_INLET_OUTLET ? (ph < 0 ? 1.0 : 0.0) : 0.0;
}

//- A scalar transport matrix, cells, for a field with mixed boundary
//  conditions given per face as (valueFraction, refValue, refGrad):
//  internalCoeffs phi*(1 - vf) + D_b|Sf|*vf*deltaCoeffs, boundaryCoeffs
//  -phi*(vf*ref + (1 - vf)*refGrad/deltaCoeffs) + D_b|Sf|*(vf*deltaCoeffs*ref
//  + (1 - vf)*refGrad); negSumDiag; Euler's fvm::ddt(rho, x). vfB NULL: a
//  specie, the fraction from its type and the flux, refGrad 0. Writes the
//  cell-ordered off-diagonals too (the same for every field of the scheme).
__global__ void kGasSCells
(
    const DMesh m, const double rDeltaT, const double* phiB, const double* Db,
    const double* lower, const double* upper, const double* e,
    const int* yType, const double* yRef,
    const double* vfB, const double* refB, const double* gradB,
    const double* rho, const double* rho0, const double* x0,
    double* offC, double* diag, double* rowSum, double* B
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double D0 = 0, S = 0, offSum = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int ee = m.cfFace[q];
        const int f = ee >= 0 ? ee : ~ee;
        if (ee >= 0)
        {
            D0 -= lower[f];
            S += e[f];
            offC[q] = upper[f];
            offSum += upper[f];
        }
        else
        {
            D0 -= upper[f];
            S -= e[f];
            offC[q] = lower[f];
            offSum += lower[f];
        }
    }
    double icSum = 0, bcSum = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        const double ph = phiB[b];
        const double dc = m.bDelta[b];
        const double gam = Db[b]*m.bMagSf[b];
        double vf, ref, grad;
        if (vfB)
        {
            vf = vfB[b]; ref = refB[b]; grad = gradB[b];
        }
        else
        {
            vf = gasYVf(yType[b], ph); ref = yRef[b]; grad = 0;
        }
        const double vic = 1.0 - vf;
        const double vbc = vf*ref + (1.0 - vf)*grad/dc;
        const double gic = -vf*dc;
        const double gbc = vf*dc*ref + (1.0 - vf)*grad;
        icSum += ph*vic - gam*gic;
        bcSum += -ph*vbc + gam*gbc;
    }
    const double V = m.V[c];
    D0 += rDeltaT*rho[c]*V;
    S += rDeltaT*rho0[c]*x0[c]*V;
    diag[c] = D0 + icSum;
    rowSum[c] = D0 + icSum + offSum;
    B[c] = S + bcSum;
}

//- A specie on the boundary after its solve (evaluate): fixedValue keeps its
//  value, inletOutlet neg(phi)*inletValue + pos0(phi)*Y_c, zeroGradient Y_c
__global__ void kGasYEval
(
    const DMesh m, const int* yType, const double* yRef, const double* phiB,
    const double* y, double* yb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int t = yType[b];
    if (t == GS_GAS_Y_FIXED) return;
    const double vf = gasYVf(t, phiB[b]);
    yb[b] = vf*yRef[b] + (1.0 - vf)*(y[m.bCell[b]] + 0.0/m.bDelta[b]);
}

//- multicomponentThermo::normaliseY on the boundary faces: the solved
//  species max(Y, 0); the default specie's patch field is assigned
//  1 - Yt, which a fixedValue field ignores, an inletOutlet field takes as
//  neg(phi)*inletValue + pos0(phi)*(1 - Yt), and a zeroGradient field as it
//  is; then max(., 0)
__global__ void kGasNormaliseB
(
    const DMesh m, const int N, const int def, const int* yType,
    const double* yRef, const double* phiB, double* Yb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const size_t st = m.nB;
    double Yt = 0;
    for (int i = 0; i < N; i++)
    {
        if (i == def) continue;
        const double y = Yb[i*st + b];
        const double yc = y > 0 ? y : 0.0;
        Yb[i*st + b] = yc;
        Yt += yc;
    }
    const int t = yType[def*st + b];
    double yd = Yb[def*st + b];
    if (t != GS_GAS_Y_FIXED)
    {
        const double vf = gasYVf(t, phiB[b]);
        yd = vf*yRef[def*st + b] + (1.0 - vf)*(1.0 - Yt);
    }
    Yb[def*st + b] = yd > 0 ? yd : 0.0;
}

//- h on the boundary after its solve: the mixed condition's evaluate
__global__ void kGasHEval
(
    const DMesh m, const double* hVf, const double* hRef, const double* hGrad,
    const double* h, double* hb
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const double vf = hVf[b];
    hb[b] = vf*hRef[b] + (1.0 - vf)*(h[m.bCell[b]] + hGrad[b]/m.bDelta[b]);
}

//- The enthalpy equation's explicit terms, added to its right-hand side:
//  - fvc::ddt(rho, K) (Euler) - fvc::div(phi, K) with the weights wK (the
//  scheme of div(phi,K)) + dpdt (pressureWork(-dpdt))
__global__ void kGasHSource
(
    const DMesh m, const double rDeltaT, const int boundedK, const double* wK,
    const double* phi, const double* phiB, const double* K, const double* Kb,
    const double* K0, const double* rho, const double* rho0, const double* dpdt,
    double* B
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double sPK = 0, netPhi = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double Kn = K[m.nei[f]];
        const double Kf = wK[f]*(K[m.own[f]] - Kn) + Kn;
        if (e >= 0)
        {
            sPK += phi[f]*Kf; netPhi += phi[f];
        }
        else
        {
            sPK -= phi[f]*Kf; netPhi -= phi[f];
        }
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        sPK += phiB[b]*Kb[b];
        netPhi += phiB[b];
    }
    const double V = m.V[c];
    double S = -V*(rDeltaT*(rho[c]*K[c] - rho0[c]*K0[c]));
    S -= V*(boundedK ? sPK/V - (netPhi/V)*K[c] : sPK/V);
    S += V*dpdt[c];
    B[c] += S;
}

//- Momentum matrix, internal faces, with the convection weights given (the
//  limited V scheme, upwind or linear; linearUpwind: upwind weights and the
//  explicit correction), the Laplacian and the dev2 stress as kUFaces
__global__ void kGasUFaces
(
    const DMesh m, const int kind, const int corrected, const double* w,
    const double* phi, const double* G, UCoeffs u
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double ph = phi[f];
    const double wf = m.w[f];
    const double nuO = u.nuC[o], nuN = u.nuC[n];
    const double nuf = wf*nuO + (1.0 - wf)*nuN;
    const double g = nuf*m.magSf[f]*m.nodc[f];
    const double lower = -w[f]*ph - g;
    u.lower[f] = lower;
    u.upper[f] = lower + ph;
    double Gf[9];
    for (int k = 0; k < 9; k++) Gf[k] = wf*G[9*o+k] + (1.0 - wf)*G[9*n+k];
    double e[3] = {0, 0, 0};
    if (kind == GS_GAS_LINEAR_UPWIND)
    {
        const bool fromOwner = ph > 0;
        const int cu = fromOwner ? o : n;
        const double* d = fromOwner ? m.dO + 3*f : m.dN + 3*f;
        for (int j = 0; j < 3; j++)
        {
            double cj = 0;
            for (int i = 0; i < 3; i++) cj += d[i]*G[9*cu+3*i+j];
            e[j] -= ph*cj;
        }
    }
    if (corrected)
    {
        const double gm = nuf*m.magSf[f];
        for (int j = 0; j < 3; j++)
        {
            double cj = 0;
            for (int i = 0; i < 3; i++) cj += m.corr[3*f+i]*Gf[3*i+j];
            e[j] += gm*cj;
        }
    }
    double sd[3];
    sDotDev2T(m.Sf + 3*f, Gf, sd);
    for (int j = 0; j < 3; j++) e[j] += nuf*sd[j];
    u.e[3*f] = e[0]; u.e[3*f+1] = e[1]; u.e[3*f+2] = e[2];
}

//- thermo.rho() of psiThermo: p*psi, cells or boundary faces
__global__ void kGasRho(const int n, const double* p, const double* psi, double* rho)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) rho[i] = p[i]*psi[i];
}

//- correctPressure, internal faces: phiHbyA = interpolate(rho)*flux(HbyA)
//  (ddtCorr is added after), rhorAUf = interpolate(rho*rAU), and the
//  Laplacian's coefficient rhorAUf |Sf| deltaCoeffs
__global__ void kGasPFaces
(
    const DMesh m, const double* HbyA, const double* rho, const double* rhorAU,
    double* phiHbyA, double* g, double* rhorAUf
)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= m.nF) return;
    const int o = m.own[f], n = m.nei[f];
    const double wf = m.w[f];
    double s = 0;
    for (int j = 0; j < 3; j++)
    {
        s += m.Sf[3*f+j]*(wf*(HbyA[3*o+j] - HbyA[3*n+j]) + HbyA[3*n+j]);
    }
    const double rhof = wf*(rho[o] - rho[n]) + rho[n];
    const double rA = wf*(rhorAU[o] - rhorAU[n]) + rhorAU[n];
    phiHbyA[f] = rhof*s;
    g[f] = rA*m.magSf[f]*m.nodc[f];
    rhorAUf[f] = rA;
}

//- correctPressure, boundary faces: phiHbyA = rho_b (Sf & HbyA_b), HbyA_b
//  being U_b where U is not assignable (constrainHbyA: fixedValue) and the
//  cell's HbyA elsewhere (pressureInletOutletVelocity, zeroGradient); p's
//  coefficients: zeroGradient none; a fixed value -rhorAUf_b|Sf|deltaCoeffs
//  and that times the value; totalPressure sets its value first,
//  p0 - 0.5 rho_b neg(phi) |U_b|^2 with the flux before this corrector
//  (dynamicPressure with psi none; pressureInletOutletVelocity's tangential
//  velocity is zero)
__global__ void kGasPBFaces
(
    const DMesh m, const int* bPType, const double* bPRef, const double* HbyA,
    const double* Ub, const double* rhob, const double* rAU, const double* phiB,
    double* pb, double* phiHbyAB, double* pic, double* pbc
)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    const int c = m.bCell[b];
    const double* S = m.bSf + 3*b;
    const double* hu = m.bUType[b] == GS_FIXED_VALUE ? Ub + 3*b : HbyA + 3*c;
    const double sH = S[0]*hu[0] + S[1]*hu[1] + S[2]*hu[2];
    phiHbyAB[b] = rhob[b]*sH;
    const int t = bPType[b];
    if (t == GS_GAS_P_ZERO_GRADIENT)
    {
        pic[b] = 0;
        pbc[b] = 0;
        return;
    }
    if (t == GS_GAS_P_TOTAL)
    {
        const double* ub = Ub + 3*b;
        const double ng = phiB[b] < 0 ? 1.0 : 0.0;
        const double mU = ub[0]*ub[0] + ub[1]*ub[1] + ub[2]*ub[2];
        const double K0mKp =
            m.bUType[b] == GS_FIXED_VALUE ? -0.5*ng*mU : 0.5*ng*0.0 - 0.5*ng*mU;
        pb[b] = bPRef[b] + rhob[b]*K0mKp;
    }
    const double gb = (rhob[b]*rAU[c])*m.bMagSf[b]*m.bDelta[b];
    pic[b] = -gb;
    pbc[b] = -gb*pb[b];
}

//- The pressure equation's cells, as kPCells (the Laplacian with
//  div(phiHbyA) + V fvc::ddt(rho) on the right) with
//  psi*correction(fvm::ddt(p)): psi rDeltaT V (p - p*) beside the
//  divergence, p* the pressure when the equation is built
__global__ void kGasPCells
(
    const DMesh m, const double rDeltaT, const double* g, const double* phiHbyA,
    const double* phiHbyAB, const double* fc, const int useCorr,
    const double* pic, const double* pbc, const double* ddtRho,
    const double* psi, const double* pStar,
    double* pDiag, double* pDiagFull, double* pB, double* vals, const int* diagPos,
    double* pSrc
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    double d = 0, src = 0;
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        const double s = e >= 0 ? 1.0 : -1.0;
        d -= g[f];
        src += s*phiHbyA[f];
        if (useCorr) src -= s*fc[f];
    }
    double ic = 0, bc = 0;
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        src += phiHbyAB[b];
        ic += pic[b];
        bc += pbc[b];
    }
    src += ddtRho[c];
    pSrc[c] = src;
    const double a = psi[c]*(rDeltaT*m.V[c]);
    d -= a;
    src -= a*pStar[c];
    pDiag[c] = d;
    pDiagFull[c] = d + ic;
    pB[c] = src + bc;
    vals[diagPos[c]] = d + ic;
}

//- The pressure equation's residual b - A p written with differences of p
//  only (p is 1e5 Pa and moves by fractions of a pascal: the products of the
//  plain form lose those digits): the right-hand side before the psi and
//  boundary terms, + rhorAUf_b|Sf|deltaCoeffs (p_c - p_b) on fixed-value
//  faces, + psi rDeltaT V (p_c - p*_c), - the Laplacian's g (p_nb - p_c)
__global__ void kGasPResidual
(
    const DMesh m, const double rDeltaT, const double* g, const double* pic,
    const double* pb, const double* psi, const double* pStar, const double* p,
    const double* pSrc, double* r
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= m.nC) return;
    const double pc = p[c];
    double v = pSrc[c];
    for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)
    {
        const int e = m.cfFace[q];
        const int f = e >= 0 ? e : ~e;
        v -= g[f]*(p[m.cfNbr[q]] - pc);
    }
    for (int q = m.cbStart[c]; q < m.cbStart[c+1]; q++)
    {
        const int b = m.cbFace[q];
        v -= pic[b]*(pc - pb[b]);
    }
    v += psi[c]*(rDeltaT*m.V[c])*(pc - pStar[c]);
    r[c] = v;
}

//- x += d
__global__ void kGasAdd(const int n, const double* d, double* x)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] += d[i];
}

//- p on its boundary after the solve: zeroGradient faces take the cell's
__global__ void kGasPEval(const DMesh m, const int* bPType, const double* p, double* pb)
{
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= m.nB) return;
    if (bPType[b] == GS_GAS_P_ZERO_GRADIENT) pb[b] = p[m.bCell[b]];
}

//- U = HbyA - rAU*fvc::grad(p)
__global__ void kGasUCorrect
(
    const int n, const double* HbyA, const double* rAU, const double* gp, double* U
)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; k++) U[3*c+k] = HbyA[3*c+k] - rAU[c]*gp[3*c+k];
}

//- dpdt = fvc::ddt(p), Euler
__global__ void kGasDpdt
(
    const int n, const double rDeltaT, const double* p, const double* p0, double* dpdt
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) dpdt[i] = rDeltaT*(p[i] - p0[i]);
}

namespace gsg
{

//- The ideal-gas state of a gss::State (gsGasInit)
struct State
{
    gsGasControls c;
    GasMix mix;
    // boundary conditions: T and p per face, the species per specie per face
    int *bTType, *bPType, *yType;
    double *bTRef, *bPRef, *yRef;
    // psi, the old time's p, dpdt, p when the pressure equation is built
    double *psi, *psib, *pOld, *dpdt, *pStar;
    // the pressure solve in correction form: the right-hand side before the
    // psi and boundary terms, the residual, the correction
    double *pSrc, *pRes, *dp;
    // faces: a limiter, and the weights of the species and energy, K and U
    double *lim, *w, *wK, *wU;
    // the energy's mixed condition per boundary face
    double *hVf, *hRef, *hGrad;
};

} // namespace gsg
