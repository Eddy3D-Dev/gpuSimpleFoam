// amgCheck: the translated gsAmg against a double-precision CPU reference, on
// the matrices of upstream's tests/amg/amgBench.cu (fixed value on x = 0).
//   amgCheck N [stretch] [ref]
// The reference is kept in build/ref-N-stretch.bin (its double residual is
// checked whenever it is read); with ref, only that file is made.
// The host side stays in double here; only the solver under test uses gsReal.
#include "gsAmg.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

typedef std::vector<double> Vec;
static double now()
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Csr
{
    int n;
    std::vector<int> rp, ci;
    Vec v, d;
    void mul(const Vec& x, Vec& y) const
    {
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            for (int k = rp[i]; k < rp[i+1]; k++) s += v[k]*x[ci[k]];
            y[i] = s;
        }
    }
};

static Csr poisson(const int N, const double stretch)
{
    Vec hy(N);
    double h = 1, sum = 0;
    for (int j = 0; j < N; j++) { hy[j] = h; sum += h; h *= stretch; }
    for (double& x : hy) x /= sum;
    const double area = 1.0/N/N;
    Csr A;
    A.n = N*N*N;
    A.rp.assign(1, 0);
    A.d.resize(A.n);
    for (int k = 0; k < N; k++) for (int j = 0; j < N; j++) for (int i = 0; i < N; i++)
    {
        const int c = i + N*(j + N*k);
        const double side = hy[j];
        double g[7] = {
            k > 0 ? side : 0, j > 0 ? area/(0.5*(hy[j] + hy[j-1])) : 0, i > 0 ? side : 0, 0,
            i < N-1 ? side : 0, j < N-1 ? area/(0.5*(hy[j] + hy[j+1])) : 0, k < N-1 ? side : 0};
        const int off[7] = {-N*N, -N, -1, 0, 1, N, N*N};
        double d = i == 0 ? -2*side : 0;
        for (double q : g) d -= q;
        g[3] = A.d[c] = d;
        for (int q = 0; q < 7; q++) if (g[q] != 0) { A.ci.push_back(c + off[q]); A.v.push_back(g[q]); }
        A.rp.push_back(int(A.ci.size()));
    }
    return A;
}

static double dot(const Vec& a, const Vec& b)
{
    double s = 0;
    for (size_t i = 0; i < a.size(); i++) s += a[i]*b[i];
    return s;
}
static double l1(const Csr& A, const Vec& b, const Vec& x)
{
    Vec y(A.n);
    A.mul(x, y);
    double s = 0;
    for (int i = 0; i < A.n; i++) s += std::fabs(b[i] - y[i]);
    return s;
}

//- Jacobi-preconditioned CG in double to |r|_1 <= rel |b|_1
static int cg(const Csr& A, const Vec& b, Vec& x, const double rel)
{
    const int n = A.n;
    Vec r(b), z(n), p(n), q(n);
    double b1 = 0, rz = 0;
    for (int i = 0; i < n; i++) { b1 += std::fabs(b[i]); z[i] = r[i]/A.d[i]; }
    p = z;
    rz = dot(r, z);
    for (int it = 1; it < 20000; it++)
    {
        A.mul(p, q);
        const double a = rz/dot(p, q);
        double r1 = 0;
        for (int i = 0; i < n; i++)
        {
            x[i] += a*p[i]; r[i] -= a*q[i]; r1 += std::fabs(r[i]); z[i] = r[i]/A.d[i];
        }
        if (r1 <= rel*b1) return it;
        const double rn = dot(r, z), beta = rn/rz;
        rz = rn;
        for (int i = 0; i < n; i++) p[i] = z[i] + beta*p[i];
    }
    return -1;
}

template<class T> static T* up(const std::vector<T>& h)
{
    T* d;
    GSAMG_CUDA(cudaMalloc(&d, h.size()*sizeof(T)));
    GSAMG_CUDA(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) try
{
    const int N = argc > 1 ? std::atoi(argv[1]) : 64;
    const double stretch = argc > 2 ? std::atof(argv[2]) : 1;
    const Csr A = poisson(N, stretch);
    const int n = A.n;
    Vec b(n), zero(n, 0.0), ref(n, 0.0);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> U(-1, 1);
    double mean = 0;
    for (double& q : b) mean += (q = U(rng));
    for (double& q : b) q -= mean/n;
    const double r0 = l1(A, b, zero);
    char file[64];
    std::snprintf(file, sizeof(file), "build/ref-%d-%g.bin", N, stretch);
    FILE* f = std::fopen(file, "rb");
    if (!f || std::fread(ref.data(), sizeof(double), n, f) != size_t(n))
    {
        std::fill(ref.begin(), ref.end(), 0.0);
        const int its = cg(A, b, ref, 1e-10);
        std::printf("%s: double CG, %d its\n", file, its);
        FILE* o = std::fopen(file, "wb");
        if (o) { std::fwrite(ref.data(), sizeof(double), n, o); std::fclose(o); }
    }
    if (f) std::fclose(f);
    if (argc > 3) return 0;
    const double refRes = l1(A, b, ref)/r0;
    std::printf("N %d  cells %d  stretch %g  reference: double CG, |r|/|r0| %.1e\n", N, n, stretch, refRes);

    const std::vector<gsReal> vf(A.v.begin(), A.v.end()), bf(b.begin(), b.end());
    const int *rp = up(A.rp), *ci = up(A.ci);
    const gsReal *v = up(vf), *db = up(bf);
    gsReal* x = up(std::vector<gsReal>(n, 0));
    gsamg::Solver amg;
    double t = now();
    amg.setup(n, int(A.v.size()), rp, ci, v);
    GSAMG_CUDA(cudaDeviceSynchronize());
    std::printf("  setup %.0f ms;", now() - t);
    t = now();
    for (int k = 0; k < 10; k++) amg.refresh();
    GSAMG_CUDA(cudaDeviceSynchronize());
    std::printf(" refresh %.2f ms\n", (now() - t)/10);

    bool ok = refRes < 2e-10;
    for (const double rel : {1e-2, 1e-4, 1e-6})
    {
        double best = 1e30;
        gsamg::Result r;
        gsmCounters c0 = gsmStats(), c1 = c0;
        for (int rep = 0; rep < 10; rep++)
        {
            GSAMG_CUDA(cudaMemset(x, 0, n*sizeof(gsReal)));
            GSAMG_CUDA(cudaDeviceSynchronize());
            c0 = gsmStats();
            t = now();
            r = amg.solve(db, x, gsReal(rel*r0), 200);
            best = std::min(best, now() - t);
            c1 = gsmStats();
        }
        std::vector<gsReal> xf(n);
        GSAMG_CUDA(cudaMemcpy(xf.data(), x, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
        const Vec xd(xf.begin(), xf.end());
        double e = 0;
        for (int i = 0; i < n; i++) e += (xd[i] - ref[i])*(xd[i] - ref[i]);
        const double res = l1(A, b, xd)/r0, err = std::sqrt(e/dot(ref, ref));
        std::printf("  rel %.0e: %7.2f ms, %2d its, %ld launches, %ld waits; true residual (double) %.2e, error against the reference %.2e%s\n",
            rel, best, r.iters, c1.launches - c0.launches, c1.waits - c0.waits, res, err,
            r.converged ? "" : "  NOT CONVERGED");
        ok = ok && r.converged;
    }

    // x solves the system far below this tolerance: the 48-bit solve has nothing to
    // do and must say so by "not converged", which ends upstream's pass loop
    if (!gsmUseFloatKrylov())
    {
        const gsamg::Result r = amg.solve(db, x, gsReal(1e-2*r0), 200);
        const bool idle = r.iters == 0 && !r.converged && r.finite;
        std::printf("  a solve with nothing to do: %d its, %s%s\n", r.iters, r.converged ? "converged" : "not converged", idle ? "" : "  WRONG");
        ok = ok && idle;

        // as tools/kernels.patch uses it: started before, and all batches launched at once,
        // as many as needed (after the first solve), then too many, then too few
        const char* e = std::getenv("GS_REPRODUCIBLE");
        const bool bits = e && std::atoi(e) != 0;
        std::vector<gsReal> first(n), xk(n);
        gsamg::Result a;
        bool good = true;
        float rate = 0;
        for (const float wrong : {1.0f, 1.0f, 0.3f, 3.0f})
        {
            rate *= wrong;
            GSAMG_CUDA(cudaMemset(x, 0, n*sizeof(gsReal)));
            amg.start(db, x);
            const long waits = gsmStats().waits;
            bool behind = false;
            const gsamg::Result c = amg.solve(db, x, gsReal(1e-4*r0), 200, true, &rate, [&]{ behind = true; gsmMark(); });
            std::printf("  started ahead: %d its, %ld waits\n", c.iters, gsmStats().waits - waits);
            GSAMG_CUDA(cudaMemcpy(xk.data(), x, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
            // nothing left to do for a looser tolerance, something for a tighter one
            good = good && behind && c.converged && !amg.again(c, gsReal(1e-2*r0)) && amg.again(c, gsReal(1e-6*r0));
            if (!a.iters) { a = c; first = xk; }
            else if (bits) good = good && a.iters == c.iters && a.r == c.r && !std::memcmp(first.data(), xk.data(), n*sizeof(gsReal));
        }
        // the first batch runs before r0 is known: nothing of it is left if x needed none
        amg.start(db, x);
        const gsamg::Result none = amg.solve(db, x, gsReal(1e-2*r0), 200, true, &rate, [&]{ good = false; });
        GSAMG_CUDA(cudaMemcpy(xk.data(), x, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
        good = good && !none.iters && !none.converged && (!bits || !std::memcmp(first.data(), xk.data(), n*sizeof(gsReal)));
        // the final check is what the next solve starts from
        if (bits) good = good && amg.solve(db, x, gsReal(1e-2*r0), 200).r0 == a.r;
        std::printf("  solves started ahead%s%s\n", bits ? " give the same bits" : "", good ? "" : "  WRONG");
        ok = ok && good;
    }

    // GS_REPRODUCIBLE=1: hierarchies built from scratch, and their solves, give the
    // same bits whatever order the GPU's threads run in, and with 16-bit columns
    // or 32-bit ones (the last two)
    const char* reproducible = std::getenv("GS_REPRODUCIBLE");
    if (reproducible && std::atoi(reproducible) != 0)
    {
        std::vector<gsReal> first(n), again(n);
        bool same = true;
        for (int k = 0; k < 4; k++)
        {
            if (k == 2) setenv("GS_NO_SHORT_COLS", "1", 1);
            gsamg::Solver fresh;
            fresh.setup(n, int(A.v.size()), rp, ci, v);
            GSAMG_CUDA(cudaMemset(x, 0, n*sizeof(gsReal)));
            fresh.solve(db, x, gsReal(1e-6*r0), 200);
            GSAMG_CUDA(cudaMemcpy((k ? again : first).data(), x, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
            same = same && (!k || !std::memcmp(first.data(), again.data(), n*sizeof(gsReal)));
        }
        unsetenv("GS_NO_SHORT_COLS");
        std::printf("  GS_REPRODUCIBLE: four fresh hierarchies, two with 32-bit columns, give %s\n", same ? "the same bits" : "DIFFERENT bits");
        ok = ok && same;
    }

    // As the port uses it: each pass solves A d = r in float for a residual r
    // computed in double, and x += d in double
    Vec xd(n, 0.0), y(n), rd(b);
    double res = 1, rn = r0;
    int its = 0;
    for (int pass = 1; pass <= 6 && res > 1e-8; pass++)
    {
        const std::vector<gsReal> rf(rd.begin(), rd.end());
        gsReal* dr = up(rf);
        GSAMG_CUDA(cudaMemset(x, 0, n*sizeof(gsReal)));
        its += amg.solve(dr, x, gsReal(1e-4*rn), 200).iters;
        std::vector<gsReal> d(n);
        GSAMG_CUDA(cudaMemcpy(d.data(), x, n*sizeof(gsReal), cudaMemcpyDeviceToHost));
        GSAMG_CUDA(cudaFree(dr));
        double e = 0;
        for (int i = 0; i < n; i++) { xd[i] += d[i]; e += (xd[i] - ref[i])*(xd[i] - ref[i]); }
        A.mul(xd, y);
        rn = 0;
        for (int i = 0; i < n; i++) { rd[i] = b[i] - y[i]; rn += std::fabs(rd[i]); }
        res = rn/r0;
        const double err = std::sqrt(e/dot(ref, ref));
        std::printf("  correction form, pass %d: %2d its in all, true residual %.2e, error %.2e\n", pass, its, res, err);
        // PLAN.md, WP0.4: residual 1e-4, and the solution to 1e-3
        if (res <= 1e-4 && err > 1e-3) ok = false;
    }
    ok = ok && res <= 1e-4;
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
catch (const std::string& e)
{
    std::printf("FAIL %s\n", e.c_str());
    return 1;
}
