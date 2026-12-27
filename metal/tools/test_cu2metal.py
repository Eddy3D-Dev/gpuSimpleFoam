#!/usr/bin/env python3
"""Unit tests for cu2metal.py, one group per rule of PLAN.md section 3.1.

Run from anywhere: python3 metal/tools/test_cu2metal.py
The last group also compiles its output if metal/build/mslCompile exists.
"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cu2metal as c  # noqa: E402

IDX = "const int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return;"
DEFS = {"GS_NO_COND_GRAPH": "1", "CUDART_VERSION": "12000"}


def tr(src, file="t.cuh", rename=None, only=None, more=()):
    log = []
    t = c.Translator("", DEFS, rename, log.append)
    for name, text in more:
        t.translate(text, name)
    host, msl = t.translate(src, file, only)
    return host, msl, log


def flat(s):
    return re.sub(r"\s+", " ", s)


class Split(unittest.TestCase):        # rule 1
    SRC = """
namespace a {
const int TPB = 256;
const char* const unusedText = "x";
struct M { int n = 0; const double *x = nullptr, *y = nullptr; double* r[3]; };
struct HostOnly { std::vector<int> v; };
#define TWICE(q) ((q)*2.0)
__device__ inline double half(const double v) { return v/2; }
__device__ inline double unused(double v) { return v; }
__global__ void kA(const int n, const M m, double* out)
{ %s if (i < TPB) out[i] = TWICE(half(m.x[i])); }
int hostFn(int n) { return n*TPB; }
}
""" % IDX

    def test_split(self):
        host, msl, log = tr(self.SRC)
        self.assertIn("constant int TPB = 256;", msl)
        self.assertIn("#define TWICE(q) ((q)*2.0)", msl)
        self.assertIn("const gsReal device*x , *y;", flat(msl))
        self.assertIn("gsReal device* r[3];", msl)
        for host_only in ("hostFn", "HostOnly", "unusedText", "unused("):
            self.assertNotIn(host_only, msl)
        self.assertIn("int hostFn(int n) { return n*TPB; }", host)
        self.assertNotIn("half", host)
        self.assertTrue(any("helper unused" in x for x in log))

    def test_line_numbers_survive(self):
        host, _, _ = tr(self.SRC)
        body = host.split('#line 1 "t.cuh"\n')[1]
        want = self.SRC.split("\n").index("int hostFn(int n) { return n*TPB; }")
        self.assertEqual(body.split("\n").index("int hostFn(int n) { return n*TPB; }"), want)

    def test_later_files_see_earlier_ones(self):
        _, msl, _ = tr("__global__ void kB(const int n, const M m, double* o) { o[0] = m.x[0]; }",
                       "u.cuh", more=[("t.cuh", self.SRC)])
        self.assertIn("struct M", msl)

    def test_conditionals(self):
        src = """
#ifndef G
#define G
#if CUDART_VERSION >= 12040 && !defined(GS_NO_COND_GRAPH)
#define LOOP 1
__global__ void kDead(double* x, cudaGraphConditionalHandle h) { x[0] = 0; }
#else
__global__ void kLive(double* x) { x[0] = 1; }
#endif
#ifdef LOOP
int dead;
#endif
#endif
"""
        host, msl, _ = tr(src)
        self.assertIn("kLive", msl)
        self.assertNotIn("kDead", msl + host)
        self.assertNotIn("int dead", host)


class Precision(unittest.TestCase):    # rules 2 and 3
    def test_double(self):
        host, msl, _ = tr('__global__ void kA(double* x) { double a = double(1); x[0] = a; }\n'
                          'std::vector<double> v; const char* s = "double"; // double\n')
        self.assertNotRegex(msl, r"\bdouble\b")
        self.assertIn("std::vector<gsReal> v;", host)
        self.assertIn('"double"', host)

    def test_constants(self):
        host, msl, log = tr("__global__ void kA(double* x) { x[0] = 1e300; x[1] = 2.220446049250313e-16;\n"
                            "x[2] = 1e-20; x[3] = 1.5e-60; }\ndouble big() { return 1e-300; }")
        self.assertIn("x[0] = 1e37; x[1] = 1.1920929e-7;", msl)
        self.assertIn("x[2] = 1e-20; x[3] = 1e-37;", msl)
        self.assertIn("return 1e-37;", host)
        self.assertEqual([x.split(": ")[1] for x in log], ["t.cuh:1", "t.cuh:1", "t.cuh:2", "t.cuh:3"])

    def test_relative_constant_is_per_kernel(self):
        _, msl, _ = tr("__global__ void kInvertDense(double* x) { x[0] = 1e-12; }\n"
                       "__global__ void kB(double* x) { x[0] = 1e-12; }")
        self.assertIn("x[0] = 1e-6;", msl)
        self.assertIn("x[0] = 1e-12;", msl)


class Kernels(unittest.TestCase):      # rules 4 and 7
    def test_kernel(self):
        host, msl, _ = tr("__global__ void kA\n(\n    const int n, const int* p, const float w,\n"
                          "    double* z = nullptr, const int nz = 0\n)\n{ %s z[i] = w*p[i]; }" % IDX)
        self.assertIn("struct kA_Args { int n; const int device* p; float w; gsReal device* z; int nz; };", flat(msl))
        self.assertIn("kernel void kA(constant kA_Args& gsmA [[buffer(0)]], GSM_KERNEL_PARAMS)", msl)
        self.assertIn("const int device* p = gsmA.p;", flat(msl))
        self.assertIn("struct kA_Args { int n; const int* p; float w; gsReal* z = nullptr; int nz = 0;", host)

    def test_reduction_memory(self):
        host, msl, _ = tr("__global__ void kA(double* s) { blockAdd(1.0, &s[0]); }")
        self.assertIn("device GsmRedBuf& gsm_red [[buffer(1)]]", msl)
        self.assertIn("threadgroup float2 gsm_tg[512];", msl)
        self.assertIn("gsm_blockAddDet(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, 1.0, &s[0]);", msl)
        self.assertIn("nullptr, true}", host)
        for n, size in ("4", "512"), ("9", "(128*(9) > 512 ? 128*(9) : 512)"), ("3*Q", "(128*(3*Q) > 512 ? 128*(3*Q) : 512)"):
            _, msl, _ = tr("const int Q = 2; __global__ void kA(double* s) { double v[%s]; blockAddN<%s>(v, s, v); }" % (n, n))
            self.assertIn(f"threadgroup float2 gsm_tg[{size}];", msl)

    def test_sums_share_a_barrier(self):
        def sums(body):
            return flat(tr("__global__ void kA(double* s, double* t, const int q)\n{\n    double a = 1;\n    %s\n}" % body)[1])
        msl = sums("blockAdd(a, &s[q]);\n    blockAdd(2*a, s + 1);\n    if (q) blockAdd(a, &s[2]);")
        self.assertIn("{ const gsReal gsm_v[2] = {gsReal(a), gsReal(2*a)}; const int gsm_i[2] = {int((&s[q]) - s), int((s + 1) - s)}; "
                      "gsm_blockAddNDet<2>(gsm_tg, gsm_red, gsm_rslot, blockIdx.x, gridDim.x, gsm_lane, gsm_simd, gsm_v, s, gsm_i); }", msl)
        self.assertIn("if (q) gsm_blockAddDet(", msl)
        # never more than the threadgroup array holds, and only into one array
        self.assertEqual(re.findall(r"gsm_blockAddNDet<(\d)>", sums(" ".join(f"blockAdd({k}.5, s + {k});" for k in range(6)))), ["4", "2"])
        self.assertNotIn("gsm_blockAddNDet", sums("blockAdd(a, s); blockAdd(a, t);"))

    def test_kufaces_cell_divdevtau(self):
        src = ("__device__ inline void sDotDev2T(const double* S, const double* G, double* o) { o[0] = S[0]*G[0]; }\n"
               "__global__ void kUFaces(const double* Sf, const double* G, double* e) {\n"
               "  const int f = 0, o = 0, n = 1; const double wf = 0.5, nuO = 1, nuN = 2, nuf = 1.5; double Gf[9] = {};\n"
               "  double sd[3]; sDotDev2T(m.Sf + 3*f, Gf, sd); for (int j = 0; j < 3; j++) e[j] += nuf*sd[j];\n"
               "}\n")
        # struct M stub so m.Sf is valid
        _, msl, _ = tr("struct M { const double* Sf; };\n" + src.replace("const double* Sf", "const M m"), "gsFlow.cuh")
        self.assertIn("GSM_CELL_DIVDEVTAU", msl)
        self.assertIn("wf*nuO*sdO[j] + (1.0 - wf)*nuN*sdN[j]", msl)

    def test_jstop_prelude_replacement(self):
        src = ("struct JStop { double tol, relTol; int maxSweep; double* state; int guard; };\n"
               "__device__ inline int jStop(const JStop& js, const double* acc, int w, int k, int i) { return 0; }\n"
               "__global__ void kJ(const JStop js, const double* acc, int* out) { out[0] = jStop(js, acc, 3, 0, 1); }\n")
        _, msl, _ = tr(src)
        self.assertIn("struct JStop", msl)
        self.assertNotIn("inline int jStop", msl)
        self.assertIn("out[0] = jStop(js, acc, 3, 0, 1);", msl)

    def test_helper_with_shared_array(self):
        _, msl, _ = tr("template<int P> __device__ inline void share(const double* a, double* m)\n"
                       "{ __shared__ double sM[P]; if (threadIdx.x == 0) sM[0] = a[0]; __syncthreads(); m[0] = sM[0]; }\n"
                       "__global__ void kA(const double* a) { double m[1]; share<2>(a, m); share<3>(a, m); }")
        f = flat(msl)
        self.assertIn("template<int P, class gsmP0, class gsmP1> inline void share(gsmP0 a ,gsmP1 m , "
                      "const uint3 threadIdx, threadgroup gsReal* sM)", f)
        self.assertNotIn("__shared__", msl)
        self.assertIn("threadgroup gsReal gsm_share0_sM[(2)]; threadgroup gsReal gsm_share1_sM[(3)];", f)
        self.assertIn("share<2>(a, m, threadIdx, gsm_share0_sM); share<3>(a, m, threadIdx, gsm_share1_sM);", f)

    def test_helper_with_thread_index(self):
        _, msl, _ = tr("__device__ inline int first(const double (&v)[2]) { return threadIdx.x == 0 && v[0] > 0; }\n"
                       "__global__ void kA(int* x) { double v[2] = {1, 2}; x[0] = first(v); }")
        f = flat(msl)
        self.assertIn("template<class gsmP0> inline int first(gsmP0 v , const uint3 threadIdx)", f)
        self.assertIn("x[0] = first(v, threadIdx);", f)

    def test_enums_and_typedef_structs(self):
        _, msl, _ = tr("enum { VA = 0, VB = 1 };\ntypedef struct { double nu; int n; } gsC;\n"
                       "__device__ inline double f(const gsC& c) { return c.nu; }\n"
                       "__global__ void kA(const gsC c, int* x) { if (x[0] == VB || x[0] == VA) x[0] = f(c); }")
        f = flat(msl)
        self.assertEqual(f.count("enum { VA = 0, VB = 1 };"), 1)
        self.assertIn("struct gsC { gsReal nu; int n; };", f)
        self.assertIn("inline gsReal f(const gsC thread& c)", f)

    def test_bits_of_a_real(self):
        _, msl, _ = tr("__global__ void kA(const double v, double* acc, long long* key)\n"
                       "{ atomicMax(reinterpret_cast<unsigned long long*>(acc + 1),\n"
                       "static_cast<unsigned long long>(__double_as_longlong(v))); }\n"
                       "__global__ void kB(long long* key) { key[0] = 1; }")
        self.assertIn("reinterpret_cast<uint device*>(acc + 1)", flat(msl))
        self.assertIn("static_cast<uint>(__double_as_longlong(v))", msl)
        self.assertIn("long device* key = gsmA.key;", flat(msl))

    def test_stub(self):
        host, msl, _ = tr("__global__ void kKeepWarm(volatile const int* stop, const unsigned long long ns)\n"
                          "{ unsigned long long t; asm volatile(\"mov\" : \"=l\"(t)); }\n"
                          "void f(int* s) { kKeepWarm<<<1, 1>>>(s, 5); }")
        self.assertIn("GSM_KERNEL_PARAMS)\n{\n    const int device* stop = gsmA.stop;", msl)
        self.assertNotIn("asm", msl)
        self.assertIn("GS_LAUNCH(kKeepWarm, 1, 1, 0, s, 5);", host)

    def test_shared(self):
        _, msl, _ = tr("__global__ void kA(double* s) { __shared__ double a, b; a = 1; s[0] = a; }")
        self.assertIn("threadgroup gsReal a, b;", msl)

    def test_launches(self):
        host, _, _ = tr("""__global__ void kA(const int n, const double w, double* x) { x[0] = w; }
void f(int n, double* x, cudaStream_t st)
{
    kA<<<blocks(std::max(n, 1)), TPB>>>(n, g(1, 2), x);
    kA<<<1, 1, 0, st>>>
    (
        n, double(n), x   // note
    );
    if (n < 3 && n > 1) { auto l = [&]{ kA<<<n, TPB, 0, st>>>(n, 1.0, x); }; }
}""")
        f = flat(host)
        self.assertIn("GS_LAUNCH(kA, blocks(gsmMax(n, 1)), TPB, 0, n, g(1, 2), x);", f)
        self.assertIn("GS_LAUNCH(kA, 1, 1, st, n, gsReal(n), x // note )", f)
        self.assertIn("[&]{ GS_LAUNCH(kA, n, TPB, st, n, 1.0, x); }", f)

    def test_api_header(self):
        h = ("#ifndef gpuSimple_H\n#define gpuSimple_H\nenum gsBc { GS_A = 0 };\n"
             "typedef struct { double nu; } gsControls;\n"
             "static inline const char* gsName(const int s) { if (s) { return \"a\"; } return \"b\"; }\n"
             "GS_API int gsIterate(gsControls* c);\n#endif\n")
        t = c.Translator("", DEFS, c.api_names(h, "gpuSimple.h"), lambda m: None)
        out = flat(t.host_tokens(c.api_header(c.lex(h, "gpuSimple.h")), "gpuSimple.h"))
        self.assertEqual(out.strip(), "#ifndef gsf_gpuSimple_H #define gsf_gpuSimple_H typedef struct { gsReal nu; } "
                                      "gsf_gsControls; GS_API int gsf_gsIterate(gsf_gsControls* c); #endif")

    def test_mixed_max(self):
        host, _, _ = tr("double f(double x) { return std::max(x, 0.0) + std::max<int>(1, 2); }")
        self.assertIn("return gsmMax(x, 0.0) + std::max<int>(1, 2);", host)

    def test_namespaces_and_order(self):
        a = "namespace ga { __global__ void kA(int* x) { x[0] = N1; } }"
        host, _, _ = tr("const int N1 = 3;\nvoid f(int* x) { ga::kA<<<1, 1>>>(x); if (ga::n < 1) return; }",
                        "b.cu", more=[("a.cuh", a)])
        self.assertIn("{ GS_LAUNCH(ga::kA, 1, 1, 0, x); if (ga::n < 1) return; }", host)
        # a.cuh was read first, and still sees b.cu's constant
        t = c.Translator("", DEFS, None, lambda m: None)
        t.parse(a, "a.cuh")
        t.parse("const int N1 = 3;", "b.cu")
        self.assertIn("constant int N1 = 3;", t.emit("a.cuh")[1])
        t.parse("const int N1 = 4;", "c.cu")
        with self.assertRaises(c.Unsupported):
            t.emit("a.cuh")
        self.assertNotIn("<<<", host)


class Qualifiers(unittest.TestCase):   # rule 5
    def test_pointers_and_products(self):
        _, msl, _ = tr("""struct S { double* s; };
__device__ inline double h(const S& s, const double* a, const int k) { return s.s[k]*a[k]; }
__global__ void kA(const int n, const S s, double* x)
{ const double *p = x + 1, *q = x; const float* f = reinterpret_cast<const float*>(x);
  x[0] = n * p[0] + (n)*h(s, q, n)*f[0]; }""")
        f = flat(msl).replace("device* ", "device*")
        # a helper's pointers and a local one with a value: the compiler deduces the address space
        self.assertIn("template<class gsmP0> inline gsReal h(const S thread& s,gsmP0 a , const int k)", f)
        self.assertIn("const gsReal device*p = x + 1, *q = x;", f)
        self.assertIn("auto f = reinterpret_cast<const float device*>(x)", f)
        self.assertIn("n * p[0] + (n)*h(s, q, n)*f[0]", f)

    def test_namespace_qualifier_dropped(self):
        _, msl, _ = tr("namespace a { __device__ inline int h(int k) { return k; } }\n"
                       "namespace b { __global__ void kA(int* d) { d[0] = a::h(1); } }")
        self.assertIn("d[0] = h(1);", msl)

    def test_thread_arrays(self):
        _, msl, _ = tr("__device__ void h(int* m, int* d = nullptr) { m[0] = d[0]; }\n"
                       "__global__ void kA(int* d) { int l[2]; h(l, d); d[1] = l[0]; }")
        self.assertIn("template<class gsmP0, class gsmP1>  void h(gsmP0 m ,gsmP1 d =nullptr) { m[0] = d[0]; }", msl)


class Text(unittest.TestCase):         # rule 6
    def test_integers(self):
        _, msl, _ = tr("__global__ void kA(const long long n, unsigned long long* k)\n"
                       "{ k[0] = (unsigned long long)n; const unsigned h = unsigned(3); k[1] = (long long)h; }")
        self.assertIn("long n;", msl)
        self.assertIn("ulong device* k;", flat(msl))
        self.assertIn("(ulong)n; const unsigned h = unsigned(3); k[1] = (long)h;", msl)

    def test_templates(self):
        host, msl, _ = tr("template<int N, bool B> __global__ void kT(double* x) { if (B) x[N] = N; }\n"
                          "void f(double* x) { kT<3, true><<<1, 1>>>(x); kT<1, false><<<1, 1>>>(x); }")
        self.assertIn("kernel void kT_3_1(", msl)
        self.assertIn("kernel void kT_1_0(", msl)
        self.assertIn("GS_LAUNCH(kT_3_1, 1, 1, 0, x);", host)


class Output(unittest.TestCase):       # rules 8 and 9
    def test_embed(self):
        s = c.embed("kernel", "gsAmg.cuh")
        self.assertIn('gsmLibrary gsmLib_gsAmg_cuh = {"gsAmg.cuh", R"GSM(kernel)GSM", nullptr};', s)
        with self.assertRaises(c.Unsupported):
            c.embed(')GSM"', "x")

    def test_api(self):
        h = ("typedef struct gsImpl* gsSolver;\ntypedef struct { int n; const double* V; } gsMesh;\n"
             "GS_API gsSolver gsCreate(const gsMesh* m);\nGS_API void gsDestroy(gsSolver);\n")
        names = c.api_names(h, "gpuSimple.h")
        self.assertEqual(set(names), {"gsImpl", "gsSolver", "gsMesh", "gsCreate", "gsDestroy"})
        host, _, _ = tr("gsSolver gsCreate(const gsMesh* m) { return new gsImpl(m->n); }", rename=names)
        self.assertIn("gsf_gsSolver gsf_gsCreate(const gsf_gsMesh* m) { return new gsf_gsImpl(m->n); }", host)

    def test_only(self):
        host, msl, _ = tr("struct Q { std::string s; };\n__global__ void kA(int* x) { x[0] = 1; }\n"
                          "__global__ void kB(int* x) { asm(\"nop\"); }\nint f() { return 1; }", only=["kA"])
        self.assertIn("kA_Args", host)
        self.assertNotIn("kB", host + msl)
        self.assertNotIn("int f()", host)

    def test_loops_written_out(self):
        loop = "for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)"
        src = ("struct M { const int *cfStart = nullptr; const double *w = nullptr; };\n"
               "__device__ inline void lim(double& a, const double b) { if (b > a) a = b; }\n"
               "__global__ void kA(const M m, const int c, double* out)\n{\n    double s = 0, t = 0;\n"
               "    %s\n    {\n        s += m.w[q];   // note\n    }\n"
               "    double* o = out + c;\n"
               "    %s { if (q > 3) s += 1; }\n    %s lim(t, m.w[q]);\n"
               "    __shared__ double sh; o[0] = s + t;\n}\n" % (loop, loop, loop))
        _, msl, _ = tr(src)
        # the loops with a branch, in the body or in a helper it calls, stay
        self.assertEqual(flat(msl).count("for (int q = m.cfStart[c]; q < m.cfStart[c+1]; q++)"), 2)
        self.assertIn("auto o = out + c;", flat(msl))
        # run what was written out, for every length: each entry once and in order
        body = re.search(r"\{ int gsm_q = .*?\n    \} \} .*?(?=\n)", msl, re.S).group(0)
        for n in range(12):
            q, order = 5, []
            chunks = [(int(u), t == "for") for t, u in
                      re.findall(r"(for|if) \((?:; )?gsm_q \+ (\d+) <= gsm_e", flat(body))]
            for u, loops in chunks:
                while q + u <= 5 + n:
                    order += [q + o for o in range(u)]
                    q += u
                    if not loops:
                        break
            self.assertEqual(order, list(range(5, 5 + n)))
        self.assertEqual([int(o) for o in re.findall(r"const int q = gsm_q \+ (\d+);", body)], [0, 1, 2, 3, 0, 1, 0])
        self.assertEqual(body.count("s += m.w[q];"), 7)
        self.assertEqual(msl.count("\n"), tr(src.replace("cfStart[c]", "other[c]"))[1].count("\n"))

    def test_row_loop_written_out(self):
        row = ("#define GSAMG_ROW(i, ss, body) \\\n    { const int s_ = (i) >> 5; const int b_ = ss[s_] + ((i) & 31); const int w_ = 3; \\\n"
               "        %s \\\n        { const int k = b_ + 32*j_; body } }\n"
               "__global__ void kA(const int n, const int* p, const int* col, double* o) { %s GSAMG_ROW(i, p, o[i] += k;) blockAdd(1.0, o); }")
        host, msl, _ = tr(row % ("for (int j_ = 0; j_ < w_; j_++)", IDX))
        self.assertIn("nullptr, true, offsetof(kA_Args, col)};", host)      # where the launch finds the format
        # once for 16-bit and once for 32-bit columns
        self.assertEqual(re.findall(r"j_ \+ (\d+) <= w_", msl), ["8", "4", "2", "1"]*2)
        self.assertEqual([int(o) for o in re.findall(r"32\*\(j_ \+ (\d+)\)", msl)],
                         [*range(8), *range(4), 0, 1, 0]*2)
        # the thread at place gsm_p does row i, whose values keep their place in the sums
        self.assertIn("gsm_p = blockIdx.x*blockDim.x + threadIdx.x, i = gsmRow(gsm_p, col); const uint gsm_at = i & 255;", flat(msl))
        self.assertIn("const int s_ = gsm_p >> 5; const int b_ = ss[s_] + (gsm_p & 31);", flat(msl))
        self.assertIn("gsm_simd, 1.0, o, gsm_at);", flat(msl))
        with self.assertRaises(c.Unsupported):
            tr(row % ("for (int j_ = 1; j_ < w_; j_++)", IDX))

    def test_phase_sync_hook(self):
        other = "int %s(S& s)\n{\n    s.sync();\n    return 0;\n}\n"
        src = (other % "gsSetFields"
               + "int gsIterate(S& s)\n{\n    if (s.n)\n    {\n        s.sync();\n    }\n    s.sync();\n    return 0;\n}\n"
               + other % "gsStep")
        for rename in (None, {"gsIterate": "gsf_gsIterate"}):
            host, _, _ = tr(src, file="gpuSimple.cu", rename=rename)
            self.assertEqual(host.count("(gsmPhaseTiming() ? s.sync() : s.check());"), 2)
            self.assertEqual(host.count("s.sync();"), 2)    # the other functions keep their waits
            self.assertLess(host.index("s.sync();"), host.index("gsmPhaseTiming"))
            self.assertLess(host.rindex("gsmPhaseTiming"), host.rindex("s.sync();"))
        with self.assertRaises(c.Unsupported):
            tr(other % "gsStep", file="gpuSimple.cu")
        self.assertNotIn("gsmPhaseTiming", tr(src)[0])      # another file is left alone


class Loud(unittest.TestCase):
    CASES = {
        "asm": ("\n__global__ void kA(int* x) { asm(\"nop\"); }", 2),
        "unknown built-in": ("__global__ void kA(int* x)\n{\n x[0] = __clz(3); }", 3),
        "shared scalar in a helper": ("__device__ void h(int* x) { __shared__ int s; x[0] = s; }\n"
                                      "__global__ void kA(int* x) { h(x); }", 1),
        "reduction in a helper": ("__device__ void h(double* x)\n{ blockAdd(1.0, x); }\n"
                                  "__global__ void kA(double* x) { h(x); }", 2),
        "member launch": ("__global__ void kA(int* x) { x[0] = 1; }\nvoid f(S s, int* x) { s.kA<<<1, 1>>>(x); }", 2),
        "unknown type": ("__global__ void kA(int* x)\n{ Foo * y; }", 2),
        "unknown kernel": ("void f()\n{ kNo<<<1, 1>>>(3); }", 2),
        "dynamic memory": ("__global__ void kA(int* x) { kB<<<1, 1, 64>>>(x); }", 1),
        "three-part launch": ("__global__ void kA(int* x) { x[0] = 1; }\nvoid f(int* x) { kA<<<1, 1, 64>>>(x); }", 2),
        "non-literal template": ("template<int N> __global__ void kT(int* x) { x[N] = 1; }\n"
                                 "template<int M> void f(int* x) { kT<M><<<1, 1>>>(x); }", 2),
        "unknown condition": ("\n#if SOMETHING > 2\nint x;\n#endif", 2),
        "struct with methods": ("struct S { int n;\n int f() { return n; } };\n"
                                "__global__ void kA(const S s, int* x) { x[0] = s.n; }", 2),
        "reference parameter": ("__global__ void kA(int& x) { x = 1; }", 1),
        "device lambda": ("void f() { auto l = [] __device__ (int i) { return i; }; }", 1),
        "duplicate kernel": ("namespace a { __global__ void kA(int* x) { x[0] = 1; } }\n"
                             "namespace b { __global__ void kA(int* x) { x[0] = 2; } }", 2),
    }

    def test_errors_name_file_and_line(self):
        for what, (src, line) in self.CASES.items():
            with self.subTest(what):
                with self.assertRaises(c.Unsupported) as e:
                    tr(src)
                self.assertRegex(str(e.exception), rf"^t\.cuh:{line}: ")

    def test_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"bad.cuh"
            f.write_text("\n\n__global__ void kA(int* x) { asm(\"nop\"); }\n")
            r = subprocess.run([sys.executable, str(HERE/"cu2metal.py"), "--out", d, str(f)],
                               capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("bad.cuh:3:", r.stderr)


class Compile(unittest.TestCase):
    TOOL = HERE.parent/"build"/"mslCompile"

    @unittest.skipUnless(TOOL.exists(), "metal/build/mslCompile is not built")
    def test_msl_compiles(self):
        src = """struct M { int n = 0; const double *x = nullptr, *y = nullptr; double* r[3]; };
const int TPB = 256;
__device__ inline double h(const M& m, const int k) { return m.x[k]*m.y[k]; }
template<int N> __global__ void kT(const int n, const M m, double* s, unsigned long long* c)
{ __shared__ double sh; %s __syncthreads(); if (threadIdx.x == 0) sh = N; __syncthreads();
  double* p = m.r[(N + 1) %% 3]; p[i] = sh; c[i] = (unsigned long long)i << 40; blockAdd2(h(m, i), 1.0, s); }
void f(const M& m, double* s, unsigned long long* c) { kT<2><<<1, TPB>>>(m.n, m, s, c); }""" % IDX
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"t.cuh").write_text(src)
            subprocess.run([sys.executable, str(HERE/"cu2metal.py"), "--out", d + "/o", d + "/t.cuh"], check=True)
            r = subprocess.run([str(self.TOOL), d + "/o/t.cuh.msl"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)


if __name__ == "__main__":
    unittest.main()
