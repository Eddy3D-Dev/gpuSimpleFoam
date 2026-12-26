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
        _, msl, _ = tr("__global__ void kA(double* s) { blockAdd(1.0, &s[0]); }")
        self.assertIn("threadgroup gsReal gsm_tg[8];", msl)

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
        self.assertIn("GS_LAUNCH(kA, blocks(std::max(n, 1)), TPB, 0, n, g(1, 2), x);", f)
        self.assertIn("GS_LAUNCH(kA, 1, 1, st, n, gsReal(n), x // note )", f)
        self.assertIn("[&]{ GS_LAUNCH(kA, n, TPB, st, n, 1.0, x); }", f)
        self.assertNotIn("<<<", host)


class Qualifiers(unittest.TestCase):   # rule 5
    def test_pointers_and_products(self):
        _, msl, _ = tr("""struct S { double* s; };
__device__ inline double h(const S& s, const double* a, const int k) { return s.s[k]*a[k]; }
__global__ void kA(const int n, const S s, double* x)
{ const double *p = x + 1, *q = x; const float* f = reinterpret_cast<const float*>(x);
  x[0] = n * p[0] + (n)*h(s, q, n)*f[0]; }""")
        f = flat(msl).replace("device* ", "device*")
        self.assertIn("inline gsReal h(const S thread& s, const gsReal device*a, const int k)", f)
        self.assertIn("const gsReal device*p = x + 1, *q = x;", f)
        self.assertIn("reinterpret_cast<const float device*>(x)", f)
        self.assertIn("n * p[0] + (n)*h(s, q, n)*f[0]", f)

    def test_thread_table(self):
        old = set(c.THREAD_POINTERS)
        c.THREAD_POINTERS.add(("h", "m"))
        try:
            _, msl, _ = tr("__device__ void h(int* m, int* d) { m[0] = d[0]; }\n"
                           "__global__ void kA(int* d) { int l[2]; h(l, d); d[1] = l[0]; }")
        finally:
            c.THREAD_POINTERS.clear()
            c.THREAD_POINTERS.update(old)
        self.assertIn("int thread* m, int device* d", msl)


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


class Loud(unittest.TestCase):
    CASES = {
        "asm": ("\n__global__ void kA(int* x) { asm(\"nop\"); }", 2),
        "unknown built-in": ("__global__ void kA(int* x)\n{\n x[0] = __clz(3); }", 3),
        "shared in a helper": ("__device__ void h(int* x) { __shared__ int s; x[0] = s; }\n"
                               "__global__ void kA(int* x) { h(x); }", 1),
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
