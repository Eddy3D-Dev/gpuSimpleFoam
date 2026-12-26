#!/usr/bin/env python3
"""gate.py: the Phase 0 gate of PLAN.md: GAMG on N cores against gpuAMG.

3-D lid-driven cavity (unit cube, Re 1000, laminar), steady SIMPLE. For each
size: A = mpirun foamRun with GAMG as in the tutorials, B = serial foamRun with
solver gpuAMG. Both go through libtimedSolver, which prints the wall time of
every p solve. Reported: mean ms per p solve and per iteration over iterations
11 to the last, their ratio, final residuals, and the relative RMS difference
of p and U.

    python3 gate.py --sizes 64,100,128 [--iters 60] [--np 8] [--work DIR]
    python3 gate.py --agree --sizes 32

Needs a sourced OpenFOAM 14 and metal/Allwmake's libraries. The machine should
be idle: what other processes use is sampled during each run and printed.
"""
import argparse
import math
import re
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path

HEAD = "FoamFile {{ format ascii; class {}; object {}; }}\n"


def write(p, cls, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEAD.format(cls, p.name) + body)


def make_case(c, n, iters, solver, smoother, np, tol_p="tolerance 1e-6; relTol 0.01", tol_u="tolerance 1e-5; relTol 0.1"):
    shutil.rmtree(c, ignore_errors=True)
    write(c/"system/blockMeshDict", "dictionary", f"""
vertices ((0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1));
blocks (hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1));
boundary
(
    movingWall {{ type wall; faces ((3 7 6 2)); }}
    fixedWalls {{ type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0) (0 3 2 1) (4 5 6 7)); }}
);
""")
    write(c/"system/controlDict", "dictionary", f"""
solver incompressibleFluid; startFrom startTime; startTime 0; stopAt endTime;
endTime {iters}; deltaT 1; writeControl timeStep; writeInterval {iters};
writeFormat binary; writePrecision 10; timeFormat general; runTimeModifiable no;
libs ("libtimedSolver.so" "libgpuAMGSolvers.so");
""")
    write(c/"system/fvSchemes", "dictionary", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    write(c/"system/fvSolution", "dictionary", f"""
solvers
{{
    p {{ solver timed; timedSolver {solver}; smoother {smoother}; {tol_p}; }}
    U {{ solver smoothSolver; smoother symGaussSeidel; {tol_u}; maxIter 200; }}
}}
SIMPLE {{ nNonOrthogonalCorrectors 0; consistent no; pRefCell 0; pRefValue 0; }}
relaxationFactors {{ fields {{ p 0.3; }} equations {{ U 0.7; }} }}
""")
    write(c/"system/decomposeParDict", "dictionary", f"""
numberOfSubdomains {np}; method hierarchical;
hierarchicalCoeffs {{ n ({' '.join(map(str, split(np)))}); order xyz; }}
""")
    write(c/"constant/physicalProperties", "dictionary", "viscosityModel constant; nu 1e-3;\n")
    write(c/"constant/momentumTransport", "dictionary", "simulationType laminar;\n")
    write(c/"0/U", "volVectorField", """
dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);
boundaryField { movingWall { type fixedValue; value uniform (1 0 0); } fixedWalls { type noSlip; } }
""")
    write(c/"0/p", "volScalarField", """
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField { ".*" { type zeroGradient; } }
""")


def split(np):
    f = [1, 1, 1]
    for q in range(2, np + 1):
        while np % q == 0:
            f[f.index(min(f))] *= q
            np //= q
    return f


def run(cmd, cwd, log):
    with open(cwd/log, "w") as fh:
        if subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode:
            sys.exit(f"{' '.join(cmd)} failed: see {cwd/log}")


def field(path):
    """internalField of a binary double-precision field"""
    raw = path.read_bytes()
    m = re.search(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", raw)
    k = {b"scalar": 1, b"vector": 3}[m.group(1)]
    n = int(m.group(2))*k
    return k, struct.unpack_from(f"<{n}d", raw, m.end())


def rms(a, b, gauge):
    k, x = field(a)
    _, y = field(b)
    mx = my = 0.0
    if gauge:       # p is known up to a constant
        mx, my = sum(x)/len(x), sum(y)/len(y)
    d = sum(((p - mx) - (q - my))**2 for p, q in zip(x, y))
    return math.sqrt(d/sum((p - mx)**2 for p in x))


def analyse(log):
    t = log.read_text()
    # wall clock: OpenFOAM's ExecutionTime is CPU time and misses GPU waits
    rows = re.findall(r"^timedSolver p ms (\S+) at (\S+)", t, re.M)
    p, at = [float(x[0]) for x in rows], [float(x[1]) for x in rows]
    its = [int(x) for x in re.findall(r"Solving for p, .*No Iterations (\d+)", t)]
    res = {}
    for name, i, f in re.findall(r"Solving for (\w+), Initial residual = (\S+), Final residual = (\S+),", t):
        res[name] = (i, f)
    m = p[10:]
    return dict(p=sum(m)/len(m), pmin=min(m), pmax=max(m), its=sum(its[10:])/len(its[10:]),
                iter=(at[-1] - at[9])/(len(at) - 10), res=res)


class Others(threading.Thread):
    """Mean and largest CPU use (cores) of everything but the solver, meanwhile"""

    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.wait(3):
            rows = subprocess.run(["ps", "-Ao", "pcpu=,comm="], capture_output=True, text=True).stdout.splitlines()
            self.seen.append(sum(float(x.split(None, 1)[0]) for x in rows
                                 if not re.search(r"foamRun|mpirun|orted|prterun", x))/100)

    def __str__(self):
        self.stop.set()
        s = self.seen or [float("nan")]
        return f"others used {sum(s)/len(s):.1f} cores on average, {max(s):.1f} at most" \
            + ("  DISTURBED" if sum(s)/len(s) > 2.5 else "")


def analyse_full(log):
    """gpuSimpleFoam's log: its own wall times, iterations 11 on"""
    t = log.read_text()
    loop = [float(x) for x in re.findall(r"LoopTime = (\S+) s", t)]
    p = [1e3*float(x) for x in re.findall(r"^gpuSimple timing: .*pressure (\S+) s", t, re.M)][10:]
    its = [int(x) for x in re.findall(r"Solving for p, .*No Iterations (\d+)", t)][10:]
    res = {}
    for name, i, f in re.findall(r"Solving for (\w+), Initial residual = (\S+), Final residual = (\S+),", t):
        res[name] = (i, f)
    return dict(p=sum(p)/len(p), pmin=min(p), pmax=max(p), its=sum(its)/len(its),
                iter=1e3*(loop[-1] - loop[9])/(len(loop) - 10), res=res)


def solve(c, np):
    """Mesh, run and (if parallel) reconstruct a case"""
    run(["blockMesh"], c, "log.blockMesh")
    if np > 1:
        run(["decomposePar"], c, "log.decomposePar")
        run(["mpirun", "-np", str(np), "foamRun", "-parallel"], c, "log.foamRun")
        run(["reconstructPar", "-latestTime"], c, "log.reconstructPar")
    else:
        run(["foamRun"], c, "log.foamRun")


def agreement(work, n, a):
    """How far apart the solvers are, next to how far GAMG is from itself on
    another number of cores: with the gate's tolerances and with tight ones"""
    t = str(a.iters)
    for label, tols in (("gate tolerances", ()),
                        ("p to relTol 1e-5, U to relTol 1e-8", ("tolerance 0; relTol 1e-5", "tolerance 0; relTol 1e-8"))):
        cases = {}
        for tag, solver, np in (("GAMG-8", "GAMG", a.np), ("GAMG-1", "GAMG", 1), ("gpuAMG", "gpuAMG", 1)):
            c = cases[tag] = work/f"agree-{n}-{tag}-{len(tols)}"
            make_case(c, n, a.iters, solver, a.smoother, a.np, *tols)
            solve(c, np)
        print(f"{n}^3, {label}, {a.iters} iterations: relative RMS difference", flush=True)
        for x, y in (("GAMG-8", "gpuAMG"), ("GAMG-1", "gpuAMG"), ("GAMG-8", "GAMG-1")):
            print(f"  {x} - {y}: p {rms(cases[x]/t/'p', cases[y]/t/'p', True):.2e}, "
                  f"U {rms(cases[x]/t/'U', cases[y]/t/'U', False):.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sizes", default="64,100,128")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--smoother", default="GaussSeidel", help="GAMG's (tutorials: GaussSeidel)")
    ap.add_argument("--agree", action="store_true", help="no timing: field agreement with controls")
    ap.add_argument("--work", default="build/gate")
    ap.add_argument("--runs", default="AB", help="A: foamRun with GAMG on --np cores, B: serial foamRun with\n"
                    "gpuAMG, C: gpuSimpleFoam, the whole iteration on the GPU")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    for n in map(int, a.sizes.split(",")):
        if a.agree:
            agreement(work, n, a)
            continue
        print(f"== {n}^3, {n**3} cells", flush=True)
        out = {}
        for tag, solver in (("A", "GAMG"), ("B", "gpuAMG"), ("C", "all GPU")):
            if tag not in a.runs:
                continue
            c = work/f"{n}-{tag}"
            make_case(c, n, a.iters, "GAMG" if tag == "C" else solver, a.smoother, a.np)
            others = Others()
            others.start()
            if tag == "C":
                run(["blockMesh"], c, "log.blockMesh")
                run(["gpuSimpleFoam"], c, "log.foamRun")
                r = out[tag] = analyse_full(c/"log.foamRun")
            else:
                solve(c, a.np if tag == "A" else 1)
                r = out[tag] = analyse(c/"log.foamRun")
            print(f"{tag} {solver:7s} p solve {r['p']:8.1f} ms (min {r['pmin']:.1f}, max {r['pmax']:.1f}), "
                  f"{r['its']:.1f} its; whole iteration {r['iter']:8.1f} ms; {others}", flush=True)
            print("    last iteration, initial/final residuals: "
                  + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in r["res"].items()), flush=True)
        t = str(a.iters)
        for x in a.runs.replace("A", "") if "A" in a.runs else "":
            dp = rms(work/f"{n}-A"/t/"p", work/f"{n}-{x}"/t/"p", True)
            du = rms(work/f"{n}-A"/t/"U", work/f"{n}-{x}"/t/"U", False)
            print(f"A - {x}, relative RMS difference: p {dp:.2e}, U {du:.2e} "
                  f"{'ok' if max(dp, du) <= 1e-3 else 'ABOVE 1e-3'}")
            print(f"RATIO A/{x}, p solve: {out['A']['p']/out[x]['p']:.2f}   whole iteration: "
                  f"{out['A']['iter']/out[x]['iter']:.2f}", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
