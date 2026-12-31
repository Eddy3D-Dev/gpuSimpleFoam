#!/usr/bin/env python3
"""bench.py: time the GPU solvers against foamRun on refined tutorial meshes.

Each case is an OpenFOAM 14 tutorial whose blockMesh blocks are refined k
times in each meshed direction (2D cases keep their single layer). For every
k the case runs on the GPU solver and with foamRun on 1 and N cores, for a
fixed number of steps (iterations, for steady cases), and the seconds per
step after the first are written to a CSV file:

    case, solver, k, cells, mode, cores, steps, first_step_s, per_step_s,
    pressure_solver, gpu, cpu

The CPU runs use GAMG for the pressure (the faster CPU choice on these
meshes); the GPU solvers use their own defaults. The last step is left out
of the per-step time because a field write may fall in it. Only the GPU and
CPU model names are recorded, no host names.

Run it in a shell where OpenFOAM 14 is sourced and the GPU solvers are on
PATH:

    python3 bench.py --cases damBreak --refine 1,4,8 --cores 8 --out vof.csv

The work directory (default ./bench-work) holds one case directory per run;
--keep leaves them, otherwise each is removed after it is timed.

windAroundBuildings is meshed as the tutorial meshes it (snappyHexMesh, 185k
cells) and not refined. For gpuSimpleFoam the CSV also has the mean seconds
per iteration of each phase (momentum, pressure, correct, turbulence).
--repeat 3 times three GPU runs after one discarded warm-up and reports the
median; --gpu-amg yes|no picks the p solver of the GPU runs:

    python3 bench.py --cases windAroundBuildings --refine 1 --steps 400 \\
        --no-cpu --repeat 3 --gpu-amg yes --out wind.csv
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CASES = {
    # name: tutorial, GPU solver, transient?, blockMeshDict source (None: the
    # case's own system/blockMeshDict), time step for refinement k (None:
    # the tutorial's), pressure field
    "pitzDaily": dict(
        tutorial="incompressibleFluid/pitzDailySteady",
        gpu="gpuSimpleFoam",
        transient=False,
        blockMesh="resources/blockMesh/pitzDaily",
        dt=None,
        p="p",
        # plain SIMPLE for both, with the classic relaxation (the set-up from
        # before gpuSimpleFoam had SIMPLEC)
        setup=[
            ("system/fvSolution", "SIMPLE/consistent", "no"),
            ("system/fvSolution", "relaxationFactors", "{ fields { p 0.3; } equations { U 0.7; \".*\" 0.7; } }"),
        ],
    ),
    # the 185k-cell snappyHexMesh case (no refinement: --refine 1 only);
    # residualControl off so every run makes --steps iterations
    "windAroundBuildings": dict(
        tutorial="incompressibleFluid/windAroundBuildings",
        gpu="gpuSimpleFoam",
        transient=False,
        blockMesh=None,
        mesh=[["surfaceFeatures"], ["blockMesh"], ["snappyHexMesh", "-overwrite"]],
        dt=None,
        p="p",
        setup=[
            ("system/fvSolution", "SIMPLE/residualControl", None),
        ],
    ),
    "hotRoom": dict(
        tutorial="fluid/hotRoomBoussinesq",
        gpu="gpuFluidFoam",
        transient=True,
        blockMesh=None,
        dt=lambda k: 2.0/k,   # the tutorial's 2 s, kept at its Courant number
        p="p_rgh",
    ),
    "damBreak": dict(
        tutorial="incompressibleVoF/damBreakLaminar",
        gpu="gpuVoFFoam",
        transient=True,
        blockMesh=None,
        dt=lambda k: 1e-3/k,
        p="p_rgh",
    ),
}

HEX = re.compile(r"(hex\s*\([^)]*\)\s*)\((\d+)\s+(\d+)\s+(\d+)\)")


def run(cmd, cwd, log=None, check=True):
    """Run cmd (a list) in cwd, its output to cwd/log if given."""
    out = open(Path(cwd)/log, "w") if log else subprocess.DEVNULL
    try:
        r = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT)
    finally:
        if log:
            out.close()
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd} (see {log})")
    return r.returncode


def foam_dict(case, path, entry, value=None, remove=False):
    cmd = ["foamDictionary", "-entry", entry]
    cmd += ["-remove"] if remove else ["-set", str(value)]
    run(cmd + [path], case, check=not remove)


def refine(text, k):
    """Multiply every block's cell counts by k (not a single 2D layer)."""
    def scale(m):
        nx, ny, nz = (int(m.group(i)) for i in (2, 3, 4))
        nz = nz if nz == 1 else nz*k
        return f"{m.group(1)}({nx*k} {ny*k} {nz})"
    new, n = HEX.subn(scale, text)
    if n == 0:
        raise RuntimeError("no hex blocks with literal cell counts to refine")
    return new


def prepare(name, spec, k, steps, case):
    tut = Path(os.environ["FOAM_TUTORIALS"])
    shutil.rmtree(case, ignore_errors=True)
    shutil.copytree(tut/spec["tutorial"], case)
    if spec.get("mesh"):
        # the tutorial's own meshing, unrefined
        if k != 1:
            raise RuntimeError(f"{name} is not refined (--refine 1)")
        for cmd in spec["mesh"]:
            run(cmd, case, "log." + cmd[0])
    else:
        src = tut/spec["blockMesh"] if spec["blockMesh"] else case/"system/blockMeshDict"
        (case/"system/blockMeshDict").write_text(refine(src.read_text(), k))
        run(["blockMesh"], case, "log.blockMesh")
    cd = "system/controlDict"
    for f, entry, value in spec.get("setup", []):
        if value is None:
            foam_dict(case, f, entry, remove=True)
        else:
            foam_dict(case, f, entry, value)
    foam_dict(case, cd, "adjustTimeStep", "no")
    if spec["dt"]:
        foam_dict(case, cd, "deltaT", spec["dt"](k))
    dt = float(subprocess.run(
        ["foamDictionary", "-entry", "deltaT", "-value", cd], cwd=case,
        capture_output=True, text=True, check=True).stdout.split()[0])
    start = float(subprocess.run(
        ["foamDictionary", "-entry", "startTime", "-value", cd], cwd=case,
        capture_output=True, text=True, check=True).stdout.split()[0])
    foam_dict(case, cd, "endTime", repr(start + steps*dt))
    foam_dict(case, cd, "writeControl", "timeStep")
    foam_dict(case, cd, "writeInterval", 10*steps)
    out = subprocess.run(["checkMesh"], cwd=case, capture_output=True, text=True)
    m = re.search(r"^\s*cells:\s*(\d+)", out.stdout, re.M)
    return int(m.group(1)) if m else -1


def cpu_pressure(case, p):
    """GAMG with the DIC smoother for p (and its Final, through $p)."""
    fs = "system/fvSolution"
    for f in (p, p + "Final"):
        r = subprocess.run(
            ["foamDictionary", "-entry", f"solvers/{f}/solver", "-value", fs],
            cwd=case, capture_output=True, text=True)
        if r.returncode == 0:
            foam_dict(case, fs, f"solvers/{f}/solver", "GAMG")
            foam_dict(case, fs, f"solvers/{f}/smoother", "DIC")
            foam_dict(case, fs, f"solvers/{f}/preconditioner", remove=True)


def times(log):
    t = [float(x) for x in re.findall(r"^ExecutionTime = ([0-9.eE+-]+) s", Path(log).read_text(), re.M)]
    if len(t) < 4:
        raise RuntimeError(f"too few steps in {log}")
    return t[0], (t[-2] - t[1])/(len(t) - 3), len(t)


PHASE = re.compile(
    r"^gpuSimple timing: momentum ([0-9.eE+-]+) s, pressure ([0-9.eE+-]+) s .*?"
    r"correct ([0-9.eE+-]+) s(?:, turbulence ([0-9.eE+-]+) s)?", re.M)


def phases(log):
    """gpuSimpleFoam's mean seconds per iteration in momentum, pressure,
    correct and turbulence (the same iterations as times()), or None."""
    rows = PHASE.findall(Path(log).read_text())
    if len(rows) < 4:
        return None
    rows = rows[1:-1]
    return [sum(float(r[i] or 0) for r in rows)/len(rows) for i in range(4)]


def hardware():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    cpu = ""
    try:
        m = re.search(r"^model name\s*:\s*(.*)$", Path("/proc/cpuinfo").read_text(), re.M)
        cpu = m.group(1).strip() if m else ""
    except OSError:
        pass
    return (gpu[0] if gpu else ""), cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", default=",".join(CASES), help="comma-separated: " + ", ".join(CASES))
    ap.add_argument("--refine", default="1,2,4", help="refinement factors k")
    ap.add_argument("--cores", default="8", help="CPU core counts besides 1 (comma-separated; 0: none)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--work", default="bench-work")
    ap.add_argument("--out", default="bench.csv")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--repeat", type=int, default=1,
                    help="GPU runs: time this many after one discarded warm-up run (when above 1) "
                         "and report the median")
    ap.add_argument("--gpu-amg", choices=["default", "yes", "no"], default="default",
                    help="the GPU runs' p solver: gpuAMG yes/no in the p dictionary, or the solver's default")
    a = ap.parse_args()
    if "FOAM_TUTORIALS" not in os.environ:
        sys.exit("source OpenFOAM 14 first")
    gpu, cpu = hardware()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cores = [1] + [int(c) for c in a.cores.split(",") if int(c) > 1]
    fields = ["case", "solver", "k", "cells", "mode", "cores", "steps", "first_step_s",
              "per_step_s", "pressure_solver", "gpu", "cpu",
              "momentum_s", "pressure_s", "correct_s", "turbulence_s"]
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        for name in a.cases.split(","):
            spec = CASES[name]
            for k in (int(x) for x in a.refine.split(",")):
                runs = ([] if a.no_gpu else [("gpu", 1)]) + ([] if a.no_cpu else [("cpu", n) for n in cores])
                for mode, n in runs:
                    case = work/f"{name}-k{k}-{mode}{n}"
                    cells = prepare(name, spec, k, a.steps, case)
                    ph = None
                    if mode == "gpu":
                        solver, psolver = spec["gpu"], "gpu default"
                        if a.gpu_amg != "default":
                            foam_dict(case, "system/fvSolution", f"solvers/{spec['p']}/gpuAMG", a.gpu_amg)
                            psolver = "gpuAMG" if a.gpu_amg == "yes" else "AmgX"
                        if a.repeat > 1:
                            run([solver], case, "log.warm")
                        timed = []
                        for i in range(max(a.repeat, 1)):
                            for d in case.iterdir():
                                # drop the time directories a run wrote
                                if d.is_dir() and d.name != "0" and re.fullmatch(r"[0-9.eE+-]+", d.name):
                                    shutil.rmtree(d)
                            run([solver], case, f"log.run.{i}")
                            timed.append((times(case/f"log.run.{i}")[1], i))
                        # the median run's log is the one reported below
                        timed.sort()
                        shutil.copy(case/f"log.run.{timed[len(timed)//2][1]}", case/"log.run")
                        ph = phases(case/"log.run")
                    else:
                        solver, psolver = "foamRun", "GAMG"
                        cpu_pressure(case, spec["p"])
                        if n == 1:
                            run(["foamRun"], case, "log.run")
                        else:
                            (case/"system/decomposeParDict").write_text(
                                "FoamFile { format ascii; class dictionary; object decomposeParDict; }\n"
                                f"numberOfSubdomains {n};\nmethod scotch;\n")
                            run(["decomposePar"], case, "log.decomposePar")
                            run(["mpirun", "-np", str(n), "foamRun", "-parallel"], case, "log.run")
                    first, per, nst = times(case/"log.run")
                    row = dict(case=name, solver=solver, k=k, cells=cells, mode=mode, cores=n,
                               steps=nst, first_step_s=f"{first:.4g}", per_step_s=f"{per:.4g}",
                               pressure_solver=psolver, gpu=gpu if mode == "gpu" else "", cpu=cpu)
                    if ph:
                        row.update(zip(fields[-4:], (f"{x:.4g}" for x in ph)))
                    w.writerow(row)
                    fh.flush()
                    print(f"{name} k={k} cells={cells} {mode}{n}: {per:.4g} s/step", flush=True)
                    if not a.keep:
                        shutil.rmtree(case, ignore_errors=True)


if __name__ == "__main__":
    main()
