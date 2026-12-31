# Status of the Metal port

One entry per work package of [PLAN.md](PLAN.md). Machine: Apple M2 Max, macOS 27.2,
Command Line Tools only. Build everything with `metal/Allwmake` (with OpenFOAM 14 sourced for
the libraries); commands below run in `metal/`.

## WP0.1 Repository: done

Clone at `409c83b`, branch `metal`, plan and probes in `metal/`.
`git diff --stat 409c83b -- . ':!metal'` prints nothing; `git status` is clean.

## WP0.2 Metal runtime: done

`build/runtimeTest prelude/gsPrelude.metal`:

```
ok    library compiles at the pinned language version, atomic_float included
ok    struct-of-pointers axpy, 1M: max error 0.000000
ok    block reduction, 1M: relative error -0.000000
ok    gsmHostPtr sees the device value
ok    all device memory returned
ok    a stale and a host pointer are refused
ok    SIMD width 32, lanes in thread order, CUDA shuffle semantics
ok    1M contended atomic float adds lose none
ok    isfinite is not optimised away
ok    synchronising inside a capture is refused
ok    capture records without running
ok    3-op graph replayed 5 times in order: 379687
ok    unaligned memset stops at its last byte
ok    10,000 launches grow the footprint by 0.000000 MB
info  launch + synchronise round trip: 373 us
all runtime tests passed
```

Pinned to MSL 3.2, safe math. The runtime refuses a pipeline whose SIMD width is not 32 or whose
MSL argument struct differs in size from the host's. The compare-and-swap `atomicAdd` fallback is in
the prelude (`GSM_CAS_ATOMICS`) but was not needed and is not tested.

## WP0.3 Translator, first version: done

- `python3 tools/test_cu2metal.py`: `Ran 21 tests in 0.415s OK`. Every rule of section 3.1 has a
  test, and 13 unknown constructs each exit with file and line.
- `build/mslCompile build/gen/gsAmg.cuh.msl`: `compiles`. The host code compiles with
  `clang++ -std=c++14` (`Allwmake`).
- Also translates and compiles `gsCore.cuh`, though nothing uses that yet.
- Constants replaced in `gsAmg.cuh`: the singular-pivot threshold `1e-12*dmax` becomes `1e-6*dmax`
  (lines 513 and 1028), because 1e-12 is below float round-off. To review in WP2.3.

## WP0.4 amgBench on Metal: done

`build/amgCheck N stretch`, all six PASS. Reference: Jacobi-CG in double to 1e-10. Milliseconds are
the best of 10, **taken while another job used about 8 CPU cores**. "Correction form" is how the
port uses the solver: float solve for the correction, residual in double.

| Matrix | one solve to 1e-6: ms (its) | true residual | correction form to 1e-4: residual / error | RTX 4000 Ada (upstream, 1e-6) |
|---|---:|---:|---:|---:|
| 64³ uniform | 11.6 (18) | 1.8e-6 | 7.9e-5 / 2.3e-4 (1 pass) | 8.6 (18) |
| 64³ graded 1:1260 | 18.9 (32) | **4.5e-5** | 2.4e-8 / 3.0e-7 (2 passes) | 14.1 (32) |
| 100³ uniform | 34.1 (14) | 7.6e-7 | 2.5e-5 / 4.2e-4 (1 pass) | 29.8 (14) |
| 100³ graded 1:125 | 61.3 (28) | 5.3e-6 | 6.0e-5 / 2.7e-4 (1 pass) | 52.2 (28) |
| 128³ uniform | 92.7 (16) | 2.7e-6 | 6.5e-5 / 3.1e-4 (1 pass) | 77.4 (16) |
| 128³ graded 1:43 | 118.5 (28) | 7.2e-6 | 5.3e-5 / 4.9e-4 (1 pass) | none published |

Finding: in float, CG's own residual drifts from the true one on strongly graded meshes. On
64³ 1:1260 one solve asked for 1e-4 reports success at a true residual of 1.12e-4, and one asked for
1e-6 stops at 4.5e-5. So convergence must be judged on a residual computed in double, as the adapter
and `gpuAMGSolver.C` do. gpuSimpleFoam's own loop (Phase 2) has no such check.

## WP0.5 libgpuAMGSolvers and the gate

Built from the unmodified `gpuAMGSolver.C`. **Result: 1.16x at 1M cells. The 2x gate is not met**; it
falls in the plan's "between 1x and 2x: stop and report" band.

`python3 tests/gate.py --sizes 64,100,128`, plus repeats of run A because single runs of it vary.
Mean wall time per p solve over iterations 11 to 60, solver construction included:

| Cells | A: GAMG, 8 cores (median of 4-5 repeats; range) | B: serial, gpuAMG | **A/B, p solve** | whole iteration A / B | A/B |
|---|---:|---:|---:|---:|---:|
| 64³ | 13.4 ms (11.4 to 14.1) | 25.0 ms (1 run) | **0.54** | 52 / 197 ms | 0.26 |
| 100³ | 69.5 ms (65.1 to 77.3) | 60.0 ms (4 runs: 59.4 to 61.8) | **1.16** | 222 / 714 ms | 0.31 |
| 128³ | 129 ms (120 to 161) | 146.5 ms (1 run) | **0.88** | 443 / 1528 ms | 0.29 |

How the A numbers were chosen. The first pass gave ratios of 0.59, **2.86** and 1.61. Its 100³ A run
was marked DISTURBED and had one solve of 2.2 s; the 128³ one had a solve of 3.2 s (an MPI rank
descheduled). A repeat of the 100³ pair gave 1.14, so A alone was then repeated 5, 5 and 4 times:
those repeats, none of which stalled, are the A column. All runs of A, in ms:

- 64³: first 14.7; repeats 13.4, 14.1, 13.4, 11.4, 13.9
- 100³: first 169.7, second 70.4; repeats 65.1, 69.5, 69.6, 77.3, 65.6
- 128³: first 236.2; repeats 124.7, 119.5, 160.5, 133.4
- 100³ with GAMG's DIC smoother (one run, one solve of 1.4 s): 114.5, minimum 63.3. No sign that DIC
  is faster than GaussSeidel here.

**Load during the measurement.** A podman container ran throughout, capped at 1 CPU for it (about one
core), plus desktop programs. `gate.py` sampled 1.5 to 3.1 cores of other use on average (6.6 at most).
A needs all 8 performance cores and so suffers more from this than B: on an idle machine the ratio is
more likely lower than higher.

Where B's 60 ms at 100³ go (`GS_DEBUG=1`, `gpuAMGTiming yes`): GPU solve 27 ms (8.4 iterations),
residual check in `gpuAMGSolver.C` 9 ms, the adapter's CPU work 3 ms, and the rest, about 20 ms, mostly
serial double-precision work in `gpuAMGSolver.C` before the solve (not timed separately). If all of the
CPU work cost nothing, the ratio would be about 2.5. The hierarchy set-up, about 1 s once per run, falls
in the first iteration and is not in the averages.

### Final residuals, iteration 60 (initial/final)

| | p, A | p, B | Ux, A | Ux, B |
|---|---|---|---|---|
| 64³ | 4.42e-2 / 3.6e-4 | 4.43e-2 / 1.8e-4 | 5.99e-3 / 4.5e-4 | 5.99e-3 / 4.0e-4 |
| 100³ | 3.49e-2 / 1.6e-4 | 3.49e-2 / 1.3e-4 | 3.80e-3 / 2.9e-4 | 3.79e-3 / 2.7e-4 |
| 128³ | 2.76e-2 / 8.2e-5 | 2.76e-2 / 1.7e-4 | 3.35e-3 / 2.6e-4 | 3.34e-3 / 2.5e-4 |

### Field agreement: A against B misses 1e-3

Relative RMS difference after 60 iterations: 64³ p 4.4e-3, U 4.9e-3; 100³ p 2.6e-3, U 2.3e-3;
128³ p 2.3e-3, U 1.8e-3. **"B agrees with A to 1e-3" is not met as written.** The controls
(`gate.py --agree --sizes 64`) put the difference on the number of ranks, not on gpuAMG:

| 64³ | gate tolerances: p / U | p relTol 1e-5, U relTol 1e-8: p / U |
|---|---|---|
| GAMG 8 ranks - gpuAMG | 4.4e-3 / 4.9e-3 | 4.0e-7 / 6.3e-8 |
| GAMG 1 rank - gpuAMG | 8.3e-5 / 3.1e-5 | 1.1e-7 / 5.7e-8 |
| GAMG 8 ranks - GAMG 1 rank | 4.5e-3 / 4.9e-3 | 4.6e-7 / 1.2e-8 |

gpuAMG on 4 ranks (packed path, 24³, tight tolerances) agrees with serial GAMG to p 9.9e-7, U 2.4e-7.
The controls were not run at 100³ and 128³.

### Rerun of the gate on a quieter machine

The container had exited; other programs used 1 to 2 cores. Three passes of
`python3 tests/gate.py --sizes 64,100,128`, p solve in ms, A / B:

| Cells | pass 1 | pass 2 | pass 3 | median A / median B | **ratio** |
|---|---|---|---|---|---:|
| 64³ | 12.5 / 24.4 | 11.4 / 26.9 | 15.6 / 25.0 | 12.5 / 25.0 | **0.50** |
| 100³ | 63.7 / 60.2 | 56.5 / 63.7 | 70.6 / 61.8 | 63.7 / 61.8 | **1.03** |
| 128³ | 113.9 / 141.3 | 156.8 / 146.1 | 107.6 / 148.0 | 113.9 / 146.1 | **0.78** |

Pass 2 has three runs marked DISTURBED (up to 11.5 cores of other use for a moment). Light compile
work of this port ran on the efficiency cores during passes 2 and 3. The result stands: about 1x at
1M cells, below the gate.

## Phase 2, first part: gpuSimpleFoam with the whole iteration on the GPU

The owner decided on 2026-12-26 to build this in spite of the gate ("we need to build that"): the gate
measures a GPU pressure solve inside a serial CPU program, not the solver.

What exists: `cu2metal.py` translates upstream's whole unit (`src/gpuSimpleFoam/*.cuh`, `gpuSimple.cu`);
`adapter/gsAdapter.cpp` narrows the double-precision `gpuSimple.h` to it; `frontend/gpuSimpleFoam`
builds upstream's unmodified front end (no AmgX, no OpenMP, Eigen from Homebrew). `./Allwmake` builds
all of it. No upstream file is changed.

```
$ python3 tools/test_cu2metal.py        ->  Ran 29 tests ... OK
$ build/runtimeTest prelude/gsPrelude.metal   ->  all runtime tests passed
$ build/mslCompile build/all/*.msl      ->  17 of 19 libraries compile
```

Not done:
- `gsBlockAmg.cuh` (coupled solver) and `gsGas.cuh` (reacting gas) do not compile as MSL yet. The steady
  solver uses neither.
- Only steady SIMPLE is in the adapter. The transient, coupled and energy calls return an error.
- Upstream's keep-warm kernel is empty here (it reads NVIDIA's timer in assembly).
- `amgCheck` (WP0.4) was not run again after the translator changes; the gate's run B, which uses the
  same AMG, gave the same iteration counts as before.

### Speed: 3-D lid-driven cavity, laminar, 60 iterations, iterations 11 to 60

`python3 tests/gate.py --sizes 64,100,128 --runs AC`, two passes. A as in the gate (`mpirun -np 8
foamRun -parallel`, GAMG), C = `gpuSimpleFoam`. Whole iteration in ms:

| Cells | A, pass 1 / 2 | C, pass 1 / 2 | **A/C** | p solve A / C, pass 1 |
|---|---|---|---:|---|
| 64³ | 49.4 / 46.8 | 12.6 / 13.2 | **3.9 / 3.5** | 12.8 / 9.6 |
| 100³ | 183.4 / 197.9 | 34.1 / 34.7 | **5.4 / 5.7** | 54.9 / 25.2 |
| 128³ | 422.6 / 460.7 (DISTURBED) | 70.6 / 69.3 | **6.0 / 6.6** | 120.1 / 52.3 |

At 100³ an iteration of C is 34 ms: pressure 25 ms (8 AMG iterations), momentum 8 ms, correction 1 ms.
The two runs do not do the same work per iteration: C solves U with Jacobi sweeps and p with its own AMG
(8 iterations where GAMG takes 4), each to the case's tolerances, as upstream does. Other programs
used 1 to 2.5 cores.

### Agreement with foamRun

Cavity, 64³, 600 iterations (`--sizes 64 --iters 600 --runs AC`; both runs' residuals of U below 1.4e-4,
of p 1.3e-4): relative RMS difference p 1.7e-4, U 3.6e-4. After 60 iterations, far from converged, the
same pair differs by 1e-2: the two take different paths, since their linear solvers differ.

`pitzDailySteady` (12 225 cells), `build/pair.sh`, largest difference relative to the field's range
(upstream's `tests/validate/compare.py`):

| Case | U | p | phi | k | epsilon |
|---|---|---|---|---|---|
| laminar (nu 1e-3), all tolerances 1e-6, 30 iterations | 1.9e-5 | 1.5e-5 | 1.8e-5 | | |
| kEpsilon, k and epsilon `upwind`, tolerances 1e-6, 1 iteration | 2.6e-5 | 7.1e-6 | 4.0e-5 | 2.6e-5 | 2.5e-5 |
| the same, 30 iterations | 8.6e-3 | 1.2e-2 | 3.1e-3 | 2.3e-2 | 1.1e-2 |
| kEpsilon as shipped (`limitedLinear`), tolerances 1e-6, 1 iteration | 3.4e-5 | 2.1e-5 | 4.8e-5 | 3.5e-1 | 1.1e-1 |
| as shipped, case tolerances, 400 iterations | 6.0e-3 | 1.1e-3 | 8.1e-4 | 2.7e-3 | 2.2e-3 |
| as shipped, case tolerances, 2000 iterations | 1.7e-2 | 3.3e-2 | 1.1e-3 | 8.0e-3 | 2.4e-2 |

As shipped, with its `residualControl`, the case converges in 328 iterations (foamRun: 285).

What the table shows:
- The flow and turbulence kernels are translated correctly: one iteration agrees to single precision.
- With `limitedLinear`, k differs after the first iteration. k and epsilon start uniform, so the
  limiter's ratio is rounding noise over zero and its sign picks upwind or linear. Upstream reproduces
  OpenFOAM's rounding in double to get the same picks; single precision cannot.
- kEpsilon on this case amplifies small differences: 3e-5 after one iteration becomes 1e-2 after 30.
  (Upstream's README shows the same growth in double: 1e-16 to 1e-12.)
- Past about 500 iterations the GPU run stops settling (its p residual stays near 1e-2 where foamRun's
  stays near 1e-3). Diagnosed below; not fixed.

### The long kEpsilon run on pitzDailySteady: diagnosis

`build/long.sh NAME 2000 gpu|cpu` (the case without `residualControl`), fields written every iteration
around the event.

1. Cells 572 to 582 on the lower wall have y+ at the wall function's switch (yPlusLam). Each flips
   between the two branches of `epsilonWallFunction` from one iteration to the next: epsilon 8.8, then
   42. **foamRun does the same** (cell 576, iterations 538 to 545: 8.6 8.7 42.4 8.7 8.7 41.0 8.6 8.8).
   This is OpenFOAM's wall function on this mesh.
2. Cell 4861, beside wall cell 4860 at the step corner, follows with a period-2 oscillation of epsilon.
   In foamRun it stays small: 11.1 to 11.3 at iteration 545, 11.0 to 11.3 at iteration 6000, p residual
   7e-4 throughout.
3. On the GPU it grows: 4.6, 20.6, ..., 0.47, 33.5, then 4.7e-4, which is epsilon's lower bound
   (nut = nutMaxCoeff nu). From then on the cell alternates between the bound, with nut 0.5 to 0.8, and
   epsilon near 30. The epsilon residual jumps from 3e-5 to 5e-3 on every other iteration.
4. GPU runs differ from run to run. The escape came at iteration 492 to about 650 in four runs with
   the case's tolerances. With `tolerance 1e-08` for U, k and epsilon (7 Jacobi sweeps a solve in place
   of 2 or 3) it came in 1 run of 5, at iteration 1780; with `1e-07` in 2 of 3. Runs that had not escaped
   by 2000 matched foamRun: max nut 5.13e-3, p residual 8.7e-4 against 7.8e-4.

Reading (not proven): the small cycle is marginally stable and the GPU run has more noise per
iteration than foamRun, from single-precision rounding and from residual sums whose order of addition
varies and now and then changes a Jacobi sweep count. The two sources were not separated. Nothing in
`metal/` was found to cause it, and the solver logic is upstream's. Whether upstream's double-precision
build on an NVIDIA card does the same is not known. With the tutorial's `residualControl` the run ends
at 328 iterations, before the escape.

### Single precision: what it costs

- The pressure solve stops at a final residual of 5e-5 to 1.4e-4 when asked for 1e-6. The case's
  tolerance is then not met; nothing was loosened.
- OpenFOAM's `small` and `great` numbers in the controls are clamped into the range of a float
  (`gsaNarrow` in `gsAdapter.cpp`).

## What sections 2 and 3 of the plan got wrong

- `tests/bench/bench.py` does not generate a cavity (its cases are pitzDaily, windAroundBuildings,
  hotRoom and damBreak). `tests/gate.py` writes one: unit cube, Re 1000, SIMPLE, p/U relaxation
  0.3/0.7.
- Missing from the plan: OpenFOAM traps floating-point exceptions, and Apple's driver divides by
  zero inside `MTLCreateSystemDefaultDevice`, so `foamRun` crashed on the first Metal call. The
  adapter masks the traps during each call. Every future API entry point needs the same.
- MSL allows `threadgroup` variables only in a kernel itself, so a kernel body cannot become an
  inline function with a context struct. Bodies are emitted straight into the kernel.
- Argument buffers per command buffer are not needed: `setBytes` takes up to 4 KB.
- `T *a, *b`: MSL wants `device` once, not per pointer.
- Round trip: 480 µs in the probe, 255 to 373 µs here (both on a loaded machine).
- `ExecutionTime` in OpenFOAM's log is CPU time and misses GPU waits; the gate uses wall clock.
- macOS strips `DYLD_LIBRARY_PATH` through `/usr/bin/env` and similar, not only shells.
- The GPU clock drops when idle here too: a 1M-cell solve takes about 30% longer after a 100 ms gap.
  `gpuAMGKeepWarm` is accepted and ignored.

### Wind case: tutorials/windAroundBuildingsPorous (185,237 cells, kEpsilon, porous zone)

Copies in `build/wind/{mesh,cpu,gpu}`; the tutorial is untouched. Two changes to the copies:

- `COUPLED` removed from `fvSolution`. As shipped the case selects upstream's coupled p-U solver, and
  the Metal build stops with `gsCoupledInit is not in the Metal build yet (steady SIMPLE only)`.
  Both runs therefore use SIMPLE.
- `surfaceFeatures` run with `FOAM_SIGFPE` unset: macfoam's own `surfaceFeatures::calcFeatPoints`
  raises a floating-point trap on this surface. Not related to the port.

3000 iterations, `gpuSimpleFoam` against `mpirun -np 8 foamRun -parallel` (scotch):

```
                         foamRun, 8 cores    gpuSimpleFoam
clock time, 3000 its     318 s               32.1 s          -> 9.9x
per iteration            106 ms              10.7 ms  (pressure 6.0, turbulence 3.0, momentum 2.0, correction 0.5)
p initial residual,
  mean of its 2001-3000  3.46e-2             3.54e-2
max nut                  1.5                 1.5
```

Neither run settles: with SIMPLE this case holds a p residual of 3.5e-2 on the CPU and on the GPU
alike, so `residualControl` (1e-5) is never reached and fields at one iteration are a snapshot. Both
runs were continued to 3100 to measure that movement (rms difference / field range):

```
           cpu 3000 vs 3100   gpu 3000 vs 3100   cpu 3100 vs gpu 3100
p          6.1e-3             2.5e-3             5.7e-3
U          9.5e-3             6.7e-3             1.0e-2
k          8.6e-3             6.8e-3             9.5e-3
epsilon    1.9e-3             1.6e-3             2.1e-3
nut        3.0e-2             2.3e-2             3.5e-2
```

The GPU run differs from foamRun by as much as foamRun differs from itself 100 iterations later. No
sign of the pitzDaily escape: residual level and max nut match foamRun's to the end. The timing was
taken once, with other programs running on the machine. Not checked: a converged comparison (needs
the coupled solver or a case that settles under SIMPLE), and the atmospheric boundary-layer wall
functions, which this tutorial does not use.

### The benchmark of dhanninacs/foamWin issue 34 on the Mac (fastest path only)

OpenFOAM 14's own `incompressibleFluid/windAroundBuildings` (verbatim `totalPressure` outlet), the
185,237-cell mesh of `build/wind/mesh` (same dictionaries and geometry), `endTime 400`,
`writeInterval 400`, no `functions`, no `residualControl`. Case in `build/wind/bench`. Only
`gpuSimpleFoam` with gpuAMG was run, on an M2 Max (8 performance cores, 64 GB).

```
eight runs, LoopTime for 400 iterations (s):  4.73 4.30 5.62 | 5.15 4.71 5.10 11.60 5.03
  -> best 4.30, median 5.07; steady (iterations 11-400) 11.1 to 12.1 ms/iter, mean p iterations 4.2
per iteration: pressure 6.3 ms, turbulence 2.6 ms, momentum 1.8 ms, correction 0.5 ms
issue 34: RTX 4070, win.21, fixedValue outlet: 4.45 s, 8.82 ms/iter, mean p iterations 4.2
          RTX 4000 Ada, win.22, totalPressure: 3.47 s
```

Those eight runs were on a busy machine (load average 5 to 6.5, Spotlight indexing, one run took
11.6 s). Rerun after the indexing ended, nothing else of this session running:

```
five runs, LoopTime for 400 iterations (s):  4.61 4.61 4.58 4.61 4.55   -> median 4.61
steady (iterations 11-400): 10.85 to 11.00 ms/iter
per iteration: pressure 5.7 ms, turbulence 2.7 ms, momentum 1.8 ms, correction 0.6 ms
```

(A first rerun, 7.6 to 8.6 s, shared the GPU with the coupled run below and is discarded.) The numbers are LoopTime (clock); `ExecutionTime` is CPU time and reads 1.1 to 1.7 s
here because the work is on the GPU. The issue's `ExecTime` is not the same quantity. VRAM was not
measured. Single precision on the Mac against double on the RTX cards.

### Coupled p-U solver (COUPLED in fvSolution) on Metal

- Translator: a namespace qualifier in shader code is dropped (MSL output is flat), which was all
  `gsBlockAmg.cuh.msl` needed (`gsamg::blockAdd`). Translator tests: 30, OK.
- Adapter: `gsCoupledInit`, `gsCoupledAssemble`, `gsCoupledSolve` pass through, with generated
  converters for `gsCoupledControls` and `gsCoupledReport`.
- Upstream repeats a failed gpuAMG block solve with AmgX. This build has none, so the adapter stops
  with the iterations, the ratio reached and the relTol asked.

`tutorials/windAroundBuildingsPorous` as shipped (`pseudoCo 50`, 1500 outer iterations), `build/wind/cgpu`:

```
runs to the end, every block solve by gpuAMG (34 to 37 iterations, final residual 1e-6)
residuals at outer iteration 1500: Ux 4.7e-2, p 3.9e-2 -> "COUPLED did NOT converge within 1500"
clock 348 s, 232 ms per outer iteration (the last minute shared the GPU with a benchmark run)
```

Upstream's README (Performance) says the same of this case: the building wakes never settle, every
solver stops at Ux 2.5e-3 and p 3e-2, and coupled with `pseudoCo 50` does not reach that plateau in
1500 iterations. So the earlier guess here that SIMPLE was why the wind case did not converge was
wrong: no solver converges it. There is no CPU reference for the coupled algorithm on this machine
(coupledSimpleFoam is not installed).

pitzDailySteady with a `COUPLED` dictionary (`pseudoCo 10`), `build/cases/cpl`:

- **Single-precision limit:** with the default `relTol 1e-6` the second block solve reaches
  |r|/|r0| = 2.2e-6 in 35 iterations, counts as failed, and the run stops with the message above.
  Nothing was loosened in the port. With `relTol 1e-5` set in the case, it runs.
- With `relTol 1e-5`: residuals fall to Ux 2.9e-5, k 4.6e-5, p 3.5e-4 at outer iteration 300, then
  rise again from about iteration 400 (p up to 4e-2), the instability diagnosed above for SIMPLE.
  1000 outer iterations, 36 s.
- Fields at outer iteration 300 against foamRun's converged SIMPLE result (rms difference / range):
  p 4.7e-3, U 8.7e-4, k 3.7e-3, epsilon 4.4e-4, nut 4.0e-3. Not a tight check: the coupled run was
  not converged in p.

Not checked: a coupled case that converges fully, block AmgX options, the conjugate (`mappedWall`)
and energy parts of coupled mode (`gsEnergy*` still return "not in the Metal build").

### Coupled solver on a case that converges: laminar lid-driven cavity

Reference: foamRun SIMPLE run to 2500 iterations (final residuals Ux 8e-8, p 7e-7 at 64^3).
Coupled on the GPU: `COUPLED { relTol 1e-4; residualControl { U 1e-5; p 5e-5; } }`.
Cases in `build/gateConv/{32,64}-{A,K}`.

```
                 coupled outer iterations   rms difference to foamRun SIMPLE (p gauge-free, U)
32^3             153, converged             p 2.95e-2   U 1.06e-2
64^3             123, converged, 15 s       p 1.45e-2   U 3.37e-3
```

- The difference halves in p and falls threefold in U when the mesh is doubled. That is what two
  different discretisations of the same problem do (coupledSimpleFoam's Rhie-Chow coefficient is not
  SIMPLE's), and not what a porting error does. It is evidence, not proof: the reference upstream
  used, coupledSimpleFoam on the CPU, is not installed here, so the 1e-13 agreement of upstream's
  README could not be repeated.
- **Linear tolerance in single precision.** At 64^3 the coupled run stops with the fallback error
  at outer iteration 2 with the default `relTol 1e-6` (reached 1.04e-6), and at outer iteration 104
  to 107 with `relTol 1e-5` (reached 1.06e-5 to 1.17e-5 after 70 iterations), when the outer
  residuals were already Ux 4e-6, p 2e-5. As the outer iteration converges, the start residual of
  each block solve nears the single-precision floor and no relative reduction is left. Only
  `relTol 1e-4`, set in the case, ran to the end. Nothing was loosened in the port; a coupled case
  as upstream ships it can therefore stop on Metal where it converges on CUDA.

### Double precision on Metal: probe of double-float arithmetic

Metal has no 64-bit float (MTLDataType lists half, bfloat, float and 64-bit integers). A value can
be held as an unevaluated sum of two floats (about 48 significand bits). `tests/ddProbe.cpp` computes
the residual of a 4M-row tridiagonal system whose true residual is 5e-11 of the terms that cancel:

```
$ build/ddProbe prelude/gsPrelude.metal
true residual / scale of the terms: 5.0e-11
float        : error / scale 1.6e-07, 0.120 ms per residual of 4000000 rows
double-float : error / scale 9.8e-15, 0.266 ms (2.2x float)
ok    double-float resolves a residual that float cannot
```

So the extra digits survive the Metal compiler (safe math mode, `fma`) on this GPU, at 2.2 to 2.3
times the time of the float kernel. The absolute times look too short for the memory moved and
were not explained; the ratio was the same in three runs. Nothing in the solver uses this yet.

### Coupled solver against coupledSimpleFoam on the CPU (the exact reference)

coupledSimpleFoam cloned into `build/ref/coupledSimpleFoam` (ignored by git) and built from its
unmodified sources with `build/ref/csf/Make` (Eigen only; no PETSc, AmgX or OpenMP). 16^3 laminar
cavity, the same case file for both: `COUPLED { nOuterIterations 300; relTol 1e-4;
residualControl { U 1e-5; p 5e-5; } pseudoTransient yes; pseudoCo 10; }`. The mesh is small because
the reference's direct solver (SparseLU) takes 1.8 s per outer iteration at 16^3 and 190 s at 32^3.

```
                               outer iterations   Ux residual at 2 / 50 / 100 / 150 / 200
gpuSimpleFoam, Metal           216                0.3124818  4.54198e-3  3.96298e-4  3.27246e-5  2.551e-6
coupledSimpleFoam 44604f1      215                0.3124818  4.54203e-3  3.96265e-4  3.27207e-5  2.526e-6

converged fields, GPU against coupledSimpleFoam 44604f1:
p   rms difference / rms field 1.7e-6, largest difference / range 8.2e-7
U   rms difference / rms field 4.0e-6, largest difference / range 2.4e-6
```

- The fields agree at the level single precision allows, and the momentum residual history agrees
  to five or six digits. The coupled port is correct on this case.
- The **p residual printed** differs by 3 to 20% all the way (0.532 against 0.519 at iteration 2,
  5.05e-6 against 4.16e-6 at 200) while the fields agree. Not explained; it moves the stopping
  iteration by one.
- Two references that did not fit, kept here so they are not tried again:
  coupledSimpleFoam leaves `pseudoTransient` off by default and gpuSimpleFoam turns it on, and
  without it the reference does not converge on this case (residuals near 0.1 for 300 iterations).
  Commit 5a47b49, which upstream's README names, still has the pseudo-time term in the Rhie-Chow
  coefficient, so its converged answer differs (p 1.5e-2, U 8e-3, 229 iterations); gpuSimpleFoam
  follows the later form (commit 0ead6b7).
- The earlier comparison with foamRun SIMPLE (1.45e-2 in p at 64^3) is therefore the difference
  between the two algorithms, as its halving with the mesh suggested.

Not checked: a turbulent or porous coupled case against the reference, and meshes above 16^3.

## 48-bit deterministic reductions, mixed-precision Krylov, DivDevTau and stagnation stop

Four changes in `metal/` (upstream untouched; `python3 tools/test_cu2metal.py` -> 32 tests OK,
`build/runtimeTest prelude/gsPrelude.metal` -> all pass, 18 of 19 MSL libraries compile):

1. **Deterministic two-stage 48-bit `gsdd` block reductions (`gsPrelude.metal`, `gsMetal.mm`,
   `cu2metal.py`).** MSL 3.2 has no 64-bit atomics, so reducing kernels (`blockAdd`, `blockAdd2`,
   `blockAddN`, `warpAddN`) write per-block `(hi, lo)` partial sums into a persistent shared
   `GsmRedBuf` bound at `[[buffer(1)]]`, and `gsmLaunch` appends a 1-block `gsmReduceFinish`
   dispatch that sums blocks `0 .. grid-1` in index order in `gsdd`. `runtimeTest` checks a
   cancelled 1M-element sum (`rel err 0.000000`, 0 leaked bytes).
2. **48-bit `gsdd` outer Krylov wrappers (`gsMetal.mm`, `cu2metal.py`).** `gsmAmgSolveDD` wraps
   `gsAmg`'s `float` V/K-cycle in a 48-bit preconditioned CG loop; `gsmBamgSolveGcrDD` wraps
   `gsBlockAmg`'s `float` block V/K-cycle in a 48-bit restarted flexible GCR loop (scaling the
   residual vector entering the `float` cycle). `GS_FLOAT_KRYLOV=1` restores the `float` loops.
3. **Cell-product `divDevTau` (`cu2metal.py`, `gsMetal.mm`).** `kUFaces` defaults to
   `wf*nuO*sdO[j] + (1 - wf)*nuN*sdN[j]` (only in builds against such an OpenFOAM since 2026-12-27, see
   "Against the released app"; `GSM_CELL_DIVDEVTAU=1`; `GS_OF14_DIVDEVTAU=1` selects
   stock OpenFOAM 14's `nuf*sd[j]`), matching macfoam's Eddy3D-patched `linearViscousStress.C`
   (OpenFOAM 12 discretisation). On one turbulent step with non-uniform `nut`, `U` `max|diff|/range`
   against macfoam `foamRun` drops 12x from `1.03e-3` to `8.69e-5`.
4. **Jacobi float-floor stagnation stop (`gsPrelude.metal`, `gsAdapter.cpp`, `PLAN.md` 3.4).**
   `jStop` is replaced in the prelude (`GS_NO_JACOBI_STAG=1` disables): once `j >= 6`, `rj < 1e-4`
   and `num` stays within 0.5% across sweeps `j-4`, `j-2` and `j` without exceeding `num0`, the
   iterate is accepted at the 24-bit `float` cancellation floor instead of spinning to `maxIter`,
   and `gsCreate` prints one `[approximated]` line when a linear tolerance is below `FLT_EPSILON`.

Precision boundary (`DF64` / `gsdd` mixed-precision model): `gsdd` is the two-`float` unevaluated
sum (`hi + lo`, ~48-bit significand, single-precision exponent range `~3.4e38`, Knuth `TwoSum` +
`fma` `TwoProd` under `MTLMathModeSafe`). Bulk mesh/matrix data, 3-D stencils, Jacobi sweeps, AMG
V-cycles and persistent inter-iteration fields (`U`, `p`, `phi`, `k`, `epsilon`, `nut`) remain in
32-bit `float` (`double <-> float` at `gsAdapter.cpp` upload/download), while global reductions and
outer CG/GCR Krylov vectors use `gsdd` (`double <-> gsdd` for host Krylov scalars). This keeps
1x-`float` VRAM bandwidth (+5.7% at 1.05M cells) with an outer SIMPLE residual floor near `~1e-7`;
if sub-`1e-7` outer residuals are ever needed (e.g. adjoint or `1e-12` MMS checks), persistent
volume fields and `gsAdapter.cpp` upload/download can be promoted to `gsdd` (`double <-> gsdd`).

### Verification of the previously open precision and stability items

- **`build/amgCheck 64 1.12` (1:1260 graded Poisson):** meets `1e-4` in one pass (`9.50e-5`, vs
  `1.09e-4` with `GS_FLOAT_KRYLOV=1`); one solve asked for `1e-6` reaches a true residual of
  `1.14e-5` (4x tighter than `4.51e-5` in float) in `25.47 ms` vs `24.47 ms` (+4%); two-pass
  correction form reaches `8.03e-9`.
- **Coupled p-U solver at upstream's unmodified default `relTol 1e-6`:**
  - `64^3` laminar cavity (`build/gateConv/64-K-default`, `COUPLED/relTol` override removed):
    converges in 123 outer iterations (`Ux 9.07e-7`, `p 1.43e-5`), where previously it stopped with
    a linear-solve error at outer iteration 2.
  - `pitzDailySteady` coupled (`build/cases/cpl-default`, `COUPLED/relTol` removed): runs all 300
    outer iterations to `End` without error (previously failed at outer iteration 2).
- **`pitzDailySteady` `kEpsilon` 2000-iteration stability (`build/long.sh det1..det5 2000 gpu`, no
  `residualControl`):** 5 of 5 runs stay stable through iteration 2000 (`max nut 5.12e-3 .. 5.13e-3`,
  `min epsilon 0.123 .. 0.125`, matching `foamRun`'s `5.13e-3`), where previously 4 of 4 runs
  escaped at iterations 492 to 650 (`max nut 0.5 .. 0.8`). Two 2000-iteration runs are still not
  bit-identical because `kGalerkin` and `kResRestrict` use scatter `atomic_float` on coarse AMG
  levels.
- **FoamWin issue 34 benchmark rerun (`build/wind/bench`, 185,237 cells, 400 iterations, background
  load ~2 CPU cores):** three runs `LoopTime = 5.83, 5.67, 5.75 s` (steady `13.37 .. 13.84 ms/iter`,
  vs `4.61 s` / `10.9 ms/iter` before two-stage 48-bit reductions and 48-bit CG).

## Eddy3D Outdoor urban wind case (WP3.2, 105,446 cells)

Generated with `E3D build-case` in `build/eddy3d_outdoor/urban_study`: 96-patch cylindrical O-grid
domain (`225 deg` inflow), undulating terrain, 4 buildings (`nutUSpaldingWallFunction`), rough
ground (`nutAtmosphericBoundaryLayerWallFunction`), 2 partitioned ground-roughness patches
(`nutkRoughWallFunction`, `z0 = 0.12` and `0.03`), 2 Darcy-Forchheimer porous tree zones (`Tree_0`
34 cells, `Tree_1` 132 cells), `realizableKE`, `bounded Gauss linearUpwindV grad(U)`, `limitMag`
(`100 m/s`), `nNonOrthogonalCorrectors 2` (3 pressure solves per SIMPLE iteration), `tolerance 1e-12`
on `U`/`k`/`epsilon`, `potentialFoam` start fields, and a 4,878-point `z = 1.75 m` pedestrian
sampling surface (`pedGridFO`).

### Speed against 8-core macfoam `foamRun` (M2 Max, ~2 cores background CPU load)

`foamRun` timings are solver wall clock (`mpirun -np 8 foamRun -parallel`, scotch), excluding
`decomposePar` and `reconstructPar` (~3 s together).

| Mode | `foamRun`, 8 cores | `gpuSimpleFoam` on Metal | Speedup |
|---|---:|---:|---:|
| 500 iterations, `-noFunctionObjects`, no `residualControl` | 32.70 s (65.40 ms/iter) | 13.20 s `LoopTime`, 13.88 s wall (26.15 ms/iter steady) | **2.48x** (2.36x wall) |
| Converged to `residualControl 1e-4`, `-noFunctionObjects` | 21.00 s (289 iters, 72.65 ms/iter) | 7.57 s `LoopTime`, 8.39 s wall (299 iters, 25.3 ms/iter) | **2.77x** (2.50x wall) |
| Converged to `residualControl 1e-4`, with 4 per-iter CPU `volFieldValue` monitors | 22.21 s (289 iters) | 10.47 s `LoopTime`, 11.88 s wall (299 iters) | **2.12x** (1.87x wall) |

Superseded for the first row by "Runtime speed work" at the end of this file: with less background
load `foamRun` needs `38.1 ms/iter` here, not `65.40`, and the GPU is faster by now.
The two `residualControl` rows were not re-measured.

Steady GPU iteration breakdown (iterations 11 to 500): pressure `19.9 ms` across 3 AMG solves
(`gpuAMG` `17.4 ms`, ~5.8 ms/solve), momentum `3.3 ms` (14–15 Jacobi sweeps at the float floor, vs
`177.7 ms` / 1,000 sweeps without the stagnation stop, where 500 iterations took `44.69 s`),
turbulence `2.1 ms`, correction `0.56 ms`.

### Field and pedestrian-level agreement at iteration 500

3-D volume fields across all 105,446 cells (`tests/validate/compare.py`):

| Field | CPU 8-core vs Metal GPU: `rms/range` | `max\|diff\|/range` | CPU 8-core vs CPU 1-core: `rms/range` | `max\|diff\|/range` |
|---|---:|---:|---:|---:|
| `U` | `8.04e-6` | `2.45e-4` (`4.13e-3 m/s`) | `1.83e-6` | `1.35e-4` (`2.28e-3 m/s`) |
| `p` | `5.73e-6` | `1.12e-4` | `7.30e-7` | `8.88e-5` |
| `k` | `1.14e-4` | `1.35e-2` | `1.02e-4` | `1.30e-2` |
| `epsilon` | `3.51e-5` | `4.63e-3` | `3.08e-5` | `4.37e-3` |
| `nut` | `2.38e-3` | `6.85e-2` | `1.09e-6` | `8.77e-5` |

1.75 m pedestrian wind speed `|U|` (`postProcessing/pedestrianSurface/500/ped175.vtk`, 4,878 points,
range `0 .. 7.713 m/s`):

| Pair | `\|U\|` MAE (m/s) | `\|U\|` RMSE (m/s) | `max \|d\|U\|\|` (m/s) | `max \|d\|U\|\| / span` |
|---|---:|---:|---:|---:|
| CPU 8-core vs Metal GPU | `7.24e-5` | `1.00e-4` | `1.07e-3` | `1.39e-4` |
| CPU 8-core vs CPU 1-core (MPI control) | `1.82e-5` | `4.78e-5` | `1.05e-3` | `1.36e-4` |
| CPU 1-core vs Metal GPU | `6.41e-5` | `8.76e-5` | `4.02e-4` | `5.21e-5` |

### Scaling the Eddy3D Outdoor wind case to 512k and 1.05M cells (WP4.1)

Refining the same urban geometry uniformly (`coreBlockSize = 4.65 m` -> `urban_study_512k`,
`512,451` cells; `coreBlockSize = 3.55 m` -> `urban_study_1m`, `1,049,754` cells, 268 O-grid side
patches, `Tree_0` 926 cells, `Tree_1` 840 cells, `Max non-orthogonality = 59.86 deg`). At `1.05M`
cells, unlimited `Gauss linear` gradients diverge from iteration 28 in 8-core double-precision
`foamRun` and Metal `gpuSimpleFoam` alike; both solvers were run with Eddy3D's standard limited
second-order schemes (`cellLimited Gauss linear 1` on `grad(U|k|epsilon)`,
`Gauss linear limited corrected 0.5` Laplacians, `limited corrected 0.5` `snGrad`) and `p relTol 0.01`;
the 512k case with `nNonOrthogonalCorrectors 2` (3 pressure solves/iter), the 1.05M case as
benchmarked with `nNonOrthogonalCorrectors 1` (2 pressure solves/iter, on the CPU and the GPU alike:
600 `Solving for p` lines in `bench_cpu8_300/log.run`) and relaxation `p 0.6`, `k`/`epsilon 0.7`.

| Mesh (`-noFunctionObjects`, no `residualControl`) | `foamRun`, 8 cores (solve ms/iter) | `gpuSimpleFoam` on Metal (steady ms/iter) | **Steady speedup** | End-to-end wall (incl. CPU decompose/reconstruct) |
|---|---:|---:|---:|---:|
| `105,446` cells (500 iters) | `65.40 ms` (`32.70 s`) | `26.15 ms` (`13.20 s` Loop / `13.88 s` wall) | **2.50x** | `~35.7 s` vs `13.88 s` (**2.57x**) |
| `512,451` cells (100 iters) | `324.33 ms` (`32.43 s` + `1.57 s` decomp) | `70.44 ms` (`7.57 s` Loop / `8.44 s` wall) | **4.60x** | `~35.5 s` vs `8.44 s` (**4.21x**) |
| `1,049,754` cells (300 iters, ASCII write) | `599.93 ms` (`179.98 s` + `7.96 s` decomp + `7.11 s` recon) | `108.90 ms` (`33.46 s` Loop / `37.26 s` wall) | **5.51x** (5.38x Loop) | `195.06 s` vs `37.26 s` (**5.24x**) |

Superseded by "Runtime speed work" at the end of this file (less background load, faster runtime).
The end-to-end column was not re-measured.

- **1.05M steady GPU breakdown (iterations 11 to 300):** pressure `68.54 ms` across 2 AMG solves
  (`gpuAMG` `59.67 ms`, mean `12.1` total CG iterations), momentum `20.91 ms`, turbulence `17.47 ms`,
  correction `1.81 ms`.
- **Cost of 48-bit `gsdd` outer Krylov at 1.05M cells (100-iteration A/B):** `96.24 ms/iter` steady
  with `GS_FLOAT_KRYLOV=1` (`LoopTime = 10.76 s`) vs `101.77 ms/iter` with 48-bit `gsdd`
  (`LoopTime = 11.03 s`) -> **+5.7% overhead**.
- **Residuals and field agreement at `1,049,754` cells (iteration 300):**
  - Initial residuals at iteration 300 match closely: `Ux = 3.24e-5` (CPU-8) vs `3.54e-5` (GPU),
    `Uy = 2.87e-5` vs `2.93e-5`, `Uz = 1.57e-4` vs `1.76e-4`, `p = 2.87e-3` vs `1.88e-3`,
    `k = 7.47e-4` vs `9.84e-4`, `epsilon = 4.08e-5` vs `3.68e-5` (at iteration 600 on GPU,
    `Ux = 2.56e-6`, `k = 7.82e-5`, `epsilon = 2.86e-5`, while `p` plateaus near `1.17e-3` in the
    resolved building wakes).
  - 3-D volume fields (`1,049,754` cells, CPU-8 vs Metal GPU at iteration 300): `p` `rms/range = 4.19e-4`
    (`max/range = 7.44e-3`), `U` `rms/range = 1.37e-3` (`max/range = 4.26e-2`), `k` `rms/range = 1.33e-3`,
    `epsilon` `rms/range = 2.83e-4`, `nut` `rms/range = 6.18e-3`.
  - 1.75 m pedestrian wind speed `|U|` (`19,999` points, range `0 .. 8.063 m/s`):
    `MAE = 1.30e-2 m/s` (`1.61e-3` of span), `RMSE = 3.10e-2 m/s` (`3.85e-3` of span),
    `max |d|U|| = 0.365 m/s` (`4.52e-2` of span).

### Integration notes found during the Eddy3D run

- **Working directory vs `-case` in upstream `gpuSimpleFoam.C`:** `system/fvModels` (`porosityForce`)
  and `system/fvConstraints` (`limitMag`) are opened relative to the process working directory, not
  `-case <dir>`. Running `gpuSimpleFoam` from inside the case directory loads both; invoking
  `gpuSimpleFoam -case <dir>` from outside silently omits them.
- **Eddy3D `0/epsilon` template on OpenFOAM 14:** `SimpleWindAnalysis/0/epsilon` writes
  `#    include "ABLConditions";` (whitespace after `#` and a trailing semicolon), which OpenFOAM 14
  rejects with a fatal IO error on inlet patches; `#include "ABLConditions"` works in both
  `foamRun` and `gpuSimpleFoam`.

## Runtime speed work

Twenty-one steps in `metal/`, none of which changes results: the 48-bit path stays on and the fields stay where they
are. Upstream's files are untouched, but the build patches a copy of them (`tools/kernels.patch`): since step 8 some
kernels, since step 12 also the pressure loop in `gpuSimple.cu`, in what the host waits for and not in what is
computed. Since step 20 the front end has a source file of ours besides upstream's. Checks on `97952b8`: `python3
tools/test_cu2metal.py` -> 36 tests OK, `build/runtimeTest prelude/gsPrelude.metal` -> all pass, `build/amgCheck 64
1.12` -> PASS (also with `GS_REPRODUCIBLE`, `GS_NO_SHORT_COLS` and `GS_FLOAT_KRYLOV`), 18 of 19 MSL libraries compile
(`gsGas` fails as before), and steps 6 to 21 each give the same bits as the build before them (step 5 says how that is
checked; since step 12 over 500 iterations at 105,446 cells, 40 at 512k, 300 at 1.05M and 60 of the laminar cavity of
64^3).

1. **Block reductions (`gsPrelude.metal`, `gsMetal.mm`, `cu2metal.py`).** Before, every thread of a
   reducing kernel ran the SIMD-group shuffle tree in full `gsdd` arithmetic for each value it
   reduced. Now each thread stores its value in threadgroup memory (`gsm_tg[512]`, two halves used in
   turn, so one barrier per reduction is enough) and SIMD group 0 alone sums the block: 8 values per
   lane, then its 32 lanes, with `TwoSum` on the high parts and plain adds on the low parts,
   renormalised once. A kernel launched on a single block applies its sum to the target itself, so
   `gsmLaunch` queues `gsmReduceFinish` only for `grid > 1` (that pass: step 10). `gsmLaunch` refuses a
   reducing kernel whose block is not 256 threads (all 28 of upstream's are launched with `TPB`).
2. **Idle pressure passes (`gsmAmgSolveDD` in `gsMetal.mm`).** Upstream's pressure loop repeats
   `amg->solve` up to 5 times while its own residual is above the target. That residual is evaluated
   in `float`; late in a run it sits above the target at `float`'s noise floor while the residual
   the 48-bit CG evaluates for the same `p` is already below its tolerance. The solve then returned
   "converged" without touching `p`, and the loop asked again. At 105,446 cells over 500 iterations
   (counted with a temporary trace in `gsmAmgSolveDD`, not committed), `3311` of `4874` solver calls
   did nothing, and `2475` of those repeated the call before (same tolerance, residual bit-equal),
   at two readbacks each. A solve with nothing to do now returns
   "not converged", which is that loop's signal to stop (`amgCheck` checks the flag). The other
   `836` are the first idle call of a pressure solve, which is how the solver learns that there is
   nothing to do. At 1.05M cells over 300 iterations `120` of `732` calls were idle (`90` repeats),
   at 512k cells over 100 iterations none.
3. **`GS_METAL_PROF` (`gsMetal.mm`, `gsAdapter.cpp`).** `1`: one `gsmProf` line per SIMPLE iteration
   (cumulative wall time, launches, commits, waits, GPU busy time, host time in waits) and at exit
   the waits by the kernel launched last. `2`: each launch in its own command buffer and the GPU
   time per kernel at exit (for where the time goes, not for how long a run takes). `3`: the same
   per kernel and grid size, which separates the AMG levels. `GS_METAL_PROF_FROM=n` starts the
   tables at iteration `n`.
4. **No waits for phase times (`hook_phase_sync` in `cu2metal.py`, `gsmPhaseTiming`).** Upstream's
   steady iteration ends each phase with `sync()`, only for the times in its `gpuSimple timing`
   line (its transient steps go without). The translator now makes those 6 calls in `gsIterate`
   conditional: by default the iteration does not wait there, so work still queued at the end of a
   phase is counted in the next one, and the solver says so once at start. `GS_PHASE_TIMING=1` (or
   upstream's `GS_DEBUG`) brings the waits and exact phase times back. `sync()` elsewhere is
   untouched. 32 -> 25 waits per iteration at 105,446 cells; `20.4 -> 19.0 ms` there (4 rounds taken
   in turn, `-6 .. -8%` in each) and `58.7 -> 57.5 ms` at 512k cells (`-1.3 .. -2.8%`).
5. **`GS_REPRODUCIBLE=1` (`scatterInOrder` in `gsMetal.mm`): runs that are the same bit for bit.**
   Two normal runs differ because the scalar AMG adds floats with atomics in whatever order the
   GPU runs its threads (`kGalerkin`, `kResRestrict`; this is also why level 2 has 145 or 146
   blocks). In this mode both add the terms of each target in index order, and two runs give
   identical fields and printed residuals (checked at 105,446, 512k and 1.05M cells). It costs about
   10% of speed and is meant for checks: **a change that must not alter results is right if a run
   with it equals a run without it, both with `GS_REPRODUCIBLE=1`.** `build/prof/bits.sh A B` compares
   two runs. Not covered: the block AMG of the coupled solver.
   With it, runs with and without the waits of item 4 are identical on all three meshes. Without
   it, a relabelling test over 15 normal runs per mesh finds a slight shift between the two
   (within the size of the run-to-run scatter): the waits change the timing and so the order of
   the atomic additions, not the arithmetic.
6. **Loops written out (`UNROLL` in `cu2metal.py`, `e4875cb`).** A loop over a cell's faces or an AMG
   row takes two or three loads per entry, each of which needs the one before, and the GPU starts those
   of the next entry only when these are back: most kernels wait for such chains, not for arithmetic.
   The translator writes the loops out for several entries at a time (4, 2, 1 faces; 8, 4, 2, 1 row
   entries), so that the chains overlap; the additions keep their order. A loop with a branch in it
   gains nothing and stays as it is.
7. **Several sums after one barrier (`de01a86`).** A kernel with N sums stores all N values first, and
   SIMD group `g` adds up the sums `g`, `g + 8`, ... after a single barrier. The momentum sweep (9 sums)
   takes `377` instead of `703 us` at 1.05M cells.
8. **Loops without branches (`tools/kernels.patch`, `873d878`).** Six of upstream's kernels now choose
   an address or a sign instead of branching, so that step 6 applies to them, and `kResidual` and
   `kHbyA` go through the faces once instead of two and three times (`414 -> 219` and `1118 -> 373 us`).
   **`Allwmake` stops when upstream changes this code**: redo the hunk as the head of the patch says, or
   take it out, which costs speed only.
9. **16-bit columns in the AMG (`gsmShortCols`, `d3f5d70`).** The kernels over the two finest levels are
   limited by memory bandwidth, and half of what they read per matrix entry was a 32-bit column. A level
   whose columns all lie within 32,767 of their row (15,891 at most at 1.05M cells) gets 16-bit offsets
   once its structure is set up, any other keeps 32 bits. The products with these matrices take 19 to
   28% less time. `GS_NO_SHORT_COLS=1` turns it off.
10. **The finishing pass (`gsmReduceFinish`, `0d6812d`).** SIMD group `g` does the sums `g`, `g + 8`,
    ... and each lane reads the parts of 32 blocks at once: the nine sums of `kJacobiRes3` take `26`
    instead of `69 us`. The runtime compiles the prelude (`build/gsPrelude.inc`) instead of a copy of
    its 48-bit functions.
11. **Sums that follow each other share a barrier (`merge_sums` in `cu2metal.py`, `gsm_blockSums` in the
    prelude, `b1f11dc`)**: `kCoarseDots`, `kK1`, `kK3`, `kDdCgZ`. The 48-bit solvers now also refuse
    more than 16.7 million rows and more than 32 GCR directions, beyond which they lost sums silently.

12. **Fewer waits in the pressure corrector (`a09f60d`).** The host waited five times per solve for values
    that it knew already or needed only later. Upstream's residual now goes to the GPU behind the solve and is
    read with the solver's final check. A pass that would find nothing to do (step 2) is not started: the
    final check is, to the bit, what it would start from. The hierarchy's values and the CG's first residual
    are launched before upstream's residual is read. The continuity error, which is only printed, is read
    after the turbulence equations have waited.
13. **The CG ends with the step that converged (`3130ef3`).** Every solve ended with a V-cycle and a search
    direction that nobody used. Also, the first 4 launches after a wait are committed at once, then 16, then
    64 at a time: the driver starts on a command buffer only at its commit.
14. **All CG batches of a solve go to the GPU at once (`12156b6`).** Their number follows from the reduction
    per batch in the same corrector of the last iteration, right in 98 to 99% of the solves. The GPU itself
    notes when the tolerance is met, and batches after that change nothing (`kDdCgCheck`), so a wrong guess
    costs time and not the result.
15. **Hierarchy and `grad(p)` only when they change (`bcd3882`).** The non-orthogonal correctors of an
    iteration share the matrix: one refresh (`1.5 ms` at 1.05M cells) instead of one per corrector.
16. **16-bit neighbours in the Jacobi sweeps (`a4d6ce5`)**, as in step 9: at 1.05M cells `kJacobiRes3` takes
    `372` instead of `389 us` and `kJacobiRes1` `152` instead of `178`.
17. **The GPU works on while the host reads (`gsmMark`, `gsmReadAtMark`, `0875397`).** A read at a mark waits
    only for what was launched before the mark. Behind the residual that a pressure solve starts from, the
    GPU goes on with the first CG batch, which is dropped if there is nothing to do; behind the residuals it
    ends with, on what follows from the new `p`, which is launched again if the solve goes on.
18. **Copies (`416389a`, `08c2bcc`).** The finest matrix's values are kept once: upstream's `double` and
    `float` copies are equal here (`28 MB` per million cells, no measurable time). The adapter widens the
    fields for the CPU straight from shared memory.
19. **The GPU goes on while the CPU works with the fields (`gsAdapter.cpp`, `c97c743`, `bb5d706`).** The front end
    reads the fields after an iteration if function objects need them, and the GPU waited until these were done.
    The next iteration depends on nothing but the solver's own state. So at the first read the GPU copies all that
    can be read (`42 MB` per million cells, `0.3 ms`) and goes on with the next iteration, which a thread of its own
    launches; every read is answered from the copy. The iteration begun after the last one of a run is thrown
    away. A call that changes the solver's state while an iteration is under way is an error (the steady front end
    makes none).
20. **A faster `volFieldValue` (`frontend/gpuSimpleFoam/fastFieldValue.C`, `d76f166`).** OpenFOAM's copies each
    field three times and compares one cell at a time. The front end brings its own under the same type name for
    minimum, maximum and average over all cells of scalar and vector fields: no copies, eight cells at a time, and
    only the block of 1024 cells with the best value is read again for its cell. `87 -> 20 ms` per iteration for the
    four of the Eddy3D case at 1.05M cells. Anything else, such as other operations or a zone, goes to OpenFOAM's.
21. **Rows sorted by length, and kernels made for how the columns are stored (`97952b8`).** A slice of 32 rows is as
    wide as its longest row, and the kernels read all of it: at 1.05M cells 23% of the entries on the finest level
    were padding. Where most rows are of one length (the finest level of these meshes), `gsmShortCols` now sorts the
    rows of every 256 by it, which leaves 7%. A block still does its own 256 rows, and each value goes to its row's
    place in the sums, so every sum keeps its order. How a level stores its columns (32 or 16 bits, sorted or not) is
    a function constant, `gsmFormat`: `gsmLaunch` reads it from the two lowest bits of the columns' address and takes
    the pipeline made for it. So a kernel does not ask, and holds one copy of its row loop instead of two. The products
    with the finest matrix take 10% less time; setting up a run takes `10 ms` more, once.

GPU time per iteration at 1.05M cells (`GS_METAL_PROF=3`) after steps 4, 6, 7, 8 and 9: `71.5`, `63.7`,
`61`, `57.8`, `54.5 ms`. Steps 10 and 11 save another `0.6` and `1.3 ms` (measured on a busier machine,
old and new in turn).

Milliseconds per iteration before and after steps 12 to 17, runs in turn beside a busy VM. Only the two numbers
in a cell compare: the load of the machine changed from row to row.

| Step | `105,446` cells | `512,451` cells | `1,049,754` cells |
|---|---:|---:|---:|
| 12 | `16.2 -> 13.6` | not timed | not timed |
| 13 | `14.2 -> 13.3` | `45.2 -> 41.1` | `70.7 -> 66.7` |
| 14 | `13.3 -> 11.4` | `39.5 -> 37.4` | `64.6 -> 65.2` |
| 15 | `11.5 -> 10.9` | `36.7 -> 34.6` | `54.4 -> 52.7` |
| 16 | not timed | not timed | `0.55 ms` less in the kernels |
| 17 | `11.0 -> 10.0` | `34.3 -> 33.2` | `49.2 -> 48.1` |

Step 21, on the quiet machine at the top clock: see the next section. At 1.05M cells the sorting brings `1.0` of its
`1.2 ms` and the function constant the rest; at 105,446 all of it comes from the constant.

What the Metal compiler and this GPU taught, for whoever goes on:

- A kernel that moves `330 .. 390 GB/s` (the M2 Max has 400) gains only from reading fewer bytes; all
  others gain from overlapping their loads.
- A loop of 32 steps stays a loop, with its array in memory, unless it says
  `#pragma clang loop unroll(full)`: `67` against `21 us` for the finishing pass.
- An index known only at run time into a thread array of nine `ulong` cost 25% of `kJacobiRes3`; into
  nine `int` it costs nothing. A branch that is rarely taken inside a hot loop cost 4%: two loops instead.
- The smallest launch takes `1.9 us` in a row of others, about half of it the barrier before it. A wait leaves
  the GPU idle for `0.4 .. 0.9 ms` at 1.05M cells: `0.12 .. 0.2` until the host is awake, `0.03 .. 0.3` for its
  work, `0.16 .. 0.35` from the commit to the start on the GPU.
- A question that a kernel asks at run time costs every launch, however small: `if (sorted)` with nothing behind it
  took 1.9% of an iteration at 105,446 cells, more than the sorting gained. As a function constant it is free.
- So does a read that needs the result of another: `0.6 us` per launch. The row table of step 21 is found from the
  thread's index alone for that reason.
- `GS_METAL_PROF=3` adds `4 .. 7 us` to every launch, which hides what small launches really cost: take the busy time of a
  run with `GS_METAL_PROF=1` and spread the difference over the launches. Or compare two builds (`levels.py`).
- Beside the VM the GPU runs into the chip's power limit at 1.05M cells: idle time saved there shows only in
  part (step 14), work saved shows in full.
- The same loop on the CPU takes 1.5 to 3 times longer while the GPU works. More cores do not help: a parallel
  search waits for the last core to be free, and values written by all cores take a single one twice as long to
  read. Reading less does: one pass, no temporary fields.
- OpenFOAM's `lessOp<scalar>` returns a `scalar`, not a `bool`, which keeps a loop from using the vector unit.

### Speed on a quiet machine (2026-12-27)

**At the GPU's top clock**, as with a charger that is strong enough. This is what to optimise for (the owner's decision
of 2026-12-27). `build/prof/full.sh` counts only runs that kept `1398 MHz` from
iteration 11 to the end. Milliseconds per iteration without function objects, median of 4, 3 and 4 runs of each build in
turn; `foamRun` as in the table below:

| Mesh | step 20 | step 21 | Change | Speedup |
|---|---:|---:|---:|---:|
| `105,446` cells, 500 iters | `8.7` (`8.7 .. 8.7`) | `8.6` (`8.1 .. 8.6`) | **-1%** | **4.4x** |
| `512,451` cells, 100 iters | `30.0` (`29.9 .. 30.6`) | `28.9` (`28.6 .. 29.6`) | **-3%** | **8.2x** |
| `1,049,754` cells, 40 iters | `44.7` (`44.7 .. 45.5`) | `43.5` (`43.5 .. 43.6`) | **-3%** | **10.7x** |

Not measured: a long run at the top clock at 1.05M cells, which needs the stronger charger (and a cable for `100 W`).

**As the machine is now**, with its `65 W` charger. `build/prof/quietrun2.sh`, 12:43 to 13:20, the VM below 30% of one
core throughout: the builds of step 2 (`7954f0a`) and of step 20 (`d76f166`) in turn, 4 runs of each, without function
objects (those: next section). Milliseconds per iteration over iterations 11 to the end; `foamRun` on 8 cores is the
fastest of its runs, on 2026-12-26 or here.

| Mesh | step 2 | step 20 | Change | `foamRun` | Speedup |
|---|---:|---:|---:|---:|---:|
| `105,446` cells, 500 iters | `20.6` | `8.8` (`8.5 .. 9.1`) | **-57%** | `38.1` | **4.3x** |
| `512,451` cells, 100 iters | `59.5` | `32.1` (`31.4 .. 33.1`) | **-46%** | `237.4` | **7.4x** |
| `1,049,754` cells, 300 iters, fastest run | `82.1` | `55.7` | **-32%** | `474.9` | **8.5x** |
| `1,049,754` cells, 40 iters | `78.7` | `46.3` (`44.9, 47.7`) | **-41%** | `466` | **10.1x** |

- **The runs over 300 iterations at 1.05M cells scatter**: `82, 86, 99, 127 ms` with step 2's build, `56, 70, 93,
  66` with the last one, with the same work in every iteration: the clock, see below.
- `foamRun` here: `38.4` and `50.6`, `254.7` and `263.8`, `486.7` and `538.2 ms`, up to 1.3 times its runs of
  2026-12-26.
- By steps, from two earlier comparisons beside the VM: steps 4 to 11 `-28%`, `-30%`, `-23%` (4 runs of each
  build), steps 12 to 18 `-40%`, `-22%`, `-11%` (2 runs of each).

**The GPU's clock.** At 1.05M cells a run has the top clock (`1398 MHz`, `45 ms` per iteration) for its first 5 to 6
seconds, about 120 iterations, then `660 .. 1000 MHz` and `51 .. 74 ms`, with the GPU busy all the time (3 runs of 300
iterations on the quiet machine, 2026-12-27). The system's power manager does this: it lowers the GPU's allowance from
`60-69%` to `10-19%` of its maximum, the GPU's controller changes from `PERF` to `PPMTARGET`, and its power falls from
`23` to `13 W`. The Mac then draws `77 W`, `62` of them from the charger and the rest from the battery. **The charger
is a `65 W` one; Apple ships this Mac with `96 W`.** No temperature limit is reached (`72 C`). A stronger charger has
not been tried.

- So compare builds with `full.sh`, which checks the clock. `gpuwhy.c` records the clock and what limits it, without
  root, and `gpuwhy.py` puts that beside the time per iteration.
- The other programs draw from the same `65 W`: beside the VM long runs are slower for this reason too, probably.
- To see what a stronger charger brings (in `build/prof`; `44 ms` per iteration to the end is the most to hope for):
  `(./gpuwhy 1000 40 > logs/mon_why.txt & ./run.sh long LIB=sort4 CASE=c1m ITERS=300; wait); python3 gpuwhy.py logs/long.log`

### Speed after steps 1 and 2 (M2 Max, 2026-12-26)

All runs `-noFunctionObjects`, binary write, with the same settings and start fields on both sides
(`diff` of `system/`, `constant/` and `0/`). Milliseconds per iteration over iterations 11 to the
end: `LoopTime` for the GPU, `ExecutionTime` of rank 0 for `foamRun` (within 1 to 3 s of `ClockTime`
over a run; its last iteration includes the write, at most 0.3% of the mean). "Before" is the
library as it was installed before this work (code of `80f9c81`), run alternately with the new one
in the same session.

| Mesh | `foamRun`, 8 cores: fastest run (all runs) | GPU before | GPU now | Change | Speedup now (before), against the fastest `foamRun` run |
|---|---:|---:|---:|---:|---:|
| `105,446` cells, 500 iters | `38.1 ms` (`38.1, 39.3, 44.4, 57.7`) | `26.6 ms` (`25.9 .. 27.1`, 3 runs) | `20.7 ms` (`20.6 .. 21.0`, 3 runs) | **-22%** | **1.84x** (1.43x) |
| `512,451` cells, 100 iters | `237.4 ms` (`237.4, 273.8, 276.3, 287.2`) | `66.7 ms` (`65.8 .. 67.6`, 3 runs) | `59.0 ms` (`58.4 .. 59.3`, 3 runs) | **-12%** | **4.03x** (3.56x) |
| `1,049,754` cells, 300 iters | `474.9 ms` (`474.9, 483.1`) | `95.4 ms` (`93.4 .. 98.3`, 5 runs) | `82.2 ms` (`78.5 .. 85.2`, 6 runs) | **-14%** | **5.78x** (4.98x) |

- **These numbers replace the speed tables of WP3.2 and WP4.1 above, and two of the three speedups
  are lower than there.** Those tables were taken with about 2 cores of background load, which slows
  the 8-rank `foamRun` far more than the GPU run: at 105,446 cells `foamRun` took `65.40 ms` per
  iteration then and `38.1 .. 57.7 ms` now for the same work (`7.60` and `7.58` GAMG iterations per
  iteration). Against the fastest reference run the 105,446-cell case is at `1.84x`, below the 2x
  mark, and was at `1.43x` before this work; against the slowest reference run of this session it
  is `2.79x`. The GPU side reproduces: `26.15 ms` then, `26.6 ms` now with the same library.
- The machine was in desktop use during the session (load average `2.6 .. 5.7` at the start of a
  series), which is why the reference runs spread as they do. The speedup is quoted against the
  fastest one.
- **By phase, before -> now (ms per iteration, mean of the runs above):**

  | Mesh | momentum | pressure (`gpuAMG`) | turbulence | correction |
  |---|---:|---:|---:|---:|
  | `105,446` | `3.34 -> 2.43` | `20.4 -> 15.8` (`17.9 -> 13.4`) | `2.15 -> 1.89` | `0.57 -> 0.53` |
  | `512,451` | `7.20 -> 5.64` | `52.8 -> 47.5` (`46.9 -> 42.0`) | `5.50 -> 4.74` | `1.02 -> 0.94` |
  | `1,049,754` | `17.5 -> 13.3` | `60.9 -> 54.4` (`53.1 -> 46.9`) | `15.2 -> 12.8` | `1.61 -> 1.50` |

- At 1.05M cells the later iterations cost more than the first hundred (one pair of runs: `74.4`,
  `77.7`, `83.1 ms` over iterations 11-100, 101-200, 201-300; `30.9`, `32.5`, `33.9` Jacobi sweeps
  per iteration), with the old library alike (`88.0`, `93.4`, `98.1 ms`).
- At 105,446 cells `380d4a9` alone gave `25.8 -> 23.0 ms` (3 runs each, an earlier series); the idle
  passes are the rest and grow through the run (one pair of runs: iterations 401-500 take `16.6 ms`
  now and `23.7 ms` with the old library).

### With the case's function objects

Every speed above is with `-noFunctionObjects`. The Eddy3D case has four `volFieldValue` functions (largest `|U|`,
minimum and maximum of `U p k epsilon nut`, averages of `U` and `p`) and `yPlus` in every iteration. They need the
fields on the CPU, where OpenFOAM evaluates them on one core. Until step 18 the GPU waited for that. Milliseconds per
iteration from iteration 11 on, step 18's build and step 20's in turn, 3 runs of each on the quiet machine
(2026-12-27, `quietrun2.sh`), 2 beside the VM (`./fotime.sh 2 final1 fo9`):

| Mesh | quiet, step 18 | quiet, step 20 | Change | beside the VM |
|---|---:|---:|---:|---:|
| `105,446` cells, 200 iters | `15.7` | `9.5, 11.0` | **-35%** | `21.8 -> 10.2` |
| `512,451` cells, 60 iters | `53.0` | `31.7` (`30.8 .. 33.2`) | **-40%** | `72.4 -> 33.9` |
| `1,049,754` cells, 40 iters | `89.0` | `46.2` (`45.9 .. 46.6`) | **-48%** | `128.2 -> 58.9` |

- **One of the 3 runs at 105,446 cells, left out of the table, stalled** (`57.7 ms` per iteration): 20 iterations in a
  row took `0.2 .. 2.4 s` each, with `7 .. 17 ms` of CPU time in them and the GPU mostly idle. The cause is not
  known. It did not come back in 4 runs of 1500 iterations with function objects, with a report of every wait above
  `100 ms`. The one such wait seen was in `runtimeTest`, which has no threads: `175 ms` for a launch of `1 ms`, which
  the GPU started `100 ms` late. So nothing points at the threads of step 19, and nothing clears them for certain.
- **On the quiet machine the function objects cost next to nothing**: at 1.05M cells `47.1 ms` with them and `46.3`
  without (2 runs of each in turn). The CPU's part is done before the GPU's next iteration is.
- **`foamRun` with them** at 1.05M cells: `493.5` and `509.0 ms` over 40 iterations, `509.2` over 300. The GPU takes
  `46.2` and `53.7`: **10.7x and 9.5x**.

- **Beside the VM the CPU's part and the GPU's next iteration take about as long as each other.** At 1.05M cells,
  in ms per iteration, from two runs with timers (`65` per iteration): `8` to widen the fields, `18` for the front
  end's loops over them and the boundary conditions, `33` for the function objects (`volFieldValue` `20`), in all
  `59`; the iteration that runs meanwhile takes `62`, of which the GPU works `48`. In a third run everything on the CPU
  took 1.7 times as long, and the iteration `100`: beside the VM such runs happen (2 of 6 with timers, none of 18
  others).
- **Same results.** With `GS_REPRODUCIBLE=1` the fields, the log (but for times) and the files of the function objects
  are those of step 18's build, byte for byte: at 105,446 cells over 500 iterations, at 512k over 40, at 1.05M over
  150, and in `ends.py`'s ten short runs: every operation of `volFieldValue` at 17 digits, a run that converges, one that writes in
  between, one without an iteration, a laminar one, one with the coupled solver (only how it ends: that solver does
  not repeat its digits), and runs ended by `stopAtFile`, `stopAt writeNow`, a lower `endTime` and a fatal error while
  the next iteration is under way. Without function objects: the bits of the four reference runs.
- **`yPlus` brings the fields back in every iteration whatever its `writeControl` or `executeControl`
  says**: `functionObjectReads()` in upstream's front end counts it as one that always reads them.
- Running the function objects less often does not touch the solution: every 10th iteration and none at all give the
  same bits. Before steps 19 and 20 that took a run at 1.05M cells from `175` to `100 ms`; now there is much less to gain.
- They also cost `11 s` once, at the start: `inflowProfile`, a sample along a line, builds a search tree
  over all cells on one core (`meshSearch`).
- Beside the VM `foamRun` with them took `1.9` and `2.1 s` per iteration, 5 to 24% more than without.

### Where the time goes now

`GS_METAL_PROF=1` with step 21's build (in brackets step 11's, `b1f11dc`, beside the VM), per iteration over iterations
11 to the end, without function objects:

| Mesh | wall | launches | waits | GPU busy | GPU idle |
|---|---:|---:|---:|---:|---:|
| `105,446` cells, 500 iters | `8.6 ms` | `956` (`1116`) | `9.5` (`27`) | `7.2 ms` (84%) | `1.4 ms` (`7.1`) |
| `512,451` cells, 100 iters | `28.9 ms` | `2229` (`2551`) | `9` (`25`) | `28.2 ms` (98%) | `0.7 ms` (`9.0`) |
| `1,049,754` cells, 40 iters | `44.0 ms` | `1478` (`1723`) | `7.1` (`18`) | `42.8 ms` (97%) | `1.2 ms` (`10.7`) |

- The waits of an iteration at 1.05M cells: one after the momentum sweeps, one each for `epsilon` and `k`, and
  two for each of the two pressure solves (the residual it starts from, and all it ends with). During the last
  four the GPU works on (step 17).
- GPU time at 1.05M cells by the size of the launch (`GS_METAL_PROF=3`, iterations 11 to 40, less the `4.2 us` per
  launch that it added there): 2000 blocks and more (kernels over cells, faces or matrix entries) `30.1 ms`; 500 to 1999
  blocks (AMG level 1) `5.3`; 100 to 499 (level 2) `2.7`; 2 to 99 (level 3) `1.1`; single blocks (coarsest level,
  finishing passes) `3.6`.
- The largest now: `kResRestrict` `5.0 ms` (on the finest level 12.5 launches of `166 us`), `kJac` `4.7` (the same there),
  `kJacobiRes3` `4.0` (11.4 of `349`), `kDdCgAp` `2.1`, the finishing passes `2.1` (204 of `10`), `kJacobiRes1` `1.7`,
  `kDdCgUpdate` `1.2`, `kCoarseDots` `1.2`, `kK1` and `kK3` `1.1` each. The gradients and their limiters `3.9` in all.

### Results are unchanged

Steps 6 to 21: identical bits in all fields and all printed residuals, see step 5. The comparisons below
were made for steps 1 and 2, before `GS_REPRODUCIBLE=1` existed.

Two runs of the same library are not bit-identical (scatter `atomic_float` on coarse AMG levels,
and the coarse grids differ in size from run to run, 145 or 146 blocks at level 2), so "unchanged"
means: the new runs differ from the old ones no more than the old ones differ from each other.

- **The sums themselves.** `build/prof/redCmp.cpp` (scratch, not committed) runs the same data
  through the old and the new reduction code: 4 data sets (residual-like, 12 decades wide,
  cancelling, flux-like) at 5 sizes (`1,049,754` values in 4101 blocks down to `200` in 1 block),
  through a one-value and a three-value kernel, 80 sums in all. The `float` result is bit-identical
  in 80 of 80. The rest of the 48-bit total (read by a second launch into a target preset to minus
  the first result) differs in 26 of them; against the exact sum it is within `6.8e-15` of `sum |x|`
  with the old code and within `3.8e-15` with the new.
- **Fields against the old library** (`build/prof/fields.py`, binary fields, `rms/range`): at
  105,446 cells and iteration 500 the worst pair among three old runs against the worst pair of a
  new and an old run is `U` `1.37e-6` / `1.23e-6`, `p` `5.9e-7` / `5.7e-7`, `k` `1.06e-4` /
  `1.08e-4`, `epsilon` `3.4e-5` / `3.6e-5`, `nut` `1.28e-6` / `1.19e-6`, `phi` `1.14e-8` /
  `1.14e-8`. At 1.05M cells and iteration 300: `U` `1.49e-4` / `1.21e-4`, `p` `4.3e-5` / `4.0e-5`,
  `k` `3.40e-4` / `3.39e-4`, `epsilon` `1.71e-4` / `1.79e-4`, `nut` `4.8e-5` / `4.0e-5`, `phi`
  `2.8e-5` / `2.0e-5`. At 512k cells and iteration 100 the worst new-old pair is above the worst
  old-old pair for `p` (`1.6e-7` against `9.8e-8`) and `epsilon` (`2.8e-7` against `1.6e-7`) and
  within 1.3x of it for the other fields. One of the three new runs is that far from everything,
  the other new runs included: for `p` the pairs range over `4.3e-8 .. 9.8e-8` (old-old),
  `2.7e-8 .. 1.2e-7` (new-new) and `7.0e-9 .. 1.6e-7` (new-old).
- **Fields against 8-core `foamRun`** (`rms/range`, old library / new library, worst of three runs
  each): at 105,446 cells and iteration 500 `U` `8.02e-6` / `8.02e-6`, `p` `5.77e-6` / `5.76e-6`,
  `k` `1.04e-4` / `1.09e-4`, `epsilon` `3.2e-5` / `3.6e-5`, `nut` `2.38e-3` / `2.38e-3`; at 1.05M
  cells and iteration 300 `U` `1.38e-3` / `1.36e-3`, `p` `4.18e-4` / `4.20e-4`, `k` `1.32e-3` /
  `1.32e-3`, `epsilon` `2.64e-4` / `2.75e-4`, `nut` `6.18e-3` / `6.18e-3`. This is the agreement
  the tables above record.
- **Two iterations at 1.05M cells with tight linear tolerances** (`p` `1e-12` / `relTol 1e-8`, six
  runs with each library, done for `380d4a9`): runs of the two libraries agree as closely as runs
  of one (`U` largest difference `3.3e-6` of range against `2.7e-6`, `rms` `6.5e-9` against
  `6.2e-9`). With both libraries some runs (2 of 6 old, 3 of 6 new) differ by `2e-4 .. 3.5e-4` in
  one cluster of six cells at the highest velocities.
- **Pressure iteration counts.** In 20 runs of 15 iterations at 1.05M cells with each library the
  same four sequences of counts occur (`10/6/3/1` runs with the old library, `9/4/2/5` with the
  new). The initial residuals at iteration 300 of the new runs lie within the spread of the old
  ones: `p` `1.83e-3 .. 1.89e-3` over 11 old runs and `1.87e-3 .. 1.89e-3` over 7 new ones (median
  `1.87e-3` both), `Ux` `3.52e-5 .. 3.59e-5` and `3.53e-5 .. 3.58e-5`.
- **Coupled p-U solver** (same reductions; `build/gateConv/64-K-default` in a scratch copy): converges
  in 123 outer iterations with both libraries (2 runs each), `Ux 9.06e-7`, `p 1.43e-5`.

### Tried and dropped

- **The last block to finish does the final sum** (`build/prof/last-block.diff`, same bits): saves the
  220 finishing launches of an iteration (`3.2 ms`), but every kernel with sums gets slower, in all
  `61.7 -> 66.0 ms`. The kernels wait for the shared counter; without the fences it is still `65.3 ms`.
- **One launch for several small AMG levels** (`build/prof/fused-launch.diff`): no gain.
- **The two sweeps and the residual before a restriction in one launch** (`build/prof/merged-launches.diff`, `lib/down1`
  and `lib/down2`; same bits): 1478 -> 1111 launches, but 2 to 3% slower on all three meshes, because every matrix entry
  then looks up two to four values instead of one. Only on the levels where the profile showed a gain: `0.0 .. 0.3%`.
- **Sorting the rows on every AMG level** (step 21): `43.8 ms` instead of `43.4` at 1.05M cells, `8.65` instead of `8.63` at
  105,446. On the coarse levels rows of many lengths lie side by side, and sorting takes neighbours with neighbouring
  columns apart. **8-bit columns**: on the finest level half of the groups of 32 entries would fit, on the next one 13%
  (counted before the rows were sorted; not built).
- **The coarse levels on the CPU**: a round trip costs more than the levels.
- **Other AMG settings** (levels with a K-cycle, sweeps, relaxation, passes and size of the
  aggregation): none beats upstream's defaults. **Renumbering the cells**: the mesh is in
  Cuthill-McKee order already.
- **Loops without branches in `kPCells`, `kSFix`, `kLimitGradSca` and `kLimitGradVec`**: the first two take 4 and
  7% less time, `kLimitGradVec` 20% more, in all no gain.
- **`kJacobiRes3` with one vector load per neighbour, or without the product in the sweep that only copies**: no
  gain.
- **Waiting on a shared event** instead of `waitUntilCompleted`: 3 to 6% at 105,446 cells, polling it 6 to 10%
  but with a core kept busy; nothing at 512k and 1.05M. That was before step 17.
- **A higher scheduling class for the solver's thread** (it has the highest normal one; also real time), and
  **a residency set** instead of declaring the memory per command buffer: no difference.
- **A concurrent encoder with barriers only where a launch needs an earlier one**: most of the 1,470 launches
  form one chain, so at about `1 us` per barrier there is at most `0.3 ms` in it. Not built.

### What was left after step 21

Step 22 below covers part of items 4, 5 and 7.

In order of what it brings at 1.05M cells:

1. **The CPU's part with function objects** (see above) only counts while other programs keep the CPU busy: on the
   quiet machine it hides behind the GPU's. The front end's `unpack()` calls `boundaryFieldRef()` twice for every
   boundary face and copies `U`, `p`, `k`, `epsilon` and `nut` through arrays of its own: a patch of upstream's
   front end, or a hint to upstream. Minimum and maximum of a field could come from one pass.
2. **A check of the CG after every iteration instead of every second** (`batch = 1` in `gsAmg.cuh`; since step 14
   it costs no wait): `49.1 -> 47.4 ms`, `34.4 -> 33.9` at 512k, `10.8 -> 10.7` at 105,446 cells. It stops the
   solves earlier, so `p` and its iteration counts change within the tolerance: the owner's decision.
3. **Step 17 for the momentum and `epsilon` sweeps too** (`build/prof/behind-sweeps.diff`, `lib/behind`; built, same
   bits): on the quiet machine about 1% on all three meshes (5 runs of each in turn, those with a lowered clock left
   out), for 90 more lines in the patch.
4. **Gradient and limiter in one launch** (`kGradSca` + `kLimitGradSca`, `kGradVec` + `kLimitGradVec`), and `k` and
   `epsilon` together: they read the same faces twice to four times. Estimated `1 .. 1.5 ms`, same bits. Mind the
   merged sweeps under "Tried and dropped": more values per face can cost more than the launch saved.
5. **`rowSum` in `kJacobiRes3` and `kJacobiRes1`** formed in the loop over the faces instead of read: about `0.5 ms`.
6. **The finishing passes** (`2 ms`, 204 launches): the next kernel could add up the parts itself.
7. `kToFloat` reads a map of `29 MB` (`sm`) that follows from the slices, about `0.1 ms`; a single sum on all 8
   SIMD groups in the finishing pass of a large launch, a few `0.1 ms`.
8. Outside "same results", so the owner's decision: half-precision matrix values inside the V-cycle (the
   48-bit CG around it corrects the error); the case's `p relTol 0.01` and `consistent no`.

To check a change (`build/prof/` is not in git; it holds the cases, the reference runs `r105_500`, `r512_1`, `r1m_300`
and `cav_nsums`, and every library measured here in `lib/`, `b1f11dc` as `nsums`, `08c2bcc` as `final1`, `d76f166` as
`fo9` and `97952b8` as `sort4`). A change to `kernels.patch` is made in `build/src` after a build, then `python3
build/prof/repatch.py` puts it into the patch, before the next build copies upstream's files again:

```
cd build/prof
./install.sh new                                  # build, runtime test, keep the library as lib/new
./run.sh n105 LIB=new CASE=c105k ITERS=500 GS_REPRODUCIBLE=1; ./bits.sh r105_500 n105   # same bits?
./run.sh n512 LIB=new CASE=c512k ITERS=40  GS_REPRODUCIBLE=1; ./bits.sh r512_1 n512
./run.sh n1m  LIB=new CASE=c1m   ITERS=300 GS_REPRODUCIBLE=1; ./bits.sh r1m_300 n1m
./run.sh ncav LIB=new CASE=cav64 ITERS=60  GS_REPRODUCIBLE=1; ./bits.sh cav_nsums ncav  # laminar
./full.sh c1m 40 4 "LIB=sort4" "LIB=new"          # ms per iteration in turn, only runs at the top clock; also c512k 100, c105k 500
python3 levels.py LOG_A LOG_B ITS                 # us per launch by kernel and level, two GS_METAL_PROF=3 logs
./variants.sh 2 'kJac|kK1' sort4 new              # us per launch of these kernels, in turn
python3 busy.py logs/x.log                        # waits and idle time of a run with GS_METAL_PROF=1
./final.sh p7954 new                              # ms per iteration on the three meshes, 15 min
./bench.sh p7954 new                              # the same, function objects and foamRun, 30 to 70 min
python3 ends.py sort4 new                         # function objects: same log, fields and files in ten runs? 30 s
./fotime.sh 2 sort4 new                           # ms per iteration (mean|median) with them, in turn, 5 min
```

Not checked: the two `residualControl` rows and the end-to-end columns of the older tables; converged fields at 512k
cells (at iteration 100 that case is still in its start-up transient: `Uz` initial residual `0.21` on the CPU and
`0.44` on the GPU, `U` differing by `5.0e-3` of range `rms` between them, with the old and the new library alike); the
transient solvers and the turbulent coupled cases, which use the same reductions (since step 6 their kernels, and
those of the species and energy equations, are only compiled); meshes above 1.05M cells; step 21 with function objects
for speed (their results are the same); a long run at the top clock; cases with several regions that use
`volFieldValue`.

The other scripts behind these numbers, in the same place: `dev.sh` (`run.sh` that waits while a benchmark
measures and keeps the files of the function objects), `fo.sh` (compares these), `trace.sh` (a build with timers on
the CPU's part), `profile.sh` (where the main thread is, by `sample`), `quietrun2.sh` (`bench.sh` and the function
objects as soon as the VM is quiet), `waits.sh` (`full.sh` without the clock), `gpuwhy.c` and `gpuwhy.py` (the clock and
what limits it), `benchsum.py`, `cpu.sh`, `stat.py`, `cpustat.py`, `cmp.py`,
`fields.py`, `vscpu.py`, `matrix.py`, `kernels.py`; `lib/old` is the library before all this work.

## Against the released app (2026-12-27)

Everything above was measured against the development OpenFOAM in `/Volumes/OpenFOAM`, whose `linearViscousStress.C`
carries Eddy3D's change. The released macfoam app (`openfoam14`, 0.14.1) has OpenFOAM 14's own form, and so has upstream. (The app has Eddy3D's form too since 0.14.2, released the same day.)

**Stress term.** The port used Eddy3D's form unless `GS_OF14_DIVDEVTAU=1` was set, also for users of the released app.
Now `Allwmake` takes the form of the OpenFOAM it builds against, and the variable still overrides it. The 105,446-cell
urban case, 500 iterations, against the released `foamRun` on 8 cores:

| Form in the port | wind speed at 1.75 m, mean / largest difference | `U`, largest / range | `p` |
|---|---:|---:|---:|
| Eddy3D's (before) | 1.2e-2 / 6.1e-1 m/s | 9.7e-2 | 2.0e-2 |
| OpenFOAM 14's (now) | 7.1e-5 / 5.2e-4 m/s | 5.5e-4 | 1.1e-4 |

Builds against the development OpenFOAM are as before: identical bits for `r105_500`, `r512_1` and `cav_nsums`.

**OpenFOAM 14's own form can diverge.** Wind around the GT campus buildings (718,766 cells, `realizableKE`, no heat),
300 iterations, largest speed. For `foamRun` only this line was changed, in the released app:

| | OpenFOAM 14's form | OpenFOAM 12's (Eddy3D's) form |
|---|---:|---:|
| `foamRun`, 8 cores | 17,228 m/s | 6.436 m/s |
| this port | 23,228 m/s | 6.436 m/s |

Continued from the converged solution, OpenFOAM 14's form diverges as well. It starts in small cells near buildings,
where one cell has 117 times the viscosity of its neighbour. The next macfoam app is to have OpenFOAM 12's form;
`Allwmake` then takes it by itself. With that form the port differs from `foamRun` here by 0.002 m/s on average and
up to 0.05 m/s near the ground.

**kOmegaSST** stopped in its first iteration (`the omega equation has a non-finite residual before its solve`). Metal's
default `tanh` is 0 at 44 and NaN from 45 on, with safe math too, and the blending functions ask for up to 1e4. The
prelude now takes `precise::tanh`; `runtimeTest` checks it. No other model uses `tanh`.

`pitzDailySteady` (12,225 cells, SIMPLEC, `upwind` for the turbulence), largest difference / range against the released
`foamRun`:

| | U | p | k | omega or epsilon | nut |
|---|---:|---:|---:|---:|---:|
| kOmegaSST, first iteration, solved to 1e-7 | 2.1e-5 | 2.1e-5 | 9.8e-5 | 6.8e-6 | 1.4e-3 |
| kOmegaSST, 5 iterations from foamRun's flow at 300, to 1e-7 | 2.4e-5 | 7.1e-5 | 9.2e-6 | 7.1e-6 | 2.3e-5 |
| kEpsilon, the same | 8.8e-6 | 3.0e-5 | 1.7e-6 | 4.3e-6 | 5.2e-6 |
| kOmegaSST, 1500 iterations, the case's tolerances | 1.3e-2 | 3.4e-3 | 2.6e-1 | 1.0e-1 | 1.1e-2 |
| two GPU runs of these 1500 iterations | 1.5e-2 | 3.6e-3 | 2.9e-1 | 9.3e-2 | 8.2e-3 |

With `limitedLinear 1` for k and omega, 3 of 3 runs stop after 313 to 452 iterations with a non-finite omega;
`foamRun` goes on. There too omega falls to its lower limit in the cells beside the step and then jumps, up to 3e8, in
436 of the first 600 iterations. Reading (not proven): double precision survives these jumps, single precision overflows.

**Package.** `package.sh` builds and packs the solver for Homebrew. For that the program finds its library beside itself
(`@loader_path/../lib`), and it runs on macOS 15 (it asked for the macOS of the build machine before).

Not checked: kOmegaSST with `F3`, with the low-Reynolds wall functions or on a wind case; macOS 15 and 26 themselves;
any Mac but this one.

## Step 22. Fewer mesh passes and parallel reduction finishes (2026-12-27)

The baseline is `0e6f824`. Both builds used OpenFOAM `14-0cddfb06b56d` on
the same M2 Max as the earlier tests. Solver settings and tolerances stayed
the same.

- `kGradVec` and `kGradScaExact` collect the bounds for the limiter while computing
  the gradient. The limiter then uses that gradient directly. The cell and its
  neighbour give the two sides of each internal face in the original order.
- `kUCells` writes the off-diagonal coefficients in cell order. Each momentum
  sweep sums them in face order while reading them for the matrix product.
  This saves a pass and three floats per cell (12 MiB at 1,049,754 cells).
- `kSCells` writes the scalar solve's coefficients directly. Only cells next to
  fixed wall cells revisit their faces to adjust the source after relaxation.
  The separate `kSFix` remains available to the compressible solver.
- Each reduction target gets its own Metal threadgroup. Up to 256 block sums,
  one SIMD group finishes the sum. Above that, 256 threads first accumulate
  one strided sum each. The order of additions and 48-bit accumulation are
  unchanged. An unused slot no longer hides a later target.

With `GS_REPRODUCIBLE=1` the written fields, printed residuals, iteration counts
and continuity errors matched the baseline byte for byte on the three urban
meshes (500, 100 and 300 iterations) and the laminar cavity (60). The same
checks passed on 20 iterations each of kEpsilon and kOmegaSST with
`GS_OF14_DIVDEVTAU=1` and upwind turbulence convection for SST.

Default reductions vary between runs. Across the three urban meshes at
500, 100 and 300 iterations, the largest RMS difference between builds
was 0.0354% of the field range (`k` on the largest mesh). The corresponding
maxima between repeats of the baseline and the new build were 0.0337% and
0.0356%. These comparisons used four runs per build and the internal fields
of `U`, `p`, `k`, `epsilon`, `nut` and `phi`.

The runtime test covers unused slots on both sides of the 256-block cutoff
and 3,000 consecutive launches. All 144 comparisons of the high and low
parts of sums matched the previous implementation. The 36 translator tests,
two AMG checks and ten termination tests also passed.

### GPU time per iteration

Runs used the default reductions and `-noFunctionObjects`. Each time is the
median of four runs per build, using the increase in `LoopTime` from the
end of iteration 10 to the last iteration divided by the number of iterations
in that interval. The builds ran in alternating order.

For the full-speed comparison, at least 97% of the sampled active GPU time
had to be at 1,398 MHz (IOReport, 100 ms samples). Runs with lower clocks
were repeated. Other solver jobs overlapped the first short runs at 1.05M
cells. None of those runs met the clock threshold.

| Cells | Iterations | Baseline ms (range) | Step 22 ms (range) | Time saved |
|---:|---:|---:|---:|---:|
| 105,446 | 500 | 8.383 (8.337–8.480) | 7.995 (7.956–8.033) | 4.6% |
| 512,451 | 100 | 30.193 (30.018–30.763) | 28.978 (28.464–29.136) | 4.0% |
| 1,049,754 | 40 | 44.765 (44.433–45.460) | 42.367 (42.236–42.784) | 5.4% |

**Sustained run.** At 1,049,754 cells over 300 iterations, all four runs
per build counted, regardless of clock. The GPU spent only 19–34% of its
active time at 1,398 MHz. The median fell from 51.058 ms (50.894–57.118)
to 50.160 ms (48.712–55.938). The 1.8% difference is small compared with
the variation between runs. The CPU reference was not remeasured.

## Ventilated rooms

`gpuFluidFoam` (steady), `flowRateOutletVelocity` and `meanVelocityForce` go through
`adapter/gsAdapter.cpp`. Before any run on a Mac, that adapter was compiled on Linux against a
single-precision CPU build of the same sources (`tests/cpu` with `double` as `float`):

| Case | Compared with | Largest difference over the field's range |
|---|---|---|
| `tests/ventilatedRoom`, 9,000 cells, tolerances 1e-6, 5 iterations | `foamRun` | T 9.0e-6, U 2.4e-5, k 1.0e-5, p_rgh 3.6e-5, p 1.2e-4 |
| a snappyHexMesh room, 13,739 cells, `relTol` 0.01, 300 iterations | the double-precision build | U 3.0e-5, T 8.6e-6, p_rgh 9.8e-6, k 9.5e-7 |
| fan in an isothermal room, tolerances 1e-6, 5 iterations | `foamRun` | U 1.2e-6, p 2.3e-6 |

That says nothing about the Metal kernels' text, the 48-bit reductions, the kernels of
`tools/kernels.patch` or speed. `.github/workflows/metal.yml` compiles and runs the first case on
an Apple silicon runner.

Where a return's velocity is clipped to 0, the face flux in `foamRun` is +-1e-20 and
`inletOutlet` takes inflow or outflow from the sign of that round-off: k in the cell behind it then
differs by up to 8 % of its range between any two builds. `tests/ventilatedRoom` therefore fixes k
and epsilon on its return.
