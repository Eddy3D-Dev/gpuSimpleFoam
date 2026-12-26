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
