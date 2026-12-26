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

GATE_PENDING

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
