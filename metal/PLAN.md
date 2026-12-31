# gpuSimpleFoam on Apple GPUs (Metal): port plan

Written 2026-12-26 for agents who have not seen the conversation that produced it.
Upstream: <https://github.com/dhanninacs/gpuSimpleFoam>, commit `409c83b` (2026-12-25). GPL v3.
Host platform: [macfoam](https://github.com/macfoam/macfoam), OpenFOAM 14 (openfoam.org) built natively for macOS.

## 1. Goal and fixed decisions

Run gpuSimpleFoam's solver loop on the Apple silicon GPU. The owner decided the following; do not reopen these without asking them.

| Decision | Choice |
|---|---|
| Backend | **Metal**. OpenCL was allowed but rejected, see section 2. |
| Precision | **Single precision (32-bit float) for all GPU work.** Agreement with `foamRun` to round-off is not a goal. |
| First deliverable (MVP) | Steady `gpuSimpleFoam` (SIMPLE; laminar, kEpsilon, realizableKE, kOmegaSST; porosity; atmospheric boundary layer conditions) and `libgpuAMGSolvers` (`solver gpuAMG;` for plain `foamRun`). |
| Not in the MVP | gpuPimpleFoam, gpuFluidFoam, gpuSpeciesFoam, gpuVoFFoam, gpuAdjointFoam, coupled p-U, conjugate heat transfer, AmgX. They must not break the build, and must fail at run time with a clear message. |
| Repository | A fork that tracks upstream. **Upstream files stay unmodified.** Everything for the Mac goes in a new top-level `metal/` folder. |
| Go/no-go gate | After Phase 0: continue only if the Metal pressure solve is **at least 2x faster** than OpenFOAM's GAMG on all 8 performance cores at about 1M cells. Between 1x and 2x: stop and report the numbers to the owner. |

## 2. Facts already established

Measured on the owner's machine (Apple M2 Max, 8 performance + 4 efficiency cores, 64 GB, macOS 27.2.1, Apple clang 21, Command Line Tools only, no Xcode). The probe sources are in `probe/`; rerun them rather than trusting this table on another machine.

| Fact | Evidence |
|---|---|
| No double precision on the GPU, in either API | Metal: `error: 'double' is not supported in Metal`. OpenCL 1.2: `CL_DEVICE_DOUBLE_FP_CONFIG = 0`, no `cl_khr_fp64`. |
| Metal shaders compile at run time without Xcode | `newLibraryWithSource:` works. `xcrun metal` does not exist on this machine, so **there is no offline shader compiler**. |
| A kernel can take a CUDA-style struct of raw pointers | A struct with `device float*` members, filled on the host with `MTLBuffer.gpuAddress + offset`, bound as one buffer, ran correctly. Both pointers pointed into one arena buffer at different offsets. |
| Metal Shading Language (MSL) accepts most of upstream's kernel C++ | Compiles: function-style casts, `reinterpret_cast` on pointers, pointer arithmetic from a byte base, 64-bit `long`, `threadgroup` memory, `threadgroup_barrier`, `simd_shuffle_down`, `atomic_float` add, a compare-and-swap float add on `atomic_uint`, unsuffixed literals like `2.0`. |
| References need an address space | `template<class T> T sq(const T& a)` called with a device lvalue fails: `no matching function`. Pointers and references in helper functions must be qualified `device` or `thread`. |
| Throughput | 200 dispatches of a 1M-element axpy in one command buffer: 76 µs each, about 158 GB/s. |
| Host round trip is expensive | One `commit` + `waitUntilCompleted`: about 480 µs. CUDA code that syncs with the host inside a solver loop will be slow unless batched. |
| Limits | `maxBufferLength` 41.7 GB, `recommendedMaxWorkingSetSize` 55.7 GB, unified memory, Metal 3 supported. |

Why Metal and not OpenCL: OpenCL on macOS is deprecated, has no doubles either, its kernel language is C99 (upstream's kernels use templates, C++ casts and structs of pointers), and it has no indirect dispatch. It offers nothing on a Mac that Metal lacks.

About OpenFOAM v2612 (openfoam.com): its GPU offloading uses C++17 `<execution>` policies and is tested on AMD MI300A and NVIDIA only. Its release pages do not mention Apple GPUs. No Mac compiler offloads those policies to the Apple GPU (inference, not from the release notes), so it gives no route here. It is also the other OpenFOAM line; gpuSimpleFoam needs OpenFOAM 14, which macfoam provides. Two of its design notes agree with what upstream already does: loop over cells instead of faces to avoid races, and use delayed-update (Jacobi-style) preconditioners.

Upstream at a glance (read `README.md` of upstream for the rest):

- `src/gpuSimpleFoam/gpuSimple.cu` plus 17 `gs*.cuh` files are **one translation unit**, about 17,000 lines, built by `nvcc` into `libgpuSimple.so`. It mixes host code (classes, the solver loop, the C API) with device code (284 `__global__` kernels, 49 `__device__` helpers, 582 launches).
- `src/gpuSimpleFoam/gpuSimple.h` is a plain C API (about 60 functions, all arrays `double*`). The OpenFOAM front ends (`src/*/*.C`, built with `wmake`) only talk to this API. **This API is the seam of the port.**
- Kernels are regular: `const int c = blockIdx.x*blockDim.x + threadIdx.x; if (c >= n) return;`. Launch geometry is always `<<<blocks(n), TPB>>>` or `<<<g, TPB, 0, stream>>>` with `TPB = 256`. 86 launches span several lines.
- Most kernels take `DMesh m` by value: a struct of about 45 device pointers (`gsMesh.cuh`).
- Face-to-cell sums are gathered per cell (`cfStart`/`cfFace`), so atomics are rare (32 `atomicAdd` sites, mostly reductions and matrix assembly).
- Geometry differences (`dO`, `dN`, `dC`, `Sf`, `V`, weights) are computed on the host in double and uploaded. Good for float.
- NVIDIA-only pieces: AmgX (109 calls; `AMGX_initialize` runs unconditionally in `gsCreate`), thrust (`exclusive_scan`, `inclusive_scan`, `sequence`, `sort_by_key`, only in AMG setup), CUDA graphs (91 uses; conditional WHILE graphs are guarded by `GS_NO_COND_GRAPH`, plain capture-and-replay graphs are not), warp shuffles and `__shared__` reductions (10 sites).
- Constants that do not fit a float appear in the source: `1e300`, `1e-300`, `2.2250738585072014e-308`, `1.4916681462400413e-154`, `2.220446049250313e-16`.
- The front end guards AmgX with `HAVE_AMGX` and uses `#pragma omp` only (no `omp.h`), so it compiles without OpenMP. It needs Eigen 3 headers.

## 3. Architecture of the port

```
OpenFOAM front ends (upstream .C, unmodified, double)        wmake, Apple clang
        |  gpuSimple.h  (upstream C API, double)
        v
metal/adapter      double <-> float conversion, stubs for non-MVP entry points     NEW
        |  same API, renamed symbols, gsReal = float
        v
generated host TU  upstream host code, mechanically rewritten                      GENERATED
        |  CUDA subset: cudaMalloc, cudaMemcpy, streams, graphs, GS_LAUNCH
        v
metal/runtime      the CUDA subset on Metal (Objective-C++)                        NEW
        |  runtime-compiled MSL
        v
generated MSL      upstream kernels, mechanically rewritten + metal/prelude        GENERATED
```

Nothing generated is committed. `metal/tools/cu2metal.py` regenerates it from the upstream files at build time, so merging upstream means re-running the build and fixing what the translator rejects.

### 3.1 Translator: `metal/tools/cu2metal.py`

Python 3 standard library only. Input: `gpuSimple.cu`, the `.cuh` files, `gpuSimple.h`. It must **fail loudly** on anything it does not recognise; a silent wrong translation is the worst outcome.

1. Split top-level declarations (brace matching) into device code (`__global__`, `__device__`), shared declarations (plain structs, constants, macros that device code references, such as `DMesh`, `TPB`, the `GS_*` type codes), and host code (everything else).
2. Replace the token `double` with `gsReal` everywhere in both outputs. `typedef float gsReal;` on both sides. Do not use `#define double float` on the host: it breaks system headers.
3. Map out-of-range constants to OpenFOAM's own single-precision values (`VSMALL` 1e-37, `ROOTVSMALL` 1e-18, `SMALL` 1e-6, `GREAT`/`VGREAT` as in `floatScalar.H` of OpenFOAM-14) and print every replacement with file and line. Each one needs a human-style review of what the constant guards.
4. Device side, per kernel `kFoo(params)`: emit `struct kFoo_Args { params };`, the body as an inline function taking a context struct, and an entry point
   `kernel void kFoo(const device kFoo_Args& A [[buffer(0)]], uint3 [[threadgroup_position_in_grid]], uint3 [[thread_position_in_threadgroup]])` that fills `blockIdx`, `threadIdx`, `blockDim`, `gridDim` and calls the body. Threadgroups map one-to-one to CUDA blocks.
5. Device side, qualifiers: pointer and reference parameters, members and locals get `device`, except those that point at function-local arrays (`thread`). Start with "everything is `device`", let the Metal compiler report the exceptions, and record them in an explicit table in the translator.
6. Device side, text rules: `unsigned long long` to `ulong`, `long long` to `long`, strip default member initialisers from shared structs, instantiate templated kernels (`template<int N>`) explicitly for the values used at launch sites.
7. Host side: emit the same `kFoo_Args` struct (identical layout by construction), and rewrite every `kFoo<<<grid, block[, 0, stream]>>>(args);` to `GS_LAUNCH(kFoo, grid, block, stream, args);`. Use a tokenizer with balanced parentheses, not a line regex.
8. Emit the MSL as one embedded string per upstream file, so each compiles to its own `MTLLibrary` lazily. A kernel that fails to compile in a non-MVP file must not stop the MVP.
9. From `gpuSimple.h`: emit the renamed internal API (for example `gsCreate` to `gsf_gsCreate`, struct names likewise) used by the host TU and the adapter.

Irregular device helpers are not translated. They are replaced by hand-written versions in `metal/prelude/gsPrelude.metal`: `warpSum`, `blockAdd2` and the other `__shared__` reductions, `atomicAdd`, `atomicMax`, `__shfl_down_sync` (to `simd_shuffle_down`), `__syncthreads` (to `threadgroup_barrier`), `__double_as_longlong` tricks (to `as_type<uint>`). The translator takes a list of helper names to drop in favour of the prelude.

### 3.2 Runtime: `metal/runtime/` (Objective-C++, the only place that touches Metal)

- **Device pointers are GPU virtual addresses** (`buffer.gpuAddress + offset`), exactly as in CUDA: host code never dereferences them, it only does arithmetic and passes them on. Structs of pointers can then be copied into argument buffers byte for byte.
- `cudaMalloc` sub-allocates from large shared-storage arena buffers (zero-filled). `cudaMemcpy`/`cudaMemset` map device addresses back to `contents` and use `memcpy`/`memset` after waiting for pending GPU work. Device-to-device and stream-ordered copies and fills are small kernels, so they stay in order with the dispatches.
- One serial command queue. All `cudaStream_t` values map to it. A compute encoder stays open and collects dispatches; `cudaStreamSynchronize`, `cudaDeviceSynchronize` and any host read commit and wait. Every arena buffer gets `useResource:usage:` once per encoder (or allocate from an `MTLHeap` and `useHeap:`).
- `GS_LAUNCH` copies the argument struct into a per-command-buffer argument buffer, binds it at index 0 and calls `dispatchThreadgroups:(grid,1,1) threadsPerThreadgroup:(block,1,1)`.
- CUDA graphs: capture records the dispatches, `cudaGraphLaunch` replays them. Build with `GS_NO_COND_GRAPH`; there are no conditional nodes.
- Compile options: pin `languageVersion` to the one macOS 15 ships (macfoam's minimum), and turn fast math off (`mathMode` safe, or `fastMathEnabled = NO`): the solver relies on `isfinite` to detect divergence.
- `metal/runtime/thrust/…`: a header-only stand-in for the four thrust algorithms used, running `std::` algorithms on the shared memory after a sync. Setup only, so CPU speed is fine.
- `metal/runtime/amgx_c.h`: a stub. Initialise, config and resource calls succeed; matrix, solver and solve calls return an error whose text says AmgX is not available in the Metal build and names `gpuAMG`.

### 3.3 Adapter: `metal/adapter/`

Exports exactly the symbols and struct layouts of upstream's `gpuSimple.h`.

- Converts `double` arrays and struct members to `float` on the way in and back on the way out. Array lengths come from a table (`metal/adapter/lengths.py`, for example `gsMesh.Sf: 3*nF`); generation fails if an entry is missing, which is how an upstream API change gets noticed.
- Every API function without a hand-checked wrapper gets a generated stub that sets the last error to "not available in the Metal build yet" and returns failure. That keeps the unmodified front ends linking.
- `gsaSolveLdu`/`gsaSolvePacked` (the `libgpuAMGSolvers` path): OpenFOAM computes the residual in double on the CPU already (`gpuAMGSolver.C`, around line 694). Solve in **correction form**: the GPU solves `A d = r` in float from `d = 0`, the host adds `d` to `psi` in double. Then float precision limits only the reduction per solve, not the attainable residual.

### 3.4 Precision rules

- All device arrays and all host scalars inside the generated TU are `gsReal`. Doubles exist only in the adapter and the front ends.
- A float Krylov solve cannot reduce a residual by much more than about 1e-6. Every iterative loop must stop on stagnation instead of spinning to `maxIter`, and print one start-up line in upstream's `[approximated]` style saying that tolerances below the float floor are not reachable.
- Watch for overflow in turbulence kernels (`pow(x, 4)` and similar): floats overflow at 3.4e38.
- Never loosen a validation tolerance to make a test pass. A miss is a finding to investigate and report.

### 3.5 Performance rules

- Count `commit` + `wait` round trips per SIMPLE iteration and print the count under `GS_DEBUG=1`. Upstream already designed its Jacobi sweeps so the host can launch more sweeps than needed without reading residuals; use that.
- If a convergence check per batch is still too costly, use `dispatchThreadgroupsWithIndirectBuffer`: a kernel writes a zero threadgroup count once converged, which turns the remaining dispatches of the batch into no-ops.
- Measure before optimising. The first working version may sync as often as it likes.

## 4. Environment

```sh
hdiutil attach ~/OpenFOAM-14-build.sparsebundle     # case-sensitive volume with the built OpenFOAM-14
source /Volumes/OpenFOAM/env.sh                     # on this machine the volume is named OpenFOAM
echo $WM_OPTIONS $FOAM_USER_APPBIN $FOAM_USER_LIBBIN
```

The installed app works too: `openfoam14 bash -c '…'`. Build products go to `$FOAM_USER_APPBIN` and `$FOAM_USER_LIBBIN` (the OpenFOAM volume of the app is read-only). Executables must find `libgpuSimple.dylib` through an rpath; system shells clear `DYLD_LIBRARY_PATH`.

Needed beyond what is installed: `brew install eigen` (headers only). `libomp` and `open-mpi` are present. Do not require Xcode.

Repository layout after WP0.1:

```
gpuSimpleFoam/                 clone of the fork, branch `metal`
  src/ tests/ tutorials/       upstream, unmodified
  metal/PLAN.md  STATUS.md  probe/
  metal/tools/cu2metal.py      + tests
  metal/runtime/  prelude/  adapter/
  metal/frontend/<solver>/Make/{files,options}    Mac build files that list ../../../src/... sources
  metal/Allwmake               translator, clang++, wmake
  metal/tests/                 validation and benchmark scripts
```

## 5. Rules for agents

- Take one work package (WP). Read this plan, upstream's `README.md`, and the files the WP names before writing code.
- Do not edit upstream files. If a change to one seems unavoidable, stop and report why.
- Work on branch `metal`. Commit locally in small commits. **Do not push, create repositories, open issues or contact upstream**; the owner does that.
- Two agents never write the same files. The owner of each path is given per WP.
- Finish with a short entry in `metal/STATUS.md`: WP, what was done, the acceptance commands and their output, open findings. Report failures as failures, with the output.
- If something in section 2 or 3 turns out wrong, say so in `STATUS.md` and adapt; the acceptance criteria matter, the suggested mechanics do not.

## 6. Work packages

### Phase 0: infrastructure spike and the go/no-go gate

**WP0.1 Repository (small).** Clone upstream into `/Users/patrickkastner/Documents/GitHub/macfoam/gpuSimpleFoam`, check out `409c83b`, create branch `metal`, move this folder's contents to `metal/`, add `metal/STATUS.md`. If the owner has created the fork, use it as `origin` and upstream as `upstream`.
Done when: `git status` is clean on `metal` and upstream paths show no diff against `409c83b`.

**WP0.2 Metal runtime (large). Owns `metal/runtime/`.** Implement section 3.2. Start from `probe/mprobe.mm`, which already shows the argument-buffer mechanism. The header `metal/runtime/gsMetal.h` is the contract with WP0.3: the CUDA subset listed in section 3.2, `GS_LAUNCH`, kernel lookup by name from embedded MSL strings, and `gsmHostPtr(devicePtr)`.
Done when a self-test executable (no OpenFOAM) passes: allocate, upload, launch a hand-written kernel that takes a struct of pointers and uses the prelude reduction, read back, compare with a CPU loop; capture and replay a 3-dispatch graph; 10,000 launches without leaking; `threadExecutionWidth == 32` asserted (if not, the shuffle-based reductions need a threadgroup-memory version); `atomic_float` checked at the pinned language version, with the compare-and-swap helper as fallback.

**WP0.3 Translator, first version (large). Owns `metal/tools/` and `metal/prelude/`.** Implement section 3.1 far enough for `gsAmg.cuh` and the parts of `gsCore.cuh` it needs. Can run in parallel with WP0.2 against the agreed header.
Done when: unit tests on small synthetic inputs pass for every rule in 3.1; the MSL generated from `gsAmg.cuh` compiles with `newLibraryWithSource:` at the pinned language version; the generated host code compiles with `clang++ -std=c++14`; an unknown construct makes the translator exit non-zero with file and line.

**WP0.4 `amgBench` on Metal (medium). Needs WP0.2 and WP0.3.** Build `tests/amg/amgBench.cu` through the translator with the AmgX half disabled. Solve the benchmark's Poisson matrices at 64³, 100³ and 128³, uniform and graded.
Done when: the solver converges to a 1e-4 relative residual on all six, the solution matches a CPU double conjugate-gradient reference to 1e-3 relative, and time per solve and iteration counts are in `STATUS.md` next to upstream's README numbers for the RTX 4000 Ada.

**WP0.5 `libgpuAMGSolvers` and the gate (medium). Owns `metal/adapter/` (the `gsa*` part) and `metal/frontend/gpuAMGSolvers/`.** Build `libgpuAMGSolvers.dylib` from the unmodified `gpuAMGSolver.C` with the correction-form adapter of section 3.3.
Gate measurement: 3-D lid-driven cavity, 100³ cells (`tests/bench/bench.py` generates it), 60 SIMPLE iterations, `p` to `relTol 0.01`, no `residualControl`.
- A: `mpirun -np 8 foamRun -parallel`, `p` with GAMG as in the tutorial.
- B: serial `foamRun` with `solver gpuAMG;`.
Compare the time spent in the pressure solve per iteration, averaged over iterations 11 to 60 (a timing print in the Mac-only code, or `sample <pid>` and the share under `GAMGSolver::solve` / `gpuAMGSolver::solve`). Also record 64³ and 128³, whole-iteration times, and the final residuals of both runs.
Done when: B's fields agree with A's to 1e-3 relative RMS, and the ratio A/B is reported. **Then stop and report to the owner.** At least 2x: go on. Less: the owner decides.

### Phase 1: front end on macfoam (can run in parallel with Phase 0 after WP0.1)

**WP1.1 Build the unmodified front end (medium). Owns `metal/frontend/`, `metal/Allwmake`, the stub generator in `metal/adapter/`.** Mac `Make/files` and `Make/options` for `gpuSimpleFoam` that list the upstream sources by relative path, without `-fopenmp`, `-DHAVE_AMGX` and `-lamgxsh`, with Eigen from Homebrew. Link against a `libgpuSimple.dylib` made only of generated stubs.
Done when: `metal/Allwmake` builds `gpuSimpleFoam` with Apple clang against macfoam's OpenFOAM-14 with no change to upstream files, and running it in `pitzDailySteady` reaches the first API call and stops with the stub's message (no crash, no missing symbol). Record every warning class that had to be silenced.

### Phase 2: the steady solver on the GPU (after the gate)

**WP2.1 Translate the whole unit (large).** Extend the translator until every upstream file is processed. MVP files (`gsCore`, `gsMesh`, `gsAmg`, `gsFlow`, `gsKEpsilon`, `gsKOmegaSST`, the steady parts of `gpuSimple.cu`) must compile as MSL. For non-MVP files, kernels that do not compile go on an explicit exclusion list with the compiler's message.
Done when: the generated host TU compiles and links into `libgpuSimple.dylib`; all MVP libraries compile at start-up or on first use; start-up shader compilation time is measured (above about 3 s: add an `MTLBinaryArchive` cache).

**WP2.2 Adapter for the steady API (medium).** Hand-checked wrappers for `gsCreate`, `gsSetFields`, `gsIterate`, `gsGetFields`, `gsSetTurbulence`, `gsGetTurbulence`, `gsGetNutBoundary`, `gsSetUBoundary`, `gsSetPBoundary`, `gsSetTotalPressure`, `gsDestroy`, `gsLastError` and whatever else the steady path of `gpuSimpleFoam.C` calls (trace it; do not guess). Complete the length table for `gsMesh`, `gsControls`, `gsReport`.
Done when: `gpuSimpleFoam` runs one iteration of laminar `pitzDailySteady` and writes fields.

**WP2.3 Constant and overflow audit (medium, parallel to WP2.2, read-only on code, writes `metal/tests/` and notes).** Review every constant replacement the translator printed and every `pow`, `exp`, division by a small number and squared small quantity in the MVP kernels for float overflow, underflow and cancellation. Deliver a list of findings with proposed fixes; fixes land in the prelude or the translator's tables, never in upstream files.

### Phase 3: validation

Reference: `foamRun` in double on the same Mac, same case, compared with `tests/validate/compare.py`. There is no NVIDIA machine, so upstream's own results cannot be reproduced locally.

**WP3.1 One-iteration differential tests (medium).** For each row of upstream's support matrix that belongs to the MVP (schemes, boundary conditions, turbulence models, porosity, `limitMag`, SIMPLEC), a small case run for one iteration from identical start fields in `foamRun` and in `gpuSimpleFoam`. After one iteration only round-off separates them.
Target: every field within 1e-4 of its range. A translation mistake shows up orders of magnitude above that. Script it as `metal/tests/run-differential.sh` so it reruns after every upstream merge.

**WP3.2 Converged and wind cases (medium).**
- `pitzDailySteady` laminar and kEpsilon to convergence: volume-weighted relative RMS difference at most 1e-3 for `U`, 5e-3 for `p`, `k`, `epsilon`. These are first targets, to be confirmed or corrected with evidence.
- `windAroundBuildings`, upstream's `tutorials/windAroundBuildingsPorous`, `motorBikeSteady` (kOmegaSST), and a case with atmospheric boundary layer inlet conditions. These do not converge to a point, so use macfoam's own yardstick (its README): the difference to `foamRun` must not exceed twice the difference between `foamRun` serial and `foamRun` on 8 cores for the same case, and the residual plateaus must match within a factor of 2.
- One or two of the owner's Eddy3D cases, once they name them.
If the cause of a miss cannot be told apart from float noise, add a CPU target to the translator (kernel bodies are plain C++; run them in a loop with `gsReal` as float or double) and compare kernel by kernel. Build this only when needed.

### Phase 4: performance

**WP4.1 Profile and tune (medium).** Wall time per SIMPLE iteration against `mpirun -np 8 foamRun -parallel` on `windAroundBuildingsPorous` (185k cells) and cavities at 1M and 2M cells. Reduce host round trips first (section 3.5), then look at the largest kernels.
Target: at least 2x faster than 8 cores at 1M cells. Report the numbers whatever they are, and the launch overhead on small meshes.

### Phase 5: delivery

**WP5.1 Documentation and upstream sync (small).** `metal/README.md`: build, run, what differs from upstream (float, no AmgX, which solvers), measured accuracy and speed, and the merge procedure: merge upstream, run `metal/Allwmake`, fix what the translator rejects, run `metal/tests/run-differential.sh`.

**WP5.2 CI (small, needs the fork on GitHub and the owner's go-ahead).** Translator unit tests and a compile check of the generated MSL on a macOS runner; the differential tests if the runner exposes a Metal device.

Packaging into the macfoam app or a Homebrew formula is a separate decision for the owner after Phase 4.

### Later phases (outline only)

Transient (`gpuPimpleFoam`: mostly adapter work plus `relTol 0` final solves that hit the float floor, which may need the correction-form idea with a double residual on the CPU), then VoF, buoyant, species. Coupled p-U, conjugate energy and the adjoint lean on AmgX and need replacement solvers first.

## 7. Risks

| Risk | What to do |
|---|---|
| Shared CPU/GPU memory bandwidth leaves little room over 8 cores | That is what the Phase 0 gate measures. Do not build Phase 2 before it. |
| Float precision stalls or destabilises a case | Stagnation stops, the audit of WP2.3, the correction form for pressure. Report cases that still fail; mixed precision with CPU double is the known next step. |
| Translator meets code it cannot handle after an upstream merge | It must exit with file and line. Extend a rule or add the helper to the prelude list. |
| Wrong address-space qualifier or struct layout gives silently wrong results | Argument structs are generated from one source for both sides; add a start-up self-check that a kernel echoes `sizeof` and member offsets of `DMesh`. |
| macOS 15 behaves differently from macOS 27 | Pin the language version; the owner's machine cannot test macOS 15, CI can. |
| Many tiny dispatches on coarse AMG levels | Measure in WP0.4; upstream already merges small levels. |

## 8. Open items for the owner

1. Create the fork (for example `macfoam/gpuSimpleFoam`) or say that agents may. Nothing is pushed until then.
2. Name one or two Eddy3D cases for WP3.2 (candidates seen on the build volume: `/Volumes/OpenFOAM/testrun/antwerp`, `bike`).
3. Whether to tell the upstream author about the port. Upstream's README mentions Eddy3D cases, so they may be interested in the `metal/` folder.
4. After Phase 4: ship it with macfoam, as its own Homebrew formula, or source only.
