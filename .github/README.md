<div align="center">
<img src="https://raw.githubusercontent.com/macfoam/macfoam/main/images/logo.svg" width="120" alt="">

# gpuSimpleFoam for Mac

**Steady wind and flow simulation with OpenFOAM 14 on the GPU of an Apple silicon Mac.**

The Metal version of [dhanninacs/gpuSimpleFoam](https://github.com/dhanninacs/gpuSimpleFoam), which runs on NVIDIA cards. Part of [macfoam](https://github.com/macfoam/macfoam).
</div>

`gpuSimpleFoam` takes the place of `foamRun` in steady, incompressible cases. It reads the same case folder, writes the same files and computes every iteration on the GPU.

| Urban wind case | `foamRun`, 8 cores | `gpuSimpleFoam` | Speedup |
|---|---:|---:|---:|
| 105,000 cells | 38 ms | 8.6 ms | **4.4x** |
| 512,000 cells | 237 ms | 29 ms | **8.2x** |
| 1,050,000 cells | 466 ms | 44 ms | **10.7x** |

Time per iteration on an Apple M2 Max at the GPU's full clock, without function objects. A charger that is too weak for the Mac slows long runs down: with 65 W, the largest case was 8.5x faster.

> **Experimental.** Tested on one Mac, an M2 Max with macOS 27. Compare your own type of case with `foamRun` before relying on the results.

## Install

You need an Apple silicon Mac with macOS 15 Sequoia or later, and [Homebrew](https://brew.sh).

```sh
brew install eigen macfoam/openfoam/openfoam@14
git clone https://github.com/macfoam/gpuSimpleFoam
openfoam14 gpuSimpleFoam/metal/Allwmake
```

The last line builds the solver in about a minute and puts it into your own OpenFOAM folder, `~/OpenFOAM`. A ready-built package for Homebrew is in preparation.

## Use

Run it in a case folder, in place of `foamRun`:

```sh
GS_OF14_DIVDEVTAU=0 openfoam14 gpuSimpleFoam
```

> **Why `GS_OF14_DIVDEVTAU=0`?** It computes one turbulent stress term as OpenFOAM 12 does. With OpenFOAM 14's own form, wind around buildings with `realizableKE` can diverge, in `foamRun` too. Where both forms converge, results differ slightly from the app's `foamRun`: up to 0.6 m/s at single points in the smallest case above. Leave it out to follow `foamRun`.

To try it, this copies, meshes and solves OpenFOAM's wind-around-buildings tutorial in about a minute:

```sh
GS_OF14_DIVDEVTAU=0 openfoam14 bash -c 'mkdir -p $FOAM_RUN && cp -r $FOAM_TUTORIALS/incompressibleFluid/windAroundBuildings $FOAM_RUN/windOnGPU && cd $FOAM_RUN/windOnGPU && sed -i "" s/foamRun/gpuSimpleFoam/ Allrun && ./Allrun'
```

The solver takes about 10 s of that. `foamRun` takes 39 s on 8 cores.

## What works

- **Flow:** steady and incompressible, with SIMPLE or SIMPLEC
- **Turbulence:** laminar, `kEpsilon`, `realizableKE` and `kOmegaSST`
- **Wind:** atmospheric boundary layers, rough ground, wall functions and porous trees
- **Function objects:** as in `foamRun`

Upstream's [support matrix](../README.md#support-matrix) lists every scheme and boundary condition. A case that needs anything else stops at the start, and the message names the entry.

## What does not work

- **`kOmegaSST` with `limitedLinear`** for `k` and `omega` can stop with an error after some hundred iterations where `foamRun` goes on. With `upwind` it follows `foamRun`.
- **Other physics:** upstream's programs for transient, buoyant, free-surface, species and adjoint cases are not ported, and neither is heat transfer.
- **Parallel runs:** one GPU computes the whole case, so there is no `-parallel`.
- **AmgX** (`gpuAMG no;`), which is NVIDIA's.
- **Double precision:** GPUs in Macs have none. In the smallest case above, the wind speed at pedestrian height differs from `foamRun` by at most 0.001 m/s in a range of 7.7 m/s after 500 iterations. Tolerances below about 1e-7 are out of reach: the solver then stops at its rounding limit and says so.
- **The coupled solver** (`COUPLED`) runs, but has only been compared with a reference on a small laminar case.

## More

- [STATUS.md](../metal/STATUS.md): every measurement, what was checked and what was not
- [Upstream's README](../README.md): settings, models and background. Its build steps and speeds are for NVIDIA cards
- The port is the [metal](../metal) folder. Upstream's own files are unchanged, and `main` is upstream's branch

GPL v3, like OpenFOAM and upstream: see [LICENSE](../LICENSE).
