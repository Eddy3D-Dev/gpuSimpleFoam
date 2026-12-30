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
brew install macfoam/openfoam/openfoam@14 macfoam/openfoam/gpusimplefoam
```

The first of the two is [macfoam](https://github.com/macfoam/macfoam), OpenFOAM 14 for the Mac. It has to be version 0.14.2 or later: with earlier ones, wind around buildings [can diverge](https://github.com/macfoam/macfoam/issues/2).

<details><summary><b>Or build it yourself</b></summary>

```sh
brew install eigen macfoam/openfoam/openfoam@14
git clone https://github.com/macfoam/gpuSimpleFoam
openfoam14 gpuSimpleFoam/metal/Allwmake
```

This takes about a minute and puts the solver into your own OpenFOAM folder, `~/OpenFOAM`. There it takes precedence over the one from Homebrew.
</details>

## Use

Run it in a case folder, in place of `foamRun`:

```sh
openfoam14 gpuSimpleFoam
```

To try it, this copies, meshes and solves OpenFOAM's wind-around-buildings tutorial in about a minute:

```sh
openfoam14 bash -c 'mkdir -p $FOAM_RUN && cp -r $FOAM_TUTORIALS/incompressibleFluid/windAroundBuildings $FOAM_RUN/windOnGPU && cd $FOAM_RUN/windOnGPU && sed -i "" s/foamRun/gpuSimpleFoam/ Allrun && ./Allrun'
```

The solver takes about 10 s of that. `foamRun` takes 39 s on 8 cores.

## What works

- **Flow:** steady and incompressible, with SIMPLE or SIMPLEC
- **Turbulence:** laminar, `kEpsilon`, `realizableKE` and `kOmegaSST`
- **Wind:** atmospheric boundary layers, rough ground, wall functions and porous trees
- **Function objects:** as in `foamRun`
- **Ventilated and heated rooms:** fixed-flow returns and fans (`flowRateOutletVelocity`, `meanVelocityForce`) in `gpuSimpleFoam`; steady buoyant flow in [`gpuFluidFoam`](../README.md#gpufluidfoam-buoyant-flow-experimental), which takes the place of `foamRun -solver fluid`. Checked in single precision on a CPU, see [STATUS.md](STATUS.md#ventilated-rooms)

Upstream's [support matrix](../README.md#support-matrix) lists every scheme and boundary condition. A case that needs anything else stops at the start, and the message names the entry.

## What does not work

- **`kOmegaSST` with `limitedLinear`** for `k` and `omega` can stop with an error after some hundred iterations where `foamRun` goes on. With `upwind` it follows `foamRun`.
- **Other physics:** upstream's programs for transient, free-surface, species and adjoint cases are not ported, and neither is conjugate heat transfer.
- **Parallel runs:** one GPU computes the whole case, so there is no `-parallel`.
- **AmgX** (`gpuAMG no;`), which is NVIDIA's.
- **Double precision:** GPUs in Macs have none. In the smallest case above, the wind speed at pedestrian height differs from `foamRun` by at most 0.001 m/s in a range of 7.7 m/s after 500 iterations. Tolerances below about 1e-7 are out of reach: the solver then stops at its rounding limit and says so.
- **The coupled solver** (`COUPLED`) runs, but has only been compared with a reference on a small laminar case.

## More

- [STATUS.md](STATUS.md): every measurement, what was checked and what was not
- [Upstream's README](../README.md): settings, models and background. Its build steps and speeds are for NVIDIA cards
- The port is the [metal](.) folder. It is merged here from [macfoam/gpuSimpleFoam](https://github.com/macfoam/gpuSimpleFoam)

GPL v3, like OpenFOAM and upstream: see [LICENSE](../LICENSE).
