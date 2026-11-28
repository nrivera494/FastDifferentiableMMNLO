# PulsePropagation v1 manual

`PulsePropagation` (FastDifferentiableMMNLO.jl) solves the multimode generalized
nonlinear Schrödinger equation (MMGNLSE) for pulses in optical fibers, with
exact gradients (discrete adjoint), quantum noise (truncated Wigner ensembles
and linearized covariance), and fast nonlinear terms for hundreds to
thousands of modes on a CPU. This manual covers the public API by task.
`NEWS.md` lists what changed from v0.

## 1. Conventions

| Quantity | Unit | Notes |
|---|---|---|
| time `t` | ps | `TimeGrid(Nt, window)` is centered on zero |
| distance `z`, length, wavelength, core radius | m | |
| angular frequency `ω`, `Ω = ω − ω0` | rad/ps | `omega0 = 2π c/λ0`, `c = 2.99792458e-4` m/ps |
| `β_k` (Taylor coefficients) | ps^k/m | derivatives `∂^kβ/∂ω^k`, not divided by `k!` |
| field `A(t)` | √W | `|A|²` is power |
| overlap `S` | m⁻² | modes normalized as `∫|f|² dA = 1` |
| `n2` | m²/W | kept out of `S` |

Fields have shape `(time, mode, polarization)`; the polarization axis exists
only when the domain has the `:polarization` degree of freedom. The spectral
convention is `Aω = fftshift(ifft(At, 1), 1)` (centered, negative to positive
frequency). Photon units: `B = sqrt(w) Aω` with `w = T_window/(ħω)`, so
`Σ|B|²` is the photon number (`photon_weights`, `units=:photon`).

## 2. Quick start

```julia
using PulsePropagation
grid = TimeGrid(2^12, 10.0)                                   # Nt, window (ps)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
props = compute_fiber_properties(fiber, Silica(), 10)         # modes, β, overlap
parameters = MMGNLSEParameters(domain, props; length=1.0)     # β, S, n2, ω0, Raman
A0 = gaussian_pulse(domain, 10; peak_power=2e5, fwhm=0.1)     # mode 1
solution = solve_mmgnlse(A0, parameters, 1e-4; saveat=0.1)
spectrum = get_spectral_field(solution)                       # final plane
```

Start Julia with threads (`julia -t auto`); the nonlinear kernels, ensembles
and FFTs use them.

## 3. Fibers and modes

Fiber types: `GRIN(; lambda0, core_radius, NA)` (parabolic), `StepIndex(;
lambda0, core_radius, NA)`, and `IndexProfile` (sampled or callable
`n(x, y, λ)` on a uniform grid, solved by finite differences). NA is held
constant with wavelength; the material (`Silica()`) supplies the core index,
`n2` and the Raman model.

```julia
props = compute_fiber_properties(fiber, Silica(), num_modes;
    polarization=:scalar,          # :scalar, :linear (LP × x/y), :vector
    mode_basis=nothing,            # GRIN: :HG (default) or :LP; StepIndex: :LP
    beta_order=5, dispersion_span=35.0, dispersion_samples=13,
    overlap_representation=:auto,  # :auto, :dense, :quadrature, CP sources
    grid_size=129)
```

`props.beta` is a `TaylorBeta` fitted over `±dispersion_span` rad/ps,
`props.S` the overlap, `props.modes` the carrier modes (`mode_fields`,
`mode_grid`, `propagation_constants`), and `props.config` records every
choice, including the overlap representation actually used.

**Polarization.**
- `:scalar`: one amplitude per scalar mode.
- `:linear`: each scalar mode in x and y (domain needs `:polarization`), with
  the isotropic Kerr coefficients (1, 2/3, 1/3) and anisotropic Raman.
- `:vector`: weak-guidance vector eigenmodes HE, EH, TE, TM built from
  complete LP groups (StepIndex, or GRIN with `mode_basis=:LP`), with
  first-order polarization corrections to β at every dispersion sample.
  `num_modes` counts vector modes (two per scalar LP mode) and must end on a
  complete group. One amplitude per vector mode, no `:polarization` axis;
  `props.modes` is a `VectorModeData` (Cartesian fields, `labels`,
  `vector_to_lp` map with `a_LP = U a_vector`, `delta_beta0`).

**Full-vector modes.** `solve_vector_modes(fiber, material, λ; nmodes,
grid_size, half_width)` solves the full vector eigenproblem (transverse-H
finite differences, subpixel smoothing) for step-index, GRIN, sampled or
callable profiles, returning power-normalized E and H (`VectorFDModes`).
`vector_mode_derivatives` and the `rrule` of `vector_mode_betas` give
dβ/d(core radius, NA, wavelength) by implicit differentiation, and
`exact_step_index_vector_modes` gives exact step-index references. Pass
`mode_solver=:full_vector` (with `polarization=:vector`) to
`compute_fiber_properties` to propagate in these modes.

## 4. Overlap representations

| Representation | Exact | Memory | Use |
|---|---|---|---|
| `SpatialOverlap` (dense `S`) | yes | M⁴ | up to 10–20 modes |
| `NodalOverlap` (quadrature) | yes | Q·M | GRIN (Gauss–Hermite), StepIndex (polar rule), sampled grids (rectangle rule) |
| `VectorNodalOverlap` | yes | 2–3·Q·M | vector modes |
| `MMGNLSECPDecomposition` | to a tolerance | R·M | large real overlaps without a quadrature |

`overlap_representation=:auto` (default) keeps the overlap exact and picks
the faster form: dense `S` for up to 10 GRIN, 16 step-index or 20
custom-profile modes (a dense step costs about 5 ms at 10 modes and grows as
`M⁴`), a quadrature beyond, and never a dense tensor larger than
`overlap_max_tensor_bytes` (default half the memory). Nodal overlaps evaluate
Kerr and Raman locally at the nodes; for GRIN in the Hermite–Gauss or LP basis
they stream over time blocks with threads (`NodalOverlap` is built from a CP
source with `NodalOverlap(cp)` or directly from `(values, weights)`).
Compression: `cp_compress(S; error=1e-3)` (general CP), `cp_compress_tied(S,
rank; target_error)` (symmetric CP with a staged learning-rate schedule).
`nodal_overlap_tensor` and `vector_overlap_tensors` reconstruct dense
references for small systems.

## 5. Parameters and pulses

```julia
MMGNLSEParameters(domain, props; length, alpha=0, gain=0)      # from compute_fiber_properties
MMGNLSEParameters(domain; length, beta, S, n2, omega0,
                  raman=NoRaman(), alpha=0, gain=0, self_steepening=true)
```

- `beta`: `TaylorBeta(coefficients)` with axes `(order, mode, polarization)`
  (orders 0 and 1 are measured from mode 1, which sets the frame), or
  `SampledBeta`.
- `raman`: `NoRaman()`, `AgarwalRaman()` (one response) or
  `AnisotropicRaman()` (isotropic `h_a` and anisotropic `h_b`; the default of
  `Silica()`). The kernels are time samples, biased when dt ≳ 5 fs;
  `BandLimited(AnisotropicRaman())` uses the analytic spectrum instead.
- `alpha`, `gain`: power loss and gain in 1/m, scalars or arrays broadcast to
  `(frequency, mode, polarization, z-samples)`.
- Pulses: `gaussian_pulse(domain, nmodes; peak_power, fwhm, mode=1,
  coefficients, npolarizations, time_offset, omega_offset)`.

## 6. Propagation

```julia
solution = solve_mmgnlse(A0, parameters, dz;
    method=RK4IP(),          # fixed-step interaction picture (default); Tsit5(), Vern9()
    saveat=nothing,          # nothing (final), a spacing, a vector of z, or :steps
    precision=:float64,      # :float32 halves memory and is usually faster
    backend=:cpu)            # :cuda ... with the CUDA extension
```

Accessors: `get_temporal_field`, `get_spectral_field(solution; z, units)`,
`get_spatial_field`, `photon_spectrum`, `photon_number`, `modal_energy`,
`time_axis`, `frequency_axis`, `wavelength_axis`. Observables
(`SpectralPhotonNumber`, `FilterEnergy`, `BinEnergy`, `TemporalMoment`,
`SpectralMoment`, `RatioObservable`, `HomodyneQuadrature`) give `value(obs,
solution)` and the adjoint seed `terminal_condition(obs, solution)`.
Bends: `solve_mmgnlse(...; bend=Macrobend(coupling, curvature_profile))`.
The full-field (3+1D) solvers run on CUDA only.

## 7. Gradients

```julia
adjoint = solve_adjoint(terminal_condition(obs, solution), parameters, dz;
                        forward_solution=solution, parameter_gradients=true)
grad_input = get_spectral_field(adjoint; z=:initial)   # dJ/dconj(Aω(0))
g = get_parameter_gradients(adjoint)                   # g.beta, g.beta_operator, g.alpha, g.gain, g.n2
```

The default `adjoint_mode=:discrete_rk4ip` is the exact adjoint of the RK4IP
steps (it replays checkpointed segments; `checkpoint_stride=:auto`) and uses
the forward step. Gradients use the real pairing `dJ = 2Re⟨λ, δA⟩`.

Design gradients chain the parameter gradients with the dispersion
sensitivity of the fiber:
```julia
dbeta = beta_sensitivity(fiber, Silica(), M; parameter=:core_radius)
dJ_da = sum(g.beta .* dbeta) - parameters.n2 * g.n2 / fiber.core_radius   # GRIN: S ∝ k0 NA/a
``` `adjoint_mode=:continuous` integrates the
continuous adjoint instead, and `get_autodiff_adjoint` is a Zygote reference.

## 8. Quantum noise

`QuantumNoiseModel(; input=CoherentInput(), loss=LossBath(), gain=GainBath(),
raman=RamanBath(temperature_K=300))` is matched to the dynamics: every
positive `alpha` gets a loss reservoir (thermal `occupation`), every positive
`gain` a gain reservoir (`nsp ≥ 1`), and the Raman response a spatially local
phonon bath (multimode, both polarizations or vector components). Set a
source to `nothing` to drop it, knowing the model is then no longer
consistent (loss without its reservoir gives false squeezing). Inputs:
`CoherentInput()`, `ThermalInput(n)`, `ExcessInput(F)` (diagnostic).

**Truncated Wigner ensembles.**
```julia
ensemble = solve_mmgnlse_stochastic(A0, parameters, dz, ntraj;
    noise_model=QuantumNoiseModel(), seed=1, parallel=:auto,
    store=:final,            # :fields, :final or :none (with observables)
    observables=(obs1, obs2))
```
Trajectories run in parallel threads with independent random streams, so
results do not depend on the thread count. Reservoir noise is injected
trapezoidally (half of each step's noise at each end; second order in `dz`).

**Linearized covariance** (bright fields):
```julia
result = quantum_covariance((obs1, obs2), solution; noise_model, efficiency=0.9)
result.covariance; result.sources.raman; result.mean
```
One discrete adjoint per observable contracts every source at the planes
where the ensemble injects it; `by_step=true` adds the per-plane variance
budget. The linearization fails for observables whose mean field vanishes
(an empty mode has a zero photon-number adjoint); use ensembles there.

**Detection.** `photon_statistics(ensemble, filters...; efficiency)` gives
normally ordered count means and covariances (Wigner to normal ordering,
detector partition noise, batch errors). `apply_detection(ensemble, η)` adds
the detector vacuum to stored fields. `HomodyneQuadrature(L; phase)` has
vacuum variance 1/4 for a unit-norm local oscillator.

## 9. Running fast on a CPU

- Threads: start Julia with `-t auto`. Nodal kernels split time blocks across
  threads; ensembles split trajectories (one engine per thread, BLAS/FFTW at
  one thread each).
- `precision=:float32` for forward runs, adjoints and ensembles; covariances
  accumulate in Float64.
- Large GRIN mode sets: the default `:auto` overlap selects the exact
  Gauss–Hermite quadrature (1,035 modes run a 1 m notebook in about 1.3 h on
  an M5 MacBook Pro in Float32). Its adjoint streams the same way, at about
  twice the cost of a forward step.
- Dense overlaps (up to 10–20 modes) are evaluated as matrix products over
  mode pairs (about 5 ms per step at 10 modes).

## 10. Examples and tests

The notebooks in `example_notebooks/` use their own environment and a size
switch, `PP_NOTEBOOK_SIZE = smoke | demo | full`; `run_notebooks.jl` runs them
all and reports times. Tests: `julia -t 4 --project=test test/runtests.jl`
(about 7 minutes); regression references are regenerated with
`julia --project=test test/regression/generate.jl` after intended changes.
