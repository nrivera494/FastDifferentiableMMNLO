# Release notes

## v1.0.0 (in development, branch `v1`)

v0 stays available unchanged, including its known bugs, as tag
[`v0.1.0`](https://github.com/nrivera494/FastDifferentiableMMNLO/tree/v0.1.0).
Every correction that changes numbers relative to v0 is listed under
**Corrections**, with what it affected.

### Corrections (results differ from v0)

- **Raman noise normalization.**
  - v0 built the Raman Langevin spectrum with the factor `2n_th + Θ(ω)`
    (`raman_langevin_spectrum`, `RamanLangevin`).
  - The noise is real, so only the symmetric part of its spectrum acts. That is
    true both in the noise sampler and in the adjoint variance sum, so v0's
    effective factor was `2n_th + 1/2` instead of `2n_th + 1`: **the
    zero-point part of the Raman noise was halved**.
  - The zero-frequency bin was also 0 instead of its finite thermal limit
    `2kT|dIm h_R/dω|/ħ`.
  - The default is now the symmetric (Wigner) spectrum
    `|Im h_R(ω)| coth(ħ|ω|/2kT)`, with the thermal limit at ω = 0.
    `ordering=:legacy` reproduces v0.
  - Affected in v0: the example notebooks `squeezing_spectral_filter` and
    `soliton_jitter` (and the Raman curve of Fig. 2 on the project page), and
    any ensemble run with `RamanLangevin`. The legacy factor is 8 % low at
    2 THz detuning and 39 % low at 13 THz. The thermally dominated jitter case
    changes by about 1 % plus the DC bin.
  - Rerunning the examples (Wigner against `ordering=:legacy`): in
    `squeezing_spectral_filter` the Raman variance of the optimal filter is
    32 % larger (0.0587 against 0.0446 shot-noise units), and the Fano factor
    with Raman noise is 0.2855 (−5.44 dB) instead of the published 0.2671
    (−5.73 dB), which also includes the adjoint correction below;
    `quantum_covariance`, which contracts the bath at the planes where
    ensembles inject it, gives 0.2895. In `soliton_jitter` the Raman jitter
    rises by 0.43 % at every length; the vacuum and Gordon–Haus parts are
    unchanged.

- **Higher-order dispersion coefficients.** `compute_fiber_properties`
  fitted the Taylor coefficients to Float64 samples of β ≈ 1e7 1/m, whose
  rounding (~2e-9 1/m) the fit turned into relative errors of about 3e-7 in
  β3, 5e-4 in β4 and 7e-3 in β5 (25 µm GRIN fiber at 1030 nm; 2e-7, 1e-5 and
  1e-3 for a step-index fiber). The samples of GRIN and step-index fibers and
  the fit are now 128-bit, so these coefficients change by that much (β2 by
  ~1e-8). GRIN coefficients are now exact to rounding; step-index ones keep
  ~1e-6 in β5 from their Float64 Bessel roots. Propagation results change
  negligibly, but finite differences with respect to fiber parameters were
  noise-dominated at nanometre steps (a 2 % error in a core-radius gradient
  check) and are now clean. Sampled `IndexProfile` fibers are unchanged
  (Float64 eigenvalues).

### Changed defaults

- `solve_adjoint` now defaults to `adjoint_mode=:discrete_rk4ip`, the exact
  adjoint of the fixed-step RK4IP forward map:
  - its gradients match finite differences at any step;
  - it costs about half as much as the continuous adjoint;
  - it stays accurate at coarse steps. Step-index squeezing at 250 steps is
    within 5e-5 dB of the 4,000-step result, while the continuous adjoint is
    0.22 dB off.

  It uses the forward step; a different `dz_adj` (as in the v0 notebooks) is
  ignored with a warning. Pass `adjoint_mode=:continuous` for the previous
  behaviour.

  It corrects one published number. The optimal-filter Fano factor of
  `squeezing_spectral_filter` was 0.2159, from the continuous adjoint at
  1 mm steps, which is not converged there (0.2206, 0.2159 and 0.2235 at 2,
  1 and 0.5 mm). The discrete adjoint gives 0.2268 at all three steps and
  matches finite differences of the forward map to 0.1 %. Step-index
  squeezing moves from −7.679 to −7.681 dB.

### Changed behaviour

- **`compute_fiber_properties` chooses the overlap representation**
  (`overlap_representation=:auto`, the new default; v0 always built dense
  `S`). The choice is exact and follows measured step costs (M5 CPU,
  Nt = 1024, 4 threads): dense `S` for up to 10 GRIN, 16 step-index or 20
  custom-profile modes, otherwise a `NodalOverlap` quadrature (Gauss–Hermite
  for GRIN, a new polar rule for step-index LP modes, the sampling-grid
  rectangle rule for custom profiles, which is the same discrete integral as
  dense `S`). Dense is also skipped when `M⁴` values exceed
  `overlap_max_tensor_bytes` (default half the memory). The choice is
  recorded in `config.overlap`; `:dense` restores the v0 behaviour. The GRIN
  and step-index quadratures integrate the analytic modes exactly, so `S`
  differs from the sampled dense tensor by its grid error (1e-6 for GRIN at
  the default grid).
- **Ensembles include distributed quantum noise by default.** v0 ensembles
  added initial noise only, so loss gave false squeezing and multimode Raman
  noise was missing. The v0 keyword `noise=F` keeps its input-only meaning;
  `noise_model=QuantumNoiseModel(loss=nothing, ...)` omits a reservoir
  explicitly. A negative `alpha` (gain without its noise) is rejected when the
  loss reservoir is on. In `step_index_squeezing` the multimode Raman bath at
  300 K moves the long-pass Fano factor from −7.68 dB (input noise only, as
  published) to −5.68 dB (`quantum_covariance`); a 1,000-trajectory matched
  ensemble gives −5.72 ± 0.19 dB. The notebook's 100-trajectory ensembles
  scatter by about ±0.6 dB (−5.30 and −4.29 dB in two runs).
- **Ensemble random streams.** Each trajectory now draws from its own
  stream derived from `seed`, so results do not depend on the thread count.
  The sampled input noise is no longer kept unless `keep_input_noise=true`
  (it was `noise.photon_noise`, which takes gigabytes for large ensembles).
  Seeded ensembles therefore give different, equally valid samples than in
  v0.
- **Distributed noise is injected trapezoidally.** Each step's loss, gain and
  Raman noise is split between its two ends (half at the start, propagated
  through the step, half at the end) instead of entering all at the end.
  End-of-step injection had a first-order error in `dz`, concentrated at the
  fiber ends (1 % at 100 steps in the Kerr-squeezing test); the split is second
  order at the same cost. Saved planes see only the noise generated before
  them.
- **Spatial outputs are `(y, x)`, like the mode fields.**
  `get_spectrally_summed_spatial_intensity`, `get_spatial_field` and
  `get_spatiotemporal_field` (time/frequency × y × x × polarization) used
  `(x, y)`, while `IndexProfile` samples, `mode_fields` and bend weights use
  `(y, x)`. `I[iy, ix]` is now the value at `(x[ix], y[iy])`, so image plots
  take it without `permutedims`; saved-z and trajectory axes follow x. Code
  that transposed the v0 result must drop the transpose. The 1,035-mode
  notebooks keep the `(x, y)` layout of their stored intensity maps and
  transpose when reading or writing them. The experimental full-field solver
  keeps its `(x, y)` grid order. The new `test/spatial_observables.jl` checks
  the order on a rectangular grid with an elliptical core.

### Fixed

- **Bent fibers run on the v1 engine.** With `bend=Macrobend(...)`,
  `solve_mmgnlse` evaluated the nonlinear terms with the v0 reference
  contractions on every step, bent or straight. Straight steps are now engine
  steps, and bent steps call the engine's evaluator inside the mode-mixing
  RK4IP step: 4.6 ms per step for 10 dense GRIN modes at Nt = 1,024 (about
  0.6 s before, on a busy machine), and quadrature overlaps work with bends
  (21 GRIN modes, 3.7 ms per step). Results agree with the ODE reference.
- **`beta_sensitivity` at high orders.** Its derivative samples are now 128-bit
  like the β samples, and the step-index `du/dV` is the closed form
  `(u/V)(1 − K_l²/(K_{l−1} K_{l+1}))` instead of central differences of the
  characteristic equation (1e-10 relative noise). Against finite differences
  of the rebuilt fiber it agrees to 1e-9 at every order for GRIN fibers (β5 was
  2e-3 off) and to 1e-4 through β4 for step-index fibers (β4 and β5 were 40 %
  and 110 % off).
- **Matched noise with compressed overlaps** (found while porting the
  notebooks; never released). `quantum_covariance` and the default, matched
  ensembles rejected `cp_compress` results, whose factors are complex, and
  tied fits with negative weights, so the v0 call
  `solve_mmgnlse_stochastic(field, parameters_cp, dz, n)` failed. The Raman
  bath now uses the real part of the reconstructed tensor and accepts
  departures from a real, positive pair matrix within the compression error;
  at error 1e-3 the Raman variance is within 1e-5 (CP) and 5e-4 (tied CP) of
  the dense tensor's.
- **Custom-profile (finite-difference) modes were not reproducible inside
  degenerate groups.** Arpack started from a random vector, so repeated
  builds rotated degenerate pairs (LP₁₁ and so on) differently and their
  overlaps and β fits changed between runs. The solve now starts from a fixed
  vector, so identical inputs give identical modes; signs and pair
  orientations can still change under rounding-level changes (see Known
  issues).
- **Step-index fibers with very large V crashed.** `besselkx` overflows
  (AmosException) for high azimuthal orders near cutoff, which the LP root
  scan meets for V ≳ 60 (for example 105 μm, NA 0.22 at 1030 nm). Bessel-K
  ratios are now evaluated in the log domain with the small-argument form
  where `besselkx` overflows.
- **Step-index fibers with large V returned spurious LP modes.** For high
  azimuthal orders both terms of the LP characteristic function underflow to
  exactly zero near `u = 0`, and the root scan accepted those zeros as roots
  (`u ≈ 1e-10 V`), which sorted first. `compute_fiber_properties` then built
  wrong modes, for example LP₃₄,₁… instead of LP₀₁… for a 105 μm, NA 0.22
  fiber at 1550 nm (V ≈ 47). Only genuine sign changes are now accepted. This
  affected v0.
- `MMGNLSEParameters(...; S=x)` with an unsupported `x` raised a
  `StackOverflowError`; it now raises an `ArgumentError` naming the type.
- The legacy CP nonlinear term referred to an undefined variable in its
  anisotropic-Raman branch. It now raises an `ArgumentError` pointing to
  `solve_mmgnlse`.

### Added

- **Single precision on the CPU.** `solve_mmgnlse(...; precision=:float32)`
  runs the RK4IP forward solve in Float32 (state, operators and overlap).
  The discrete adjoint replays such a solution in Float32; with
  `initial_field`, pass `precision`.
  - On the regression fixtures (dense, general and tied CP, polarized,
    loss/gain, three Raman models), fields and adjoint gradients agree with
    Float64 to 2–6e-7.
  - The Float32 gradient matches a Float64 finite difference to 1e-4.
  - Not yet in Float32: CUDA (`:mixed` remains), Tsit5, the continuous
    adjoint, bends, and the dedicated scalar CP kernels. Float32 CP runs use
    the general CP path until the fast kernels become precision-generic.

- **One in-place RK4IP engine** for the forward solve and the discrete
  adjoint. Each step reuses preallocated stage buffers and cached half-step
  propagators.
  - The dedicated scalar CP kernels (tied symmetric, separable HG) now also
    apply with loss and gain; they used to fall back to the general path.
  - The discrete adjoint now replays the forward map with the same kernels
    as the forward solve.

- **`NodalOverlap`**: an overlap given by real mode values `V` at spatial
  nodes and node weights `w`, `S[l,m,n,p] = Σ_q w_q V_lq V_mq V_nq V_pq`.
  - What it covers: an exact quadrature of real modes, a tied real CP
    (`NodalOverlap(cp)`), or a fitted positive rule.
  - How it is evaluated: the Kerr and Raman terms are local at the nodes, for
    one polarization or x/y with the package's isotropic coefficients.
  - Forward solve and discrete adjoint have hand-derived VJPs and work in
    Float32 or Float64. Tsit5 and the continuous adjoint use allocating
    fallbacks.
  - Tests: it matches the dense tensor built from the same nodes to 1e-12
    forward and 1e-11 in the adjoint, under all three Raman models.
  - It is the base for the fast quadrature kernel, vector modes and the
    multimode Raman noise bath. CUDA does not support it yet.

- **Streaming Hermite-Gauss quadrature.**
  `compute_fiber_properties(GRIN(...), ...; mode_basis=:HG, overlap_representation=:quadrature)`
  returns the exact Gauss-Hermite rule (order 2g+1) as a `NodalOverlap` with a
  separable transform. With `mode_basis=:LP`, the same rule is rotated into
  the LP modes inside each mode group: an orthogonal, block-diagonal map from
  the package's sampled LP and HG fields. A partial last group maps onto the
  whole HG group, so the rule stays exact. The rotated rule matches dense LP
  overlaps to 1e-8 (the grid's truncation error) and runs through the
  streaming kernel. For one polarization, a long enough window and a
  silica-type Raman model, the solver then uses a streaming evaluator:
  - cache-sized time blocks;
  - an exact recursive Raman filter, equal to the FFT filter to rounding;
  - threads over time chunks.

  It matches the analytic CP kernels to 1e-11 forward and 1e-10 in the
  adjoint. Its VJP uses the full-array nodal evaluator. Measured on an M5
  MacBook Pro:
  - 105 modes, Nt 16384: 10.0 ms (Float32) and 16.8 ms (Float64) per nodal
    stage with 4 threads.
  - 1,035 modes, Nt 8192: 421 ms per RK4IP step in Float32 with 10 threads, so
    1 m at 100 µm steps takes about 1.2 h. Setup takes 1.5 s.

- **Parallel ensembles.** `solve_mmgnlse_stochastic` runs trajectories on
  `Threads.nthreads()` workers (`parallel=:auto | :trajectories | :serial`).
  Each worker has its own engine with single-threaded FFTW, BLAS and nodal
  kernels. Storage options:
  - `store=:fields` keeps every saved plane;
  - `store=:final` keeps only the last plane;
  - `store=:none` with `observables=(...)` keeps only the values, an array
    `observables × planes × trajectories`.

- **Matched quantum noise in ensembles** (`noise_model=QuantumNoiseModel()`,
  the new default). Each reservoir applies wherever its deterministic
  process is present:
  - `LossBath(occupation)` for every positive `alpha`;
  - `GainBath(nsp)` for every positive `gain`;
  - `RamanBath(temperature_K)` for the Raman response. This multimode,
    spatially local phonon bath covers one polarization or x/y with the
    anisotropic channels. It is built from the nodes of a positive
    quadrature or from the positive factorization of a dense overlap, and
    applied once per step as a norm-conserving Cayley (Stratonovich) update.

  Input states are `CoherentInput`, `ThermalInput` or `ExcessInput`. Tests
  against exact Gaussian channels:
  - coherent light through any loss stays at shot noise;
  - the amplifier variance is `G − 1/2` (plus `nsp`);
  - a thermal bath is stationary;
  - competing gain and loss reach the analytic steady state.

  The Raman bath reproduces the overlap tensor (1e-12 / 1e-10), conserves
  photon number per step (< 1e-9) and reduces to the scalar spectrum for one
  mode. Spontaneous Raman scattering from a CW pump into an empty second mode
  matches `(n_th + 1)(exp(ρL) − 1)` (Stokes) and `n_th (1 − exp(−ρL))`
  (anti-Stokes) at 0 K and 300 K.

- **Linearized quantum covariance**, `quantum_covariance(observables,
  forward; noise_model, efficiency, by_step)`. One discrete adjoint per
  observable (sharing the checkpointed forward replay) contracts every source
  of the noise model (input, loss, gain, multimode Raman, detector vacuum)
  at the planes where the ensemble injects it, so it is the bright-field limit
  of `solve_mmgnlse_stochastic` with the same step. Returns a
  `QuantumCovariance` with the total, the split by source and, with
  `by_step=true`, the per-plane variance budget. Covariances accumulate in
  Float64 for Float32 forward solutions. Tests:
  - exact linear channels (loss, gain with `nsp`, thermal bath) to 1e-12;
  - CW Kerr squeezing with loss against the closed form (eq. 27 of the design
    notes) to 1e-5, converging at second order in `dz`;
  - the Raman contraction equals the injection map increment by increment
    (1e-10) for one and two polarizations;
  - dense and nodal overlaps agree (1e-8); Float32 agrees to 2e-3;
  - 6,000–12,000-trajectory ensembles (Kerr with loss; Kerr, Raman and loss in
    two modes) agree within five standard errors.
- **Gradients of the noise**, `noise_gradient(observable, forward;
  noise_model, efficiency, parameter_gradients, kick)`. The gradient of the
  linearized variance (the `quantum_covariance` number, every source
  included) with respect to the initial field and, with
  `parameter_gradients=true`, β (Taylor and per frequency), α, gain (z-constant
  profiles) and n2; the mean and its gradients come with it, so Fano factors
  and signal-to-noise ratios are differentiable. Method: each noise increment
  is replaced by the deterministic kick it pairs with in the adjoint
  (`ε C_k λ_k`; for the multiplicative Raman bath `ε M_k(u) K_k R_k`), so the
  variance is the first-order response of the observable to the kicks and its
  gradient is `(∇Õ(+ε) − ∇Õ(−ε))/ε` from two adjoints of kicked runs, which
  carry the field dependence of the Raman noise. Explicit terms are added
  where a noise strength depends on a parameter (Raman bath ∝ 1/n2;
  loss/gain reservoir rates). Cost: one forward and adjoint that store every
  plane plus two kicked forward and adjoint pairs; three trajectories of
  memory (guarded by `max_bytes`); RK4IP, Float64, CPU, no bends. Tests
  (`test/noise_gradient.jl`): variance and sources equal `quantum_covariance`
  to 1e-12; gradients with respect to the input field, β2, β3, n2, α and gain
  match Richardson-extrapolated finite differences of `quantum_covariance` to
  1e-6 (single mode with Raman, with loss and gain, with a detector on a
  homodyne quadrature, two coupled modes on a nodal overlap, an
  interferometer port).
- **`CombinedPhotonNumber(coefficients; filter)`** observable: the photon
  number of a linear combination of modes and polarizations, such as one port
  of an interferometer whose arms are propagated as modes that do not
  interact (a diagonal overlap). Its linearized variance from one two-mode
  run equals the sum over two separate single-mode arms (1e-9, tested).
- **Weak-guidance vector modes**, `compute_fiber_properties(fiber, material,
  num_modes; polarization=:vector)` for `StepIndex` and `GRIN` (LP basis).
  Complete LP groups map onto HE, EH, TE and TM modes (Snyder–Young
  convention, stored LP signs recovered by overlap) with first-order
  polarization corrections to β at every dispersion sample: closed forms for
  step-index and parabolic GRIN, reproducing independent values for the
  105 μm, NA 0.22 fiber to 3e-6 (TE₀₁ 0, HE₂₁ −0.2178, TM₀₁ −0.4176 m⁻¹) and
  the exact Maxwell splittings to 0.1–0.5 %. One
  amplitude per vector mode (no `:polarization` axis); `VectorModeData` holds
  the Cartesian fields and the orthogonal LP×x/y map.
- **Full-vector mode solver**, `solve_vector_modes(fiber, material, λ;
  nmodes, grid_size, half_width)`: the Fallahkhair–Li–Murphy transverse-H
  finite-difference formulation with tensor subpixel smoothing (exact
  circle–cell fractions, so β is smooth in the core radius), shift-invert
  Arpack, power-normalized E and H (all three components) and a power Gram
  check. It works for `StepIndex`, `GRIN`, `IndexProfile` and callable
  `n(x, y, λ)`. Against the exact HE/EH/TE/TM step-index roots
  (`exact_step_index_vector_modes`) the effective index converges at second
  order (for example 2.6e-5 → 1.6e-5 from a/32 to a/43 at NA 0.45).
  **Differentiable:** `vector_mode_derivatives` gives dβ/d(core radius, NA,
  wavelength) by implicit differentiation with left eigenvectors and
  degenerate-group perturbation theory (1e-7–1e-8 against finite differences
  of the full solver on the same grid), and `vector_mode_betas` has a
  ChainRules `rrule` (Zygote gradients agree to 1e-10).
  `compute_fiber_properties(...; polarization=:vector, mode_solver=:full_vector)`
  samples the dispersion with full-vector solves on one grid and builds a
  three-component `VectorNodalOverlap` with `(n/n_ref)²` weights; propagation,
  adjoints, ensembles and `quantum_covariance` run on it. Built in a separate
  worktree by a sub-agent and merged. Limits: uniform grids, bound modes only
  (no PML), the square grid splits HE₂₁ pairs at first order in the cell size.
- **`VectorNodalOverlap`**: vector modes on quadrature nodes (two or three
  Cartesian components, real or complex), with the isotropic Kerr tensor and
  both Raman channels (`h_a`, `h_b`) evaluated locally and their analytic
  VJP. It equals the dense Kerr and Raman tensors of the design notes
  (`vector_overlap_tensors`, 1e-11), gives the 2/3 (Kerr) and 7/8 (Raman)
  circular-polarization coefficients, reproduces LP×x/y propagation when the
  splitting is zero (1e-11), HE–EH beating and nonlinear polarization
  rotation. The Raman bath, ensembles and `quantum_covariance` support it.
  GRIN uses the exact Gauss–Hermite nodes; step-index a polar product rule.
- **Parameter gradients from the discrete adjoint.**
  `solve_adjoint(...; parameter_gradients=true)` accumulates dJ/dβ (Taylor
  coefficients, including the frame of mode 1, and per frequency bin),
  dJ/dα, dJ/dgain (z-constant profiles) and dJ/dn2 in the same reverse sweep
  (`get_parameter_gradients`). They agree with finite differences to 2e-4
  (β) and 1e-6 (α, gain, n2), and chain with mode-solver derivatives so an
  observable can be differentiated with respect to fiber geometry and
  wavelength.
- **Dense overlaps are evaluated as pair-channel matrix products.** The
  Kerr and Raman terms of a dense `S` (one or two polarizations) are one GEMM
  per term over the `M²` pair channels `A_c conj(A_d)`, with an analytic VJP,
  instead of an `M⁴` loop over time slices: 0.4, 1.7 and 5.3 ms per RK4IP step
  at 3, 6 and 10 modes against 2.2, 35 and 280 ms before (Nt = 1024). It
  matches the reference contraction to 1e-12 (VJP 1e-11).
- **`MMGNLSECPDecomposition(nodal)` and `cp_compress(nodal)`**: the exact
  tied CP of a `NodalOverlap` (weights and node values), for CP-only backends
  such as the CUDA kernels, and its compression. Code that called
  `cp_compress(props.S)` on many-mode GRIN properties keeps working now that
  `props.S` is a quadrature. CUDA backends reject nodal and vector overlaps
  with a message naming this conversion (they take dense or CP overlaps).
- **`cp_compress_tied(S, rank; schedule, target_error)`**: supported staged
  tied-CP fit (learning-rate restarts warm-started from the previous stage),
  which passes the single-rate plateau; reports the achieved error.
- **Streamed adjoint for the Hermite–Gauss nodal kernel.** The VJP of the
  streaming evaluator (GRIN quadrature, HG or LP basis) now streams too: pass 1
  projects the field and the cotangent through the sum-factorized transforms
  and runs the causal Raman recursion, pass 2 runs the same recursion backward
  in time (the transpose of a causal filter) and back-projects, with the same
  time chunks and threads as the forward. It replaces a full-array fallback
  with dense `M × Q` node tables: 32 vs 62 ms per VJP at 105 modes and 67 vs
  199 ms at 300 modes (Float64; 36 vs 129 ms in Float32), about twice the
  forward cost, and it matches the full-array VJP to 1e-11.
- **`beta_sensitivity(fiber, material, num_modes; parameter)`**: derivative
  of the fitted `TaylorBeta` coefficients with respect to the core radius or
  NA of `GRIN` and `StepIndex` fibers (scalar and weak-guidance vector modes):
  analytic for GRIN, the implicit derivative of the characteristic equation
  for step-index. With the adjoint's parameter gradients, an observable's
  derivative with respect to the GRIN core radius (β and the exact `k0 NA/a`
  scaling of the overlap) matches a Richardson-extrapolated finite difference
  of the whole pipeline (rebuild the fiber, propagate) to 2e-5.
- **`BandLimited(raman)`**: Raman kernels from the analytic spectra of the
  oscillator and boson-peak responses at the grid frequencies (exact `∫h`,
  exact resolved response), instead of time samples; agrees with the sampled
  kernels on fine grids (5e-3 below 25 THz at dt ≈ 0.5 fs) and removes their
  coarse-grid bias. Runs through the FFT nodal path (the streaming recursion
  is exact for sampled kernels only).
- **`MMGNLSEParameters(domain, props; length, alpha, gain)`** builds the
  parameters from `compute_fiber_properties` output (β, overlap, `n2`,
  carrier, Raman model) and checks the domain against its polarization.
- **`HomodyneQuadrature(local_oscillator; phase)`** observable,
  `Re(exp(−iφ) Σ conj(L) B)` in photon units (vacuum variance 1/4).
- **Detection.** `photon_statistics(ensemble, filters...; efficiency)` gives
  normally ordered photon-count means and covariances from a Wigner ensemble,
  including detector partition noise, with batch standard errors.
  `apply_detection(ensemble, efficiency)` passes stored fields through a lossy
  detector with fresh vacuum.

- **PDF manual with worked examples.** `docs/MANUAL.pdf` has two parts: the
  reference (`docs/MANUAL.md`) and 16 worked examples (`docs/EXAMPLES.md`),
  complete scripts that mirror the notebooks (squeezing by spectral
  filtering, soliton jitter, OM4-type GRIN, birefringence, many-mode GRIN,
  ensembles, CP compression) and other common tasks (pulse shaping by
  gradient ascent, design gradients, amplifier noise figure, quadrature
  squeezing, custom index profiles, bends, vector modes, launching a
  free-space beam). Each example and the quick start end with a short PyPlot
  script and its figure (`docs/figures`). `docs/run_examples.jl` runs every
  example and, in an environment with PyPlot such as the notebooks', redraws
  the figures; `docs/build_pdf.jl` rebuilds the PDF with LuaLaTeX from the two
  Markdown files.

### Added (previously only on unpublished branches)

- Macrobend coupling `Q(z, ω)` (`BendCoupling`, `Macrobend`, curvature
  profiles), on CPU and CUDA.
- Fast CPU kernels for scalar spatial CP overlaps, chosen automatically:
  - `:symmetric` for tied real factors;
  - `:separable` for the analytic GRIN Hermite–Gauss quadrature.
- `compute_fiber_properties(...; overlap_representation=:analytic_quadrature_cp)`.
- `MMGNLSEParameters(...; self_steepening=true|false)`.
- Stochastic ensembles that store only the input and final planes
  (`terminal_only=true`).

### Examples

- The notebooks have their own environment (`example_notebooks/Project.toml`,
  with the package as a path dependency) and a size switch,
  `PP_NOTEBOOK_SIZE = smoke | demo | full`. `run_notebooks.jl` runs them as
  scripts or through Jupyter and writes `run_report_<size>.md` with times and
  each notebook's `RESULT` lines; `executed_demo/` and `executed_full/` keep
  executed copies.
- `cpu_versions/` has CPU versions of the five GPU examples: the exact
  Gauss–Hermite quadrature with the streaming kernel and Float32 for the GRIN
  ones (1,035 modes, 1 m in 1.3 h on an idle M5), a grid-rule `NodalOverlap`
  for the modal half of `full_field_vs_cp` (the full-field solver stays
  CUDA-only), the tied CP for the 30-mode soliton, and parallel ensembles.
- Notebook changes: v0-style input-only ensembles pass `noise=1`, adjoints use
  the forward step, compression asks for `overlap_representation=:dense`,
  the OM4 launch phases are seeded, and the birefringent example runs its
  adjoint on the same step grid as automatic differentiation. Its v0 remark
  that the two agree for x but not y came from `saveat=0.1`, which added
  short steps to the forward grid; on one grid they agree to 1e-11.
- `full_field_vs_cp` (GPU and CPU versions) gives its grid eigenmodes a
  reproducible gauge. The launch puts amplitudes on modes 6–15, but the modes
  came from Arpack with the largest sample made positive: the orientation
  inside the exactly degenerate pairs of the square grid and, for most modes,
  the sign (their maxima of opposite sign agree to ~1e-13) were decided by the
  start vector and rounding. Two solves on one machine disagreed on 8 of the
  10 launched modes, so the launch depended on the machine. Degenerate pairs
  are now split into modes even and odd under y → −y and every sign follows a
  fixed probe; two start vectors give the same basis to 4e-15. The saved GPU
  spectra (`benchmark_data/full_field_versus_modal`) come from the old launch,
  which was not saved. The GPU notebook's printout of modes 1–3 and 148–150
  matches this code's basis in pair orientation (both runs start Arpack from
  one vector) but not in all signs and pair orders, so that launch is one of
  256 distinguishable sign and order choices for modes 7–14. At full size, CPU
  runs in two valid bases differ by 14 % (mode-summed spectrum) and 21 %
  (group spectra), as much as each differs from the GPU results (5–10 %,
  13–20 %), while those agree with each other to 3–9e-4. The broadening agrees
  (mean wavelength within 2 nm, rms width within 7 %). The one-to-one check is
  open (see Known issues).

### Known issues

- **Sampled Raman kernels are biased on coarse time grids.** The default
  kernels are time samples of the response, so their spectrum departs from
  the model when the oscillation (period 2πτ₁ ≈ 77 fs) is under-resolved: for
  `AnisotropicRaman` the discrete `H_a(0)` is 0.256 at dt ≈ 31 fs (instead of
  0.75), 0.748 at 2 fs and 0.7499 at 0.5 fs, which biases the total Raman DC
  response and hence the effective nonlinearity on coarse grids. This is the
  v0 behaviour and stays the default; results at dt ≲ 3 fs are unaffected at
  the percent level. `raman=BandLimited(AnisotropicRaman())` (new) uses the
  analytic spectrum at the grid frequencies instead, exact on any grid.
- **Finite-difference mode signs are decided by rounding in symmetric
  fibres.** `compute_fiber_properties` on an `IndexProfile` makes the largest
  sample of each mode positive and keeps degenerate pairs as Arpack returns
  them. When symmetry gives a mode maxima of opposite sign, rounding picks the
  sign, and it also picks the orientation of degenerate pairs: scaling a
  circular core's index step by 1 + 1e-12 flips modes 2 and 4 and swaps the
  pair 8–9. `solve_vector_modes` fixes degenerate pairs by mirror symmetry but
  uses the same sign rule (mode 5 flips when the core radius changes by
  1e-12). Launch coefficients and per-mode complex amplitudes on such modes can
  therefore change between machines and under negligible parameter changes;
  propagation constants, sums over degenerate groups and launches built by
  projecting a field are unaffected.
- **`full_field_vs_cp`: the CPU–GPU comparison is not yet one-to-one.** The
  saved GPU spectra come from a launch that was not saved (see Examples). To
  settle it, rerun the GPU notebook with the reproducible gauge (about 25–40
  min on an H100), or propagate the 256 candidate launches on the CPU (19 min
  each at the notebook's step) and keep the one that matches the GPU results
  to about 1e-3.

### Removed

- **The older API generation.** This covers:
  - `PulseState`, `PropagationModel`, `RK4IPSolver`, `PulsePropagationProblem`
    and `solve(problem)`;
  - the `backend/` propagation stack, and the legacy `gaussian_pulse(grid; …)`
    and `sech_pulse`;
  - the CPU and CUDA kernels built on the old `Fiber`/`Simulation` types.

  The MMGNLSE interface (`compute_fiber_properties`, `MMGNLSEParameters`,
  `solve_mmgnlse`, `solve_adjoint`, …) did not depend on it. Use `v0.1.0` for
  the old interface.
- **The old generation's noise and analysis tools:** `stochastic_solve` with
  `ShotNoise`, `RamanLangevin` and `GainLangevin`; `VarianceObjective`;
  `fano_factor`; `QuadratureObservable`, `ProjectedEnergy` and
  `ProjectedPhotonNumber`; `gradient`/`optimize` and the Optim adapter.
  - v1 replaces them with the multimode noise layer of the MMGNLSE interface
    (loss, gain and Raman reservoirs, detectors; see Added); v0's
    distributed-noise ensembles were single-mode only.
  - `raman_langevin_spectrum` and the Raman noise samplers are kept.
- **Tracked build outputs** (`output/`, `tmp/`) and the two manual PDFs,
  replaced by the shorter `docs/MANUAL.md`. The CP data-analysis notebook
  moved to `example_notebooks/figure_analysis/`.

### Packaging

- Precompilation is enabled again; it had been disabled because of method
  overwrites in the removed layer. Loading the package takes 1.9 s instead of
  5–6 s.
- Removed dependencies:
  - PyPlot, LsqFit and NPZ were never used.
  - Optim and DelimitedFiles were only used by the removed layer.
  - ForwardDiff is now a test-only dependency.

  The examples will get their own environment.
- Every dependency now has a `[compat]` bound; Julia 1.12 is required.
- Removing the old generation took `src/` plus `ext/` from 27,082 to 20,391
  lines (24,918 at `v0.1.0`, without the bend code and scalar kernels); the
  v1 additions above (quantum noise and covariance, vector and full-vector
  modes, dense and streamed kernels, gradients) bring it to 25,534.
