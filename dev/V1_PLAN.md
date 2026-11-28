# v1 plan

This is the working plan for the `v1` branch, which stays local until we decide
to push. `main` and tag `v0.1.0` keep v0 public and unchanged. Corrections and
behaviour changes go into `NEWS.md` as they land.

## Goals

1. **Mac headline.** Most of what the examples show runs on a Mac CPU with
   simple multithreading (one Julia process, `julia -t N`).
2. **Single precision.** The forward solve and the discrete adjoint run in
   Float32 as well as Float64, so the same code suits RTX 5090-class GPUs and
   Apple GPUs.
3. **Speed.**
   - Streaming quadrature kernel and an LP↔HG map in the package.
   - CPU threading policies.
   - Faster adjoints that handle gain/loss and polarization.
   - Staged tied-CP fitting.
   - Automatic choice of overlap representation.
4. **Vector modes.**
   - Weak-guidance vector modes.
   - A full-vector mode solver.
   - Both differentiable with respect to geometry and wavelength.
5. **Quantum noise.**
   - Every loss or gain channel gets its matching noise term (linear loss,
     gain, Raman, detectors), in truncated-Wigner ensembles and in the
     linearized (adjoint) noise analysis.
   - Multimode Raman noise in ensembles, tested.
6. **Smaller and simpler.**
   - Remove redundant code and tracked clutter.
   - Simplify the APIs and the manual.
   - Build a runner that executes smaller versions of the example notebooks
     as tests.
7. **Out of scope:** a CPU full-field port. The CUDA full-field solver stays
   as it is.

## Target layout

| Area | Contents |
|---|---|
| core | grids and units, parameters with an element type `T`, linear operator, fixed-step RK4IP with optional stochastic increments, discrete adjoint with checkpointing and parameter gradients |
| modes | analytic GRIN (HG/LP), step-index LP, scalar FD, weak-guidance vector modes, full-vector FD solver, dispersion fits, sensitivities (∂/∂geometry, ∂/∂λ) |
| overlaps | dense; CP (general and tied, with a staged fit); quadrature (HG separable, polar later, grid rule for sampled modes, vector nodal fields); `:auto` selection |
| kernels | one nonlinear evaluator per representation, each with `rhs!` and `vjp!`, generic in `T` |
| noise | input states, loss, gain, Raman (multimode, Wigner), detectors; truncated-Wigner increments and linearized covariance with per-source contributions |
| execution | threads over time chunks, trajectories or jobs; per-task workspaces; FFTW/BLAS policy; reproducible RNG streams; final-plane or observable-only storage |
| observables, launch, bends, I/O | ported from v0 and simplified |
| ext | CUDA versions of the same evaluators and integrator; one `backend=:cuda` with options instead of four symbols; full field unchanged |

## Work packages, in order

Each package ends with green tests, a commit and a `NEWS.md` entry where
behaviour changes.

0. **Regression harness.** A capability matrix of small, deterministic cases
   with golden outputs from the v1 base: dense, CP (general, tied, separable),
   polarized and component overlaps, three Raman models, loss/gain, sampled
   beta, bends, seeded ensembles, discrete and continuous adjoints, observables,
   fiber construction and CP fits. Every refactor must reproduce it (Float64
   to ~1e-12).
1. **Cleanup.**
   - Delete the legacy API generation (states, systems, models, solvers,
     trajectories, legacy observables/gradients/variance/optimization/
     stochastic, `backend/*`, legacy CUDA kernels). First move the few shared
     pieces (FFT utilities, Raman response and spectrum, noise samplers) into
     the new layout.
   - Remove tracked clutter: `output/`, `tmp/`, `data_analysis/`, the two
     manual PDFs (replaced in package 11).
   - Turn precompilation back on.
2. **Precision.**
   - Forward RK4IP and the discrete adjoint generic in `T ∈ {Float32,
     Float64}` on the CPU; `precision=:float32` on CUDA as well (`:mixed`
     stays).
   - Acceptance: Float64 reproduces the harness. Float32 agrees with Float64
     to the expected single-precision level and passes finite-difference
     checks of the adjoint.
3. **Execution.**
   - `parallel=:auto`; ensembles threaded over trajectories with
     thread-count-independent RNG streams; final-plane or observable-only
     storage; a parameter-sweep map.
   - Acceptance: results identical for 1 and N threads; measured trajectory
     throughput on this Mac against the ten-process benchmark.
4. **Quadrature evaluator.**
   - `QuadratureOverlap`: streaming HG kernel with recursive Raman, a grid rule
     for sampled/FD modes, the LP↔HG map, and a VJP.
   - Acceptance: matches dense/analytic CP to ~1e-12 in Float64; the 1,035-mode
     example runs on this Mac in about 1.3 h or less; finite-difference checks
     of the adjoint pass.
5. **Fast adjoints.**
   - Preallocated discrete replay.
   - VJPs for the symmetric, separable and quadrature kernels.
   - Constant, frequency- and z-dependent gain/loss, and polarization, in the
     fast paths.
   - Parameter gradients: launch, β, overlap nodal fields, gain/loss.
6. **Quantum noise.**
   - Matching noise for loss (vacuum), gain (spontaneous emission), Raman
     (multimode quadrature-node bath), input states and detectors.
   - Truncated-Wigner increments inside RK4IP.
   - Linearized covariance with per-source contributions.
   - Analytic tests: a coherent state through loss stays at shot noise; an
     amplifier gives the textbook Fano factor; thermal consistency; TWA
     against QSA for Kerr and Raman squeezing; multimode Raman bath covariance.
7. **Tied CP and `:auto`.**
   - The staged learning-rate tied fit becomes a supported option.
   - The automatic representation choice follows the rules in
     `studies/v1_design_review_20261128/REPORT.md`: exact by default,
     memory budget, cost model, recorded choice, `autotune`.
8. **Weak-guidance vector modes.**
   - HE/TE/TM/EH from LP × x/y, first-order polarization splitting of β, and
     vector overlaps through quadrature (local vector Kerr/Raman).
   - Acceptance: δβ against the full-vector solver in the weak-guidance limit.
9. **Full-vector mode solver.**
   - Finite-difference vector eigenproblem for arbitrary index profiles.
   - Derivatives with respect to geometry parameters and wavelength by
     implicit differentiation, including degenerate pairs and mode tracking.
   - Acceptance: exact step-index vector modes; finite-difference checks of
     ∂β/∂p and ∂β/∂λ.
10. **API simplification.**
    - Physical problem constructor; launch and projection; detectors and
      statistics; one CUDA backend symbol; a consistent naming pass.
11. **Examples, runner, docs.**
    - Examples as single-source scripts that generate the notebooks, with
      `:smoke` / `:demo` sizes.
    - A runner in the test suite.
    - Demo notebooks executed and timed on this Mac.
    - Rerun of the two Raman-noise examples to quantify the correction.
    - A short manual.
12. **GPU validation** on a rented GPU before release.

## Proposals to confirm when their package starts

- Move the continuous adjoint, the Tsit5 forward solve and the Zygote
  reference into optional extensions. That removes DifferentialEquations and
  Zygote from the core dependencies.
- Rename the module to `FastDifferentiableMMNLO` at release.
