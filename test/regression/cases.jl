# Regression capability matrix for the v1 refactors.
#
# Each case is a small, deterministic calculation through the public API (plus
# a few internal entry points that the refactors must preserve). `generate.jl`
# stores the outputs of every case; `test/regression.jl` recomputes them and
# compares. A refactor that is meant to leave the physics unchanged must
# reproduce these numbers to the stated tolerance. When a change is meant to
# alter them (a bug fix, a different RNG stream), regenerate the references in
# the same commit and record the reason in NEWS.md.

using LinearAlgebra
using Random
using PulsePropagation

const _RG = PulsePropagation

"""Small physical fixture: `nm` modes, `np` polarizations, tied real CP factors."""
function regression_fixture(; nt=64, nm=3, np=1, rank=5, raman=AnisotropicRaman(),
                            cp=false, alpha=0.02, gain=0.01, length_m=4e-3,
                            peak_power=2e3, self_steepening=true, beta=nothing)
    grid = TimeGrid(nt, 4.0)
    dofs = np == 2 ? degrees_of_freedom(:time, :space, :polarization) :
           nm > 1 ? degrees_of_freedom(:time, :space) :
                    degrees_of_freedom(:time)
    domain = MMGNLSEDomain(dofs, grid)
    rng = MersenneTwister(312)
    factor = 0.2 .+ rand(rng, nm, rank)
    weights = fill(1e10 / rank, rank)
    compressed = MMGNLSECPDecomposition(weights, ntuple(_ -> copy(factor), 4);
        layout=:spatial, nmodes=nm, npolarizations=np, relative_error=0.0)
    dense = zeros(nm, nm, nm, nm)
    for i in 1:nm, j in 1:nm, k in 1:nm, l in 1:nm, r in 1:rank
        dense[i, j, k, l] += weights[r] * factor[i, r] * factor[j, r] *
                             factor[k, r] * factor[l, r]
    end
    if beta === nothing
        coefficients = zeros(4, nm, np)
        for m in 1:nm, p in 1:np
            coefficients[:, m, p] .= (0.03 * (m - 1) + 0.01 * (p - 1),
                                      0.002 * (m - 1), -0.02, 1e-4)
        end
        beta = TaylorBeta(coefficients)
    end
    parameters = MMGNLSEParameters(domain; length=length_m, alpha, gain, beta,
        S=cp ? compressed : dense, n2=2.3e-20, omega0=2pi * 193.4, raman,
        self_steepening)
    initial = zeros(ComplexF64, nt, nm, np)
    t = time_axis(grid)
    for m in 1:nm, p in 1:np
        initial[:, m, p] .= sqrt(peak_power / (nm * np)) .*
            exp.(-((t .- 0.03 * (m - 1)) ./ 0.32) .^ 2) .*
            exp.(0.17im .* t .+ 0.2im * m * p)
    end
    return parameters, initial
end

_rg_terminal(initial; seed=194) = normalize(randn(MersenneTwister(seed),
                                                  ComplexF64, size(initial)))

function _rg_forward(parameters, initial; dz=5e-4, kwargs...)
    solution = solve_mmgnlse(initial, parameters, dz; kwargs...)
    return Dict("fields" => solution.fields, "z" => collect(solution.z))
end

function _rg_adjoint(parameters, initial; dz=5e-4, mode=:discrete_rk4ip,
                     units=:power)
    forward = solve_mmgnlse(initial, parameters, dz; saveat=:steps)
    adjoint = solve_adjoint(_rg_terminal(initial), parameters, dz;
                            forward_solution=forward, adjoint_mode=mode, units)
    return Dict("initial_cotangent" => get_spectral_field(adjoint; z=:initial),
                "final_fields" => forward.fields[:, :, :, end])
end

_rg_reconstruct(cp) = _RG.cp_reconstruct_mmgnlse(cp)

function _rg_fiber(fiber, nmodes; kwargs...)
    props = compute_fiber_properties(fiber, Silica(), nmodes; beta_order=3,
                                     dispersion_span=8.0, kwargs...)
    S = props.S isa MMGNLSECPDecomposition ? _rg_reconstruct(props.S) :
        spatial_overlap(props)
    return Dict("beta" => _RG._beta_values(props.beta), "S" => S,
                "beta0" => collect(propagation_constants(props)))
end

"""Return `name => (run, rtol)` pairs. `run()` returns a Dict of arrays."""
function regression_cases()
    cases = Pair{String,Tuple{Function,Float64}}[]
    add!(name, run; rtol=1e-9) = push!(cases, name => (run, rtol))

    # Forward propagation.
    for (label, raman) in (("kerr", NoRaman()), ("agarwal", AgarwalRaman()),
                           ("anisotropic", AnisotropicRaman()))
        add!("forward/scalar_$label", () -> _rg_forward(
            regression_fixture(; nm=1, raman)...))
        add!("forward/dense3_$label", () -> _rg_forward(
            regression_fixture(; nm=3, raman)...))
        add!("forward/cp3_general_$label", () -> _rg_forward(
            regression_fixture(; nm=3, raman, cp=true)...))
        add!("forward/polarized_dense_$label", () -> _rg_forward(
            regression_fixture(; nm=2, np=2, raman)...))
        add!("forward/polarized_cp_$label", () -> _rg_forward(
            regression_fixture(; nm=2, np=2, raman, cp=true)...))
    end
    # alpha = gain = 0 with tied real factors selects the symmetric kernel.
    add!("forward/cp3_symmetric_kernel", () -> _rg_forward(
        regression_fixture(; nm=3, cp=true, raman=AgarwalRaman(),
                           alpha=0, gain=0)...))
    add!("forward/dense3_tsit5", () -> _rg_forward(
        regression_fixture(; nm=3, raman=AgarwalRaman())...; method=Tsit5()))
    add!("forward/dense3_saveat_steps", () -> _rg_forward(
        regression_fixture(; nm=3, raman=AgarwalRaman())...; saveat=:steps))
    add!("forward/dense3_no_self_steepening", () -> _rg_forward(
        regression_fixture(; nm=3, raman=AgarwalRaman(),
                           self_steepening=false)...))
    add!("forward/dense2_zgain", () -> begin
        nt, nm = 64, 2
        gain = zeros(nt, nm, 1, 5)
        for z in 1:5, m in 1:nm
            gain[:, m, 1, z] .= 0.05 * z .* exp.(-((1:nt) .- 30) .^ 2 ./ 200) .+ 0.01m
        end
        _rg_forward(regression_fixture(; nm, gain, alpha=0.01)...)
    end)
    add!("forward/dense2_sampled_beta", () -> begin
        nt, nm = 64, 2
        omega = frequency_axis(TimeGrid(nt, 4.0))
        values = zeros(nt, nm)
        for m in 1:nm
            values[:, m] .= 5.8e6 + 0.03m .+ 0.002m .* omega .-
                            0.01 .* omega .^ 2 .+ 2e-5 .* omega .^ 3
        end
        _rg_forward(regression_fixture(; nm, beta=SampledBeta(omega, values))...)
    end)

    # Adjoints.
    add!("adjoint/dense3_discrete", () -> _rg_adjoint(
        regression_fixture(; nm=3, raman=AgarwalRaman())...))
    add!("adjoint/dense3_continuous", () -> _rg_adjoint(
        regression_fixture(; nm=3, raman=AgarwalRaman())...; mode=:continuous))
    add!("adjoint/polarized_cp_discrete", () -> _rg_adjoint(
        regression_fixture(; nm=2, np=2, cp=true)...))
    add!("adjoint/dense3_discrete_photon", () -> _rg_adjoint(
        regression_fixture(; nm=3, raman=AgarwalRaman())...; units=:photon))
    add!("adjoint/scalar_autodiff", () -> begin
        parameters, initial = regression_fixture(; nm=1, raman=AgarwalRaman(),
                                                 length_m=1e-3)
        filter = exp.(-((1:64) .- 34) .^ 2 ./ 50)
        observable = SpectralPhotonNumber(; filter)
        cotangent = get_autodiff_adjoint(observable, initial, parameters, 2.5e-4)
        Dict("initial_cotangent" => cotangent)
    end; rtol=1e-8)

    # Seeded ensemble (initial vacuum noise only).
    add!("stochastic/dense2_seeded", () -> begin
        parameters, initial = regression_fixture(; nm=2, raman=AgarwalRaman())
        ensemble = solve_mmgnlse_stochastic(initial, parameters, 5e-4, 3; seed=7)
        Dict("fields" => ensemble.fields)
    end)

    # Observables on one forward solution.
    add!("observables/dense3", () -> begin
        parameters, initial = regression_fixture(; nm=3, raman=AgarwalRaman())
        solution = solve_mmgnlse(initial, parameters, 5e-4)
        filter = exp.(-((1:64) .- 36) .^ 2 ./ 40)
        out = Dict{String,Any}()
        for (name, observable) in (
                "photons" => SpectralPhotonNumber(; filter),
                "photons_mode2" => SpectralPhotonNumber(; filter, modes=[2]),
                "filter_energy" => FilterEnergy(; filter),
                "temporal_centroid" => TemporalCentroid(),
                "spectral_centroid" => SpectralCentroid(),
                "ratio" => RatioObservable(SpectralPhotonNumber(; filter),
                                           SpectralPhotonNumber(; filter=ones(64))))
            out[name*"/value"] = [value(observable, solution)]
            out[name*"/terminal"] = terminal_condition(observable, solution)
        end
        out["photon_spectrum"] = photon_spectrum(solution)
        out["modal_energy"] = modal_energy(solution)
        out["photon_number"] = [photon_number(solution)]
        out
    end)

    # Fibers, modes, overlaps.
    grin = GRIN(lambda0=1.064e-6, core_radius=26e-6, NA=1.47 * sqrt(2 * 8.8e-3))
    add!("fiber/grin_hg6", () -> _rg_fiber(grin, 6; mode_basis=:HG,
        grid_size=65, grid_half_width=1.6 * 26e-6); rtol=1e-8)
    add!("fiber/grin_lp6", () -> _rg_fiber(grin, 6; mode_basis=:LP,
        grid_size=65, grid_half_width=1.6 * 26e-6); rtol=1e-8)
    add!("fiber/grin_hg10_analytic_cp", () -> _rg_fiber(grin, 10; mode_basis=:HG,
        grid_size=65, grid_half_width=1.6 * 26e-6,
        overlap_representation=:analytic_quadrature_cp); rtol=1e-8)
    add!("fiber/step_index_lp6", () -> _rg_fiber(
        StepIndex(lambda0=1.3e-6, core_radius=25e-6, NA=0.22), 6;
        grid_size=65, grid_half_width=50e-6); rtol=1e-8)
    add!("fiber/elliptical_fd4", () -> begin
        x = collect(range(-30e-6, 30e-6; length=41))
        profile = IndexProfile((x, y, lambda) -> begin
            n = silica_refractive_index(lambda)
            (x / 14e-6)^2 + (y / 10e-6)^2 < 1 ? n + 0.006 : n
        end; lambda0=1.55e-6, x, y=x)
        _rg_fiber(profile, 4; mode_basis=:FD)
    end; rtol=1e-6)

    # CP fitting (deterministic seeds).
    add!("cp/compress_dense4", () -> begin
        parameters, _ = regression_fixture(; nm=4, rank=6)
        fitted = cp_compress(parameters.S.values; target_error=1e-3, seed=11)
        Dict("rank" => [cp_rank(fitted)],
             "reconstruction" => _rg_reconstruct(fitted))
    end; rtol=1e-6)

    # Macrobend coupling on a short step-index fiber.
    add!("bend/step_index_uniform", () -> begin
        fiber = StepIndex(lambda0=1.3e-6, core_radius=25e-6, NA=0.22)
        props = compute_fiber_properties(fiber, Silica(), 6;
            grid_size=65, grid_half_width=50e-6, beta_order=3)
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(128, 3.0))
        parameters = MMGNLSEParameters(domain; length=0.004, beta=props.beta,
            S=props.S, n2=props.n2, omega0=props.omega0, raman=props.raman)
        field = gaussian_pulse(domain, 6; peak_power=4e5, fwhm=0.1,
                               coefficients=[1.0, 0.4, 0.2, 0.1, 0.1, 0.3])
        coupling = BendCoupling(fiber, props)
        bend = Macrobend(coupling, UniformBend(0.012; angle=0.7, stop=0.004))
        _rg_forward(parameters, field; dz=2.5e-4, bend)
    end; rtol=1e-8)

    # Raman Langevin spectrum (Wigner default and v0 legacy).
    add!("noise/raman_spectrum", () -> begin
        hR = _RG.agarwal_raman_response(512, 2e-3, 0.18)
        Dict("wigner" => _RG.raman_langevin_spectrum(512, 2e-3, 193.4, hR, 1e-3),
             "legacy" => _RG.raman_langevin_spectrum(512, 2e-3, 193.4, hR, 1e-3;
                                                    ordering=:legacy))
    end; rtol=1e-12)

    return cases
end
