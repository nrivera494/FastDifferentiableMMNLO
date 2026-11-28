using LinearAlgebra
using Random
using Statistics
using FFTW

const _QC = PulsePropagation

# Single-mode fiber with a constant field over the window, no dispersion.
function _qc_cw(; alphaL=0.0, phi=1.0, nt=16, length_m=1.0)
    domain = MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, 4.0))
    n2, S, omega0 = 2.3e-20, 1e10, 2pi * 193.4
    gamma = n2 * omega0 / 2.99792458e-4 * S
    P0 = phi / (gamma * length_m)
    parameters = MMGNLSEParameters(domain; length=length_m, alpha=alphaL / length_m,
        beta=TaylorBeta(zeros(3, 1)), S=reshape([S], 1, 1, 1, 1), n2, omega0,
        raman=NoRaman(), self_steepening=false)
    return parameters, fill(ComplexF64(sqrt(P0)), nt, 1, 1), gamma * P0
end

# In-phase and quadrature components of the carrier bin, relative to the mean.
function _qc_carrier_quadratures(solution)
    nt = solution.parameters.domain.time_grid.nt
    c = nt ÷ 2 + 1
    theta = angle(get_spectral_field(solution)[c, 1, 1])
    oscillator = zeros(nt)
    oscillator[c] = 1
    return (HomodyneQuadrature(oscillator; phase=theta),
            HomodyneQuadrature(oscillator; phase=theta + pi / 2))
end

# Two modes on four nodes symmetric under mode-2 parity (no S_2111 terms).
function _qc_two_mode_nodal()
    values = [1.0 1.0 0.6 0.6; 0.8 -0.8 1.1 -1.1] .* 1e5
    weights = [0.7, 0.7, 0.4, 0.4] .* 1e-10
    return NodalOverlap(values, weights)
end

function _qc_pulse(overlap; np=1, nt=128, length_m=0.3, alpha=0.5, raman=AgarwalRaman(),
                   energy=0.2e-9)
    nm = _QC.num_spatial_modes(overlap)
    dofs = np == 2 ? degrees_of_freedom(:time, :space, :polarization) :
                     degrees_of_freedom(:time, :space)
    domain = MMGNLSEDomain(dofs, TimeGrid(nt, 4.0))
    beta = zeros(3, nm, np)
    beta[2, :, :] .= 0.2e-3                   # β1 offsets, ps/m
    beta[2, 1, :] .= 0.0
    beta[3, :, :] .= -0.02                    # β2, ps²/m
    parameters = MMGNLSEParameters(domain; length=length_m, alpha, beta=TaylorBeta(beta),
        S=overlap, n2=2.3e-20, omega0=2pi * 193.4, raman)
    t = time_axis(domain.time_grid)
    T0 = 0.06
    peak = energy / (2T0 * 1e-12)
    field = zeros(ComplexF64, nt, nm, np)
    field[:, 1, 1] .= sqrt(peak) .* sech.(t ./ T0)
    field[:, 2, 1] .= 0.3sqrt(peak) .* sech.((t .- 0.05) ./ T0)
    np == 2 && (field[:, 1, 2] .= 0.2sqrt(peak) .* sech.(t ./ T0))
    return parameters, field
end

function _qc_pulse_observables(solution)
    nt = solution.parameters.domain.time_grid.nt
    f = (1:nt) .- (nt ÷ 2 + 1)
    red, blue = Float64.(f .< -3), Float64.(f .> 3)
    spectrum = get_spectral_field(solution)
    weights = sqrt.(_QC._mmgnlse_photon_weights(solution.parameters))
    oscillator = zeros(ComplexF64, size(spectrum))
    oscillator[:, 1, 1] .= weights .* spectrum[:, 1, 1]
    oscillator ./= norm(oscillator)
    return (SpectralPhotonNumber(; filter=red, modes=1),
            SpectralPhotonNumber(; filter=blue, modes=1),
            SpectralPhotonNumber(; filter=1.0, modes=2),
            HomodyneQuadrature(oscillator; phase=pi / 2 - 0.15))
end

@testset "Linearized quantum covariance" begin
    @testset "linear channels are exact" begin
        nt = 64
        domain = MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, 4.0))
        t = time_axis(domain.time_grid)
        field = reshape(ComplexF64.(sqrt(1e-3) .* exp.(-(t ./ 0.5) .^ 2)), nt, 1, 1)
        linear(; kwargs...) = MMGNLSEParameters(domain; length=1.0,
            beta=TaylorBeta(zeros(3, 1)), S=reshape([1e10], 1, 1, 1, 1), n2=0.0,
            omega0=2pi * 193.4, kwargs...)
        number = SpectralPhotonNumber(; filter=1.0)
        N0 = sum(_QC._mmgnlse_photon_weights(linear()) .* abs2.(fftshift(ifft(field, 1), 1)))
        for T in (0.5, 0.01)
            solution = solve_mmgnlse(field, linear(; alpha=-log(T)), 0.05)
            result = quantum_covariance(number, solution)
            @test result.mean[1] ≈ T * N0 rtol=1e-12
            @test result.covariance[1] ≈ T * N0 rtol=1e-12             # shot noise
            @test result.sources.input[1] ≈ T^2 * N0 rtol=1e-12
            @test result.sources.loss[1] ≈ T * (1 - T) * N0 rtol=1e-12
            # Without the reservoir: false sub-shot-noise light.
            bare = quantum_covariance(number, solution;
                                      noise_model=QuantumNoiseModel(loss=nothing))
            @test bare.covariance[1] ≈ T^2 * N0 rtol=1e-12
        end
        solution = solve_mmgnlse(field, linear(; gain=log(2.0)), 0.05)
        for nsp in (1.0, 2.0)
            result = quantum_covariance(number, solution;
                                        noise_model=QuantumNoiseModel(gain=GainBath(; nsp)))
            # 4 N Var(Re δB) with E|δB|² = G/2 + (G - 1)(nsp - 1/2).
            @test result.covariance[1] ≈ 2result.mean[1] * (1 + (nsp - 0.5)) rtol=1e-12
        end
        model = QuantumNoiseModel(input=ThermalInput(0.7), loss=LossBath(occupation=0.7))
        solution = solve_mmgnlse(field, linear(; alpha=1.3), 0.05)
        result = quantum_covariance(number, solution; noise_model=model)
        @test result.covariance[1] ≈ result.mean[1] * (2 * 0.7 + 1) rtol=1e-12
    end

    @testset "CW Kerr squeezing with loss (αL = $(round(aL; digits=3)))" for aL in
            (0.0, log(2), 2.0)
        parameters, field, chi = _qc_cw(; alphaL=aL)
        solution = solve_mmgnlse(field, parameters, 0.0025)
        result = quantum_covariance(_qc_carrier_quadratures(solution), solution)
        V = result.covariance
        Vxp = chi / 2 * exp(-aL)
        Vpp = aL == 0 ? 0.25 + chi^2 :
              0.25 + 2chi^2 * exp(-aL) * (1 - (1 + aL) * exp(-aL)) / aL^2
        @test V[1, 1] ≈ 0.25 rtol=1e-8
        @test V[1, 2] ≈ Vxp rtol=1e-5
        @test V[2, 2] ≈ Vpp rtol=1e-5
        aL == 0 && @test eigvals(Symmetric(4V)) ≈ [0.171572875, 5.828427125] rtol=1e-6
    end

    @testset "injected noise converges at second order in dz" begin
        parameters, field, chi = _qc_cw(; alphaL=2.0)
        Vpp = 0.25 + 2chi^2 * exp(-2.0) * (1 - 3exp(-2.0)) / 4
        errors = map((0.02, 0.01)) do dz
            solution = solve_mmgnlse(field, parameters, dz)
            abs(quantum_covariance(_qc_carrier_quadratures(solution), solution).covariance[2, 2] /
                Vpp - 1)
        end
        @test 3.5 < errors[1] / errors[2] < 4.5
    end

    @testset "ensembles converge to it (Kerr, loss)" begin
        parameters, field, _ = _qc_cw(; alphaL=log(2))
        solution = solve_mmgnlse(field, parameters, 0.01)
        observables = _qc_carrier_quadratures(solution)
        result = quantum_covariance(observables, solution)
        ntraj = 12000
        ensemble = solve_mmgnlse_stochastic(field, parameters, 0.01, ntraj; seed=8,
                                            store=:none, observables)
        C = cov(ensemble.values[:, end, :]; dims=2)
        se = 5sqrt(2 / ntraj)
        @test C[1, 1] / result.covariance[1, 1] ≈ 1 atol=se
        @test C[2, 2] / result.covariance[2, 2] ≈ 1 atol=se
        @test C[1, 2] / result.covariance[1, 2] ≈ 1 atol=2se
    end

    @testset "Raman contraction is the injection map (np=$np)" for np in (1, 2)
        rng = MersenneTwister(5)
        parameters, field = _qc_pulse(_qc_two_mode_nodal(); np,
                                      raman=np == 2 ? AnisotropicRaman() : AgarwalRaman())
        nt, nm, _ = size(field)
        prefactor = _QC._mmgnlse_solver_cache(parameters).nonlinear_prefactor
        mean_w = ifft(field, 1)
        lambda = randn(rng, ComplexF64, nt, nm, np)
        ws = _QC._QSARaman(parameters, RamanBath(), Float64, 1)
        V = ws.geometry.values
        ws.field_t .= mean_w
        ws.fft! * ws.field_t
        _QC._nodal_synthesize!(ws.mean_nodes, ws.field_t, V)
        ws.field_t .= conj.(prefactor) .* lambda
        ws.fft! * ws.field_t
        _QC._nodal_synthesize!(ws.adjoint_nodes, ws.field_t, V)
        _QC._qsa_raman_response!(ws.response, ws.mean_nodes, ws.adjoint_nodes, ws.geometry,
                                 2 / nt)
        bath = _QC._RamanBathWorkspace(parameters, RamanBath(), Float64)
        out = similar(mean_w)
        draws = 3000
        samples = zeros(draws)
        for draw in 1:draws
            _QC._sample_raman_bath!(bath, parameters, 1e-3, rng)
            _QC._raman_bath_operator!(out, mean_w, bath, prefactor)
            samples[draw] = 2real(dot(lambda, out))             # δO of this increment
            draw <= 5 && @test samples[draw] ≈ sum(ws.response .* bath.zeta) rtol=1e-10
        end
        variance = zeros(1, 1)
        _QC._qsa_raman!(variance, ws, reshape(lambda, nt, nm, np, 1), mean_w, prefactor, 1e-3)
        @test var(samples) / variance[1] ≈ 1 atol=5sqrt(2 / draws)
    end

    @testset "dense and nodal overlaps give the same covariance" begin
        nodal = _qc_two_mode_nodal()
        parameters, field = _qc_pulse(nodal)
        solution = solve_mmgnlse(field, parameters, 2e-3)
        a = quantum_covariance(_qc_pulse_observables(solution), solution)
        dense = SpatialOverlap(nodal_overlap_tensor(nodal))
        parameters_dense, _ = _qc_pulse(dense)
        solution_dense = solve_mmgnlse(field, parameters_dense, 2e-3)
        b = quantum_covariance(_qc_pulse_observables(solution_dense), solution_dense)
        @test a.covariance ≈ b.covariance rtol=1e-8
        @test a.sources.raman ≈ b.sources.raman rtol=1e-8
        @test a.covariance ≈ a.sources.input + a.sources.loss + a.sources.raman rtol=1e-12
        @test iszero(a.sources.gain)
        @test isposdef(Symmetric(a.sources.raman))
        @test all(a.sources.raman[i, i] > 0.01a.covariance[i, i] for i in 1:4)
        # Per-plane budget sums to the reservoir totals.
        c = quantum_covariance(_qc_pulse_observables(solution), solution; by_step=true)
        @test c.budget_z == _QC._mmgnlse_cache_integration_z(solution)
        @test vec(sum(c.budget[:, 1, :]; dims=2)) ≈ diag(c.sources.loss) rtol=1e-10
        @test vec(sum(c.budget[:, 3, :]; dims=2)) ≈ diag(c.sources.raman) rtol=1e-10
        # Float32 propagation, Float64 accumulation.
        single = solve_mmgnlse(field, parameters, 2e-3; precision=:float32)
        d = quantum_covariance(_qc_pulse_observables(single), single)
        @test d.covariance ≈ a.covariance rtol=2e-3
    end

    @testset "ensembles converge to it (Kerr, Raman, loss, two modes)" begin
        parameters, field = _qc_pulse(_qc_two_mode_nodal())
        solution = solve_mmgnlse(field, parameters, 2e-3)
        observables = _qc_pulse_observables(solution)
        result = quantum_covariance(observables, solution)
        ntraj = 6000
        ensemble = solve_mmgnlse_stochastic(field, parameters, 2e-3, ntraj; seed=21,
                                            store=:none, observables)
        values = ensemble.values[:, end, :]
        C = cov(values; dims=2)
        se = 5sqrt(2 / ntraj)
        for i in 1:4
            @test C[i, i] / result.covariance[i, i] ≈ 1 atol=se
        end
        # Means agree to a fraction of the shot noise.
        for i in 1:4
            @test abs(mean(values[i, :]) - result.mean[i]) < 0.2sqrt(result.covariance[i, i])
        end
    end

    @testset "compressed overlaps in the Raman bath" begin
        # cp_compress fits complex factors and a tied fit may have negative
        # weights; the bath uses the real part within the compression error
        # (both used to throw, so matched ensembles rejected CP overlaps).
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(2^9, 6.0))
        props = compute_fiber_properties(StepIndex(; lambda0=1379.2e-9, core_radius=52.5e-6,
                                                   NA=0.1), Silica(), 3)
        field = gaussian_pulse(domain, 3; peak_power=1e5, fwhm=0.2, coefficients=[1.0, 0.3, 0.0])
        count = SpectralPhotonNumber(; filter=Float64.((1:2^9) .<= 2^8))
        parameters(S, L) = MMGNLSEParameters(domain; length=L, beta=props.beta, S,
                                             n2=props.n2, omega0=props.omega0, raman=props.raman)
        covariance(S) = quantum_covariance(count, solve_mmgnlse(field, parameters(S, 0.05), 0.005))
        dense = covariance(props.S)
        cp = cp_compress(props.S; error=1e-3)
        for S in (cp, cp_compress_tied(props.S.values, 12; target_error=1e-3))
            result = covariance(S)
            @test result.sources.input[1] ≈ dense.sources.input[1] rtol=1e-4
            @test result.sources.raman[1] ≈ dense.sources.raman[1] rtol=2e-3
        end
        ensemble = solve_mmgnlse_stochastic(field, parameters(cp, 0.01), 0.005, 2; seed=1)
        @test size(get_spectral_field(ensemble)) == (2^9, 3, 1, 2)
    end

    @testset "validation" begin
        parameters, field, _ = _qc_cw()
        solution = solve_mmgnlse(field, parameters, 0.01; method=Tsit5())
        @test_throws ArgumentError quantum_covariance(SpectralPhotonNumber(; filter=1.0),
                                                      solution)
        @test_throws ArgumentError quantum_covariance((), solve_mmgnlse(field, parameters, 0.01))
    end
end

# Spontaneous Raman scattering from a CW pump in mode 1 into empty mode 2:
# n_S = (n_th + 1)(exp(ρL) - 1) on the Stokes side, n_th(1 - exp(-|ρ|L)) on the
# anti-Stokes side, with ρ_k = 2Re(p_k S_2121 P χ_k) the solver's own gain.
@testset "Spontaneous Raman scattering into an empty mode (T = $temperature K)" for
        temperature in (0.0, 300.0)
    nodal = _qc_two_mode_nodal()
    S2121 = nodal_overlap_tensor(nodal)[2, 1, 2, 1]
    nt, length_m, dz, power = 256, 0.1, 2e-3, 2500.0
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 8.0))
    beta = zeros(3, 2, 1)
    beta[1, 2, 1] = 300.0                      # mismatch FWM between the modes
    parameters = MMGNLSEParameters(domain; length=length_m, beta=TaylorBeta(beta),
        S=nodal, n2=2.3e-20, omega0=2pi * 193.4, raman=AgarwalRaman())
    field = zeros(ComplexF64, nt, 2, 1)
    field[:, 1, 1] .= sqrt(power)
    model = QuantumNoiseModel(raman=RamanBath(temperature_K=temperature))
    ntraj = 3000
    ensemble = solve_mmgnlse_stochastic(field, parameters, dz, ntraj; seed=4,
                                        store=:final, noise_model=model)
    spectrum = get_spectral_field(ensemble; z=:final)[:, 2, 1, :]
    weights = _QC._mmgnlse_photon_weights(parameters)
    occupation = vec(mean(abs2, sqrt.(weights) .* spectrum; dims=2)) .- 0.5

    cache = _QC._mmgnlse_solver_cache(parameters)
    kernels = _QC._mmgnlse_raman_kernels(parameters)
    chi = fftshift(kernels.fraction .* (kernels.ha .+ kernels.hb))
    prefactor = fftshift(vec(cache.nonlinear_prefactor))
    rho = 2 .* real.(prefactor .* S2121 .* power .* chi)
    f = fftshift(fftfreq(nt, nt / 8.0e-12))
    n_th = temperature == 0 ? zeros(nt) :
           1 ./ expm1.(1.054571817e-34 .* abs.(2pi .* f) ./ (1.380649e-23 * temperature))
    expected = @. ifelse(rho > 0, (n_th + 1) * expm1(rho * length_m),
                         -n_th * expm1(rho * length_m))
    stokes = findall(x -> -15e12 < x < -8e12, f)
    anti = findall(x -> 8e12 < x < 15e12, f)
    @test all(rho[stokes] .> 0) && all(rho[anti] .< 0)
    # E_W|B|² has variance ≈ (n + 1/2)² per trajectory and bin.
    se(band) = sqrt(sum((expected[band] .+ 0.5) .^ 2) / ntraj) / length(band)
    @test abs(mean(occupation[stokes]) - mean(expected[stokes])) < 5se(stokes)
    @test abs(mean(occupation[anti]) - mean(expected[anti])) < 5se(anti)
    @test mean(expected[stokes]) > 20se(stokes)          # the test resolves the signal
    temperature > 0 && @test mean(expected[anti]) > 5se(anti)
end

@testset "Detection and photon-counting statistics" begin
    nt = 64
    domain = MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, 4.0))
    linear(; kwargs...) = MMGNLSEParameters(domain; length=1.0,
        beta=TaylorBeta(zeros(3, 1)), S=reshape([1e10], 1, 1, 1, 1), n2=0.0,
        omega0=2pi * 193.4, kwargs...)
    t = time_axis(domain.time_grid)
    weights = _QC._mmgnlse_photon_weights(linear())
    band = Float64.(abs.((1:nt) .- (nt ÷ 2 + 1)) .<= 12)
    M = sum(band)

    # Pure thermal light, n = 2 per bin: mean 2M, variance n(n + 1) M = 6M; behind
    # efficiency η the partition noise gives 6η²M + 2η(1 - η)M.
    parameters = linear()
    thermal = solve_mmgnlse_stochastic(zeros(ComplexF64, nt, 1, 1), parameters, 0.5, 4000;
        seed=3, store=:final, noise_model=QuantumNoiseModel(input=ThermalInput(2.0)))
    for eta in (1.0, 0.3)
        stats = photon_statistics(thermal, band; efficiency=eta)
        @test stats.mean[1] ≈ 2eta * M rtol=0.02
        expected = 6eta^2 * M + 2eta * (1 - eta) * M
        @test abs(stats.covariance[1] - expected) < 5stats.covariance_error[1] + 0.02expected
    end
    detected = apply_detection(thermal, 0.3; seed=9)
    a = photon_statistics(detected, band)
    b = photon_statistics(thermal, band; efficiency=0.3)
    @test a.mean[1] ≈ b.mean[1] rtol=0.03
    @test abs(a.covariance[1] - b.covariance[1]) <
          5hypot(a.covariance_error[1], b.covariance_error[1])

    # Coherent light through loss: Poissonian counts, mean T η N0.
    field = reshape(ComplexF64.(sqrt(1e-3) .* exp.(-(t ./ 0.5) .^ 2)), nt, 1, 1)
    lossy = linear(; alpha=-log(0.5))
    coherent = solve_mmgnlse_stochastic(field, lossy, 0.05, 4000; seed=4, store=:final)
    N0 = sum(weights .* abs2.(fftshift(ifft(field, 1), 1)))
    stats = photon_statistics(coherent, SpectralPhotonNumber(; filter=1.0); efficiency=0.8)
    @test stats.mean[1] ≈ 0.4N0 rtol=0.01
    @test abs(stats.fano[1] - 1) < 5stats.covariance_error[1] / stats.mean[1]

    # The linearized covariance behind a detector.
    solution = solve_mmgnlse(field, lossy, 0.05)
    result = quantum_covariance(SpectralPhotonNumber(; filter=1.0), solution; efficiency=0.8)
    @test result.mean[1] ≈ 0.4N0 rtol=1e-12
    @test result.covariance[1] ≈ 0.4N0 rtol=1e-12
    @test result.sources.detection[1] ≈ 0.2 * 0.4N0 rtol=1e-12
    parameters, field, _ = _qc_cw()
    solution = solve_mmgnlse(field, parameters, 0.0025)
    observables = _qc_carrier_quadratures(solution)
    ideal = quantum_covariance(observables, solution)
    eta = 0.7
    real_detector = quantum_covariance(observables, solution; efficiency=eta)
    @test real_detector.covariance ≈ eta * ideal.covariance + (1 - eta) / 4 * I rtol=1e-10
end
