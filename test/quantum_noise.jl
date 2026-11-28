using LinearAlgebra
using Random
using Statistics
using FFTW

const _QN = PulsePropagation

# Linear single-mode fiber (n2 = 0): the ensemble is an exact Gaussian channel.
function _qn_linear(; alpha=0.0, gain=0.0, length_m=1.0, nt=64)
    domain = MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, 4.0))
    parameters = MMGNLSEParameters(domain; length=length_m, alpha, gain,
        beta=TaylorBeta(zeros(3, 1)), S=reshape([1e10], 1, 1, 1, 1), n2=0.0,
        omega0=2pi * 193.4)
    t = time_axis(domain.time_grid)
    initial = reshape(ComplexF64.(sqrt(1e-3) .* exp.(-(t ./ 0.5) .^ 2)), nt, 1, 1)
    return parameters, initial
end

# Symmetrized photon-amplitude variance E|B - E[B]|² per occupied bin, from the
# final plane of every trajectory.
function _qn_bin_variance(solution)
    spectrum = get_spectral_field(solution; z=:final)            # (nt, 1, 1, ntraj)
    weights = _QN._mmgnlse_photon_weights(solution.parameters)
    occupied = weights .> 0
    B = sqrt.(weights[occupied]) .* spectrum[occupied, 1, 1, :]
    return mean(abs2, B .- mean(B; dims=2))
end

@testset "Matched loss and gain reservoirs" begin
    ntraj, dz = 4000, 0.05
    @testset "coherent light through loss stays at shot noise (T = $T)" for T in (0.5, 0.01)
        parameters, initial = _qn_linear(; alpha=-log(T))
        ensemble = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=1,
                                            store=:final)
        @test isapprox(_qn_bin_variance(ensemble), 0.5; rtol=0.02)
        # Without the reservoir the variance would shrink to T/2: false squeezing.
        lossless_noise = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=1,
            store=:final, noise_model=QuantumNoiseModel(loss=nothing))
        @test isapprox(_qn_bin_variance(lossless_noise), T / 2; rtol=0.03)
    end

    @testset "ideal amplifier" begin
        parameters, initial = _qn_linear(; gain=log(2.0))           # G = 2
        ensemble = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=2,
                                            store=:final)
        @test isapprox(_qn_bin_variance(ensemble), 2.0 - 0.5; rtol=0.02)
        noisy = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=2,
            store=:final, noise_model=QuantumNoiseModel(gain=GainBath(nsp=2.0)))
        # G/2 + (G - 1)(nsp - 1/2) = 1 + 1.5.
        @test isapprox(_qn_bin_variance(noisy), 2.5; rtol=0.02)
    end

    @testset "thermal loss bath is stationary" begin
        parameters, initial = _qn_linear(; alpha=1.3)
        model = QuantumNoiseModel(input=ThermalInput(0.7), loss=LossBath(occupation=0.7))
        ensemble = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=3,
                                            store=:final, noise_model=model)
        @test isapprox(_qn_bin_variance(ensemble), 1.2; rtol=0.02)
    end

    @testset "competing gain and loss" begin
        # α = 2, g = 0.5 per metre: variance 0.5 e^{rL} + D (e^{rL} - 1)/r with
        # r = g - α and D = α/2 + g/2, tending to 5/6.
        parameters, initial = _qn_linear(; alpha=2.0, gain=0.5, length_m=3.0)
        ensemble = solve_mmgnlse_stochastic(initial, parameters, 0.1, ntraj; seed=4,
                                            store=:final)
        r, D, L = -1.5, 1.25, 3.0
        @test isapprox(_qn_bin_variance(ensemble), 0.5exp(r * L) + D * expm1(r * L) / r;
                       rtol=0.02)
        # Equal rates: no deterministic change, but both reservoirs add noise.
        parameters, initial = _qn_linear(; alpha=1.0, gain=1.0, length_m=0.8)
        ensemble = solve_mmgnlse_stochastic(initial, parameters, 0.1, ntraj; seed=5,
                                            store=:final)
        @test isapprox(_qn_bin_variance(ensemble), 0.5 + 0.8; rtol=0.02)
    end

    @testset "z-dependent gain uses the profile integral" begin
        gain = reshape([0.0, 0.4, 1.2], 1, 1, 1, 3)               # linear ramp in z
        parameters, initial = _qn_linear(; gain, length_m=1.0)
        ensemble = solve_mmgnlse_stochastic(initial, parameters, 0.01, ntraj; seed=6,
                                            store=:final)
        # G = exp(∫g) and Var = G/2 + ∫ g(s) (1/2) exp(∫_s^L g) ds, by quadrature.
        g(z) = z <= 0.5 ? 0.8z : 0.4 + 1.6(z - 0.5)
        G(a, b) = exp(sum(g.(range(a, b; length=2001))) * (b - a) / 2001)
        s = range(0, 1; length=4001)
        variance = G(0, 1) / 2 + sum(0.5 .* g.(s) .* G.(s, 1)) * step(s)
        @test isapprox(_qn_bin_variance(ensemble), variance; rtol=0.03)
    end

    @testset "validation" begin
        parameters, initial = _qn_linear(; alpha=-0.5)
        @test_throws ArgumentError solve_mmgnlse_stochastic(initial, parameters, dz, 2)
        parameters, initial = _qn_linear(; alpha=0.5)
        @test_throws ArgumentError solve_mmgnlse_stochastic(initial, parameters, dz, 2;
                                                            method=Tsit5())
        # The v0 keyword keeps its meaning: initial noise only.
        legacy = solve_mmgnlse_stochastic(initial, parameters, dz, ntraj; seed=7,
                                          noise=1, store=:final)
        @test isapprox(_qn_bin_variance(legacy), exp(-0.5) / 2; rtol=0.03)
    end
end

# Σ_p H_p ⊗ H_p with H_p = Σ_{n in p} c_n V_n V_nᵀ: the bath covariance.
function _qn_bath_tensor(geometry)
    nm = size(geometry.values, 1)
    S = zeros(nm, nm, nm, nm)
    for p in 1:geometry.nprocesses
        H = zeros(nm, nm)
        for n in findall(==(p), geometry.process)
            H .+= geometry.coefficient[n] .* geometry.values[:, n] * geometry.values[:, n]'
        end
        for m in 1:nm, n in 1:nm, a in 1:nm, b in 1:nm
            S[m, n, a, b] += H[m, n] * H[a, b]
        end
    end
    return S
end

@testset "Multimode Raman bath" begin
    rng = MersenneTwister(31)
    nm, q = 3, 8
    values = randn(rng, nm, q) .* 1e4
    weights = (rand(rng, q) .+ 0.1) .* 1e-8
    nodal = NodalOverlap(values, weights)
    dense = nodal_overlap_tensor(nodal)

    @testset "bath covariance reproduces the overlap" begin
        g_nodal = _QN._raman_bath_geometry(nodal, Float64)
        @test _qn_bath_tensor(g_nodal) ≈ dense rtol=1e-12
        g_dense = _QN._raman_bath_geometry(SpatialOverlap(dense), Float64)
        @test _qn_bath_tensor(g_dense) ≈ dense rtol=1e-10
        @test g_dense.nprocesses <= nm * (nm + 1) ÷ 2
        @test_throws ArgumentError _QN._raman_bath_geometry(
            NodalOverlap(values, -weights), Float64)
    end

    function bath_setup(S, nm, np; temperature=300.0, nt=256, raman=AgarwalRaman())
        dofs = np == 2 ? degrees_of_freedom(:time, :space, :polarization) :
                         degrees_of_freedom(:time, :space)
        domain = MMGNLSEDomain(dofs, TimeGrid(nt, 8.0))
        parameters = MMGNLSEParameters(domain; length=1e-3,
            beta=TaylorBeta(zeros(3, nm, np)), S, n2=2.3e-20, omega0=2pi * 193.4, raman)
        workspace = _QN._RamanBathWorkspace(parameters, RamanBath(temperature_K=temperature),
                                            Float64)
        return parameters, workspace
    end

    @testset "noise-only Cayley step conserves photon number (np=$np)" for np in (1, 2)
        parameters, workspace = bath_setup(nodal, nm, np; raman=AnisotropicRaman())
        cache = _QN._mmgnlse_solver_cache(parameters)
        nt = 256
        t = time_axis(parameters.domain.time_grid)
        field = zeros(ComplexF64, nt, nm, np)
        for m in 1:nm, p in 1:np
            field[:, m, p] .= 30 .* exp.(-(t ./ (0.4 + 0.1m)) .^ 2) .* cis(0.3m * p)
        end
        u = ifft(field, 1)
        w = _QN._unshifted_photon_weights(parameters)
        photons(u) = sum(w .* sum(abs2, u; dims=(2, 3))[:, 1, 1])
        before = photons(u)
        for _ in 1:5
            _QN._sample_raman_bath!(workspace, parameters, 1e-3, rng)
            _QN._raman_cayley!(u, workspace, cache.nonlinear_prefactor)
        end
        @test abs(photons(u) - before) / before < 1e-9
        @test u != ifft(field, 1)                   # the bath did act
    end

    @testset "sampled increments have the bath spectrum" begin
        parameters, workspace = bath_setup(nodal, nm, 1)
        nt, ndraws = 256, 4000
        power = zeros(nt ÷ 2 + 1)
        for _ in 1:ndraws
            _QN._sample_raman_bath!(workspace, parameters, 2e-3, rng)
            power .+= vec(mean(abs2, rfft(workspace.zeta[:, :, 1], 1); dims=2))
        end
        power ./= ndraws
        df = 1 / (nt * parameters.domain.time_grid.dt * 1e-12)
        expected = nt^2 * 2e-3 * df .* workspace.spectra[1][1:nt÷2+1]
        band = 2:60
        @test median(power[band] ./ expected[band]) ≈ 1 rtol=0.02
    end

    @testset "one mode reduces to the scalar Raman spectrum" begin
        S0 = 2e10
        parameters, workspace = bath_setup(reshape([S0], 1, 1, 1, 1), 1, 1)
        nt, dt = 256, parameters.domain.time_grid.dt
        gamma0 = parameters.n2 * parameters.omega0 * 1e12 * S0 / 2.99792458e8
        kernels = _QN._mmgnlse_raman_kernels(parameters)
        scalar = PulsePropagation.raman_langevin_spectrum(nt, dt, 193.4,
            ComplexF64.(kernels.fraction .* (kernels.ha .+ kernels.hb)), gamma0)
        @test workspace.spectra[1] ./ S0 ≈ scalar rtol=1e-12
    end

    @testset "an x pump drives noise into empty y" begin
        parameters, workspace = bath_setup(nodal, nm, 2; raman=AnisotropicRaman())
        cache = _QN._mmgnlse_solver_cache(parameters)
        t = time_axis(parameters.domain.time_grid)
        field = zeros(ComplexF64, 256, nm, 2)
        field[:, 1, 1] .= 50 .* exp.(-(t ./ 0.5) .^ 2)
        u = ifft(field, 1)
        _QN._sample_raman_bath!(workspace, parameters, 1e-3, rng)
        _QN._raman_cayley!(u, workspace, cache.nonlinear_prefactor)
        @test norm(u[:, :, 2]) > 0
    end
end
