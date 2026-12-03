using LinearAlgebra
using Random
using FFTW

const _NGT = PulsePropagation

# Single-mode pulse with Kerr, Raman, dispersion and optional loss and gain.
function _ngt_single(; beta2=-0.02, beta3=2e-4, n2=2.6e-20, alpha=0.0, gain=0.0,
                     raman=AgarwalRaman(), nt=256, length_m=0.4, energy=40e-12)
    domain = MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, 4.0))
    parameters = MMGNLSEParameters(domain; length=length_m, alpha, gain,
        beta=TaylorBeta(reshape([0.0, 0.0, beta2, beta3], :, 1)), S=5e10, n2,
        omega0=2pi * 193.4, raman)
    t = time_axis(domain.time_grid)
    T0 = 0.1
    field = reshape(ComplexF64.(sqrt(energy / (2T0 * 1e-12)) .* sech.(t ./ T0)), :, 1, 1)
    return parameters, field
end

_ngt_time(Aω) = fft(ifftshift(Aω, 1), 1)

# A smooth random in-band direction with the norm of Aω.
function _ngt_direction(Aω; seed=1)
    rng = Xoshiro(seed)
    band = sqrt.(abs.(Aω)) .+ 1e-3 * maximum(abs, Aω)
    δ = band .* (randn(rng, size(Aω)) .+ im .* randn(rng, size(Aω)))
    return δ .* (norm(Aω) / norm(δ))
end

# Richardson-extrapolated central difference of f along δ.
function _ngt_directional(f, x, δ, h)
    c(s) = (f(x .+ s .* δ) - f(x .- s .* δ)) / (2s)
    return (4c(h / 2) - c(h)) / 3
end
_ngt_derivative(f, x, h) = _ngt_directional(f, x, one(x), h)

function _ngt_variance(parameters, Aω, dz, observable; kwargs...)
    q = quantum_covariance(observable, solve_mmgnlse(_ngt_time(Aω), parameters, dz); kwargs...)
    return q.covariance[1, 1]
end

_ngt_redpass(nt) = Float64.(((1:nt) .- (nt ÷ 2 + 1)) .< -3)

@testset "Gradients of the quantum noise" begin
    @testset "single mode: input vacuum and Raman bath" begin
        parameters, field = _ngt_single()
        dz = parameters.length / 100
        solution = solve_mmgnlse(field, parameters, dz)
        nt = size(field, 1)
        observable = SpectralPhotonNumber(; filter=_ngt_redpass(nt))
        q = quantum_covariance(observable, solution)
        g = noise_gradient(observable, solution; parameter_gradients=true)
        @test g.variance ≈ q.covariance[1, 1] rtol=1e-12
        @test g.mean ≈ q.mean[1] rtol=1e-12
        @test g.sources.input ≈ q.sources.input[1, 1] rtol=1e-10
        @test g.sources.raman ≈ q.sources.raman[1, 1] rtol=1e-10
        @test g.sources.raman > 1e-3 * g.variance
        @test g.consistency < 1e-8
        Aω = get_spectral_field(solution; z=:initial)
        δ = _ngt_direction(Aω)
        V(A) = _ngt_variance(parameters, A, dz, observable)
        O(A) = value(observable, solve_mmgnlse(_ngt_time(A), parameters, dz))
        @test 2real(dot(g.initial, δ)) ≈ _ngt_directional(V, Aω, δ, 1e-3) rtol=1e-6
        @test 2real(dot(g.mean_initial, δ)) ≈ _ngt_directional(O, Aω, δ, 1e-3) rtol=1e-7
        # β2, β3 and n2: the variance from rebuilt fibers.
        Vp(; kw...) = _ngt_variance(first(_ngt_single(; kw...)), Aω, dz, observable)
        @test g.parameters.beta[3, 1] ≈ _ngt_derivative(b -> Vp(; beta2=b), -0.02, 2e-5) rtol=1e-6
        @test g.parameters.beta[4, 1] ≈ _ngt_derivative(b -> Vp(; beta3=b), 2e-4, 2e-6) rtol=1e-6
        @test g.parameters.n2 ≈ _ngt_derivative(n -> Vp(; n2=n), 2.6e-20, 2.6e-23) rtol=1e-6
        @test g.mean_parameters.beta[3, 1] ≈ get_parameter_gradients(solve_adjoint(
            terminal_condition(observable, solution), parameters, dz;
            forward_solution=solution, parameter_gradients=true)).beta[3, 1] rtol=1e-10
        # Without Raman, the input term alone.
        g0 = noise_gradient(observable, solution; noise_model=QuantumNoiseModel(raman=nothing))
        V0(A) = _ngt_variance(parameters, A, dz, observable;
                              noise_model=QuantumNoiseModel(raman=nothing))
        @test g0.sources.raman == 0
        @test 2real(dot(g0.initial, δ)) ≈ _ngt_directional(V0, Aω, δ, 1e-3) rtol=1e-6
    end

    @testset "loss and gain reservoirs" begin
        build(; alpha=0.3, gain=0.5, kw...) = first(_ngt_single(; alpha, gain, kw...))
        parameters = build()
        field = last(_ngt_single())
        dz = parameters.length / 100
        solution = solve_mmgnlse(field, parameters, dz)
        observable = SpectralPhotonNumber(; filter=_ngt_redpass(size(field, 1)))
        q = quantum_covariance(observable, solution)
        g = noise_gradient(observable, solution; parameter_gradients=true)
        @test g.variance ≈ q.covariance[1, 1] rtol=1e-12
        @test g.sources.loss ≈ q.sources.loss[1, 1] rtol=1e-10
        @test g.sources.gain ≈ q.sources.gain[1, 1] rtol=1e-10
        @test g.consistency < 1e-8
        Aω = get_spectral_field(solution; z=:initial)
        δ = _ngt_direction(Aω; seed=2)
        V(A) = _ngt_variance(parameters, A, dz, observable)
        @test 2real(dot(g.initial, δ)) ≈ _ngt_directional(V, Aω, δ, 1e-3) rtol=1e-6
        Vp(; kw...) = _ngt_variance(build(; kw...), Aω, dz, observable)
        @test sum(g.parameters.alpha) ≈ _ngt_derivative(a -> Vp(; alpha=a), 0.3, 1e-3) rtol=1e-6
        @test sum(g.parameters.gain) ≈ _ngt_derivative(b -> Vp(; gain=b), 0.5, 1e-3) rtol=1e-6
        @test g.parameters.beta[3, 1] ≈ _ngt_derivative(b -> Vp(; beta2=b), -0.02, 2e-5) rtol=1e-6
    end

    @testset "detector efficiency, homodyne quadrature" begin
        parameters, field = _ngt_single(; energy=60e-12)
        dz = parameters.length / 80
        solution = solve_mmgnlse(field, parameters, dz)
        B = get_spectral_field(solution; units=:photon)
        observable = HomodyneQuadrature(B ./ norm(B); phase=pi / 2 - 0.3)
        q = quantum_covariance(observable, solution; efficiency=0.7)
        g = noise_gradient(observable, solution; efficiency=0.7)
        @test g.variance ≈ q.covariance[1, 1] rtol=1e-12
        @test g.sources.detection ≈ q.sources.detection[1, 1] rtol=1e-10
        @test g.consistency < 1e-8
        Aω = get_spectral_field(solution; z=:initial)
        δ = _ngt_direction(Aω; seed=3)
        V(A) = _ngt_variance(parameters, A, dz, observable; efficiency=0.7)
        @test 2real(dot(g.initial, δ)) ≈ _ngt_directional(V, Aω, δ, 1e-3) rtol=1e-6
    end

    @testset "two coupled modes on a nodal overlap" begin
        values = [1.0 1.0 0.6 0.6; 0.8 -0.8 1.1 -1.1] .* 1e5
        overlap = NodalOverlap(values, [0.7, 0.7, 0.4, 0.4] .* 1e-10)
        nt = 128
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 4.0))
        build(; b2=-0.02) = MMGNLSEParameters(domain; length=0.3,
            beta=TaylorBeta(cat([0.0, 0.0, -0.02], [0.0, 2e-4, b2]; dims=2)), S=overlap,
            n2=2.3e-20, omega0=2pi * 193.4, raman=AgarwalRaman())
        parameters = build()
        t = time_axis(domain.time_grid)
        field = zeros(ComplexF64, nt, 2, 1)
        field[:, 1, 1] .= sqrt(1e3) .* sech.(t ./ 0.06)
        field[:, 2, 1] .= 0.3sqrt(1e3) .* sech.((t .- 0.05) ./ 0.06)
        dz = 0.3 / 80
        solution = solve_mmgnlse(field, parameters, dz)
        observable = SpectralPhotonNumber(; filter=_ngt_redpass(nt), modes=1)
        q = quantum_covariance(observable, solution)
        g = noise_gradient(observable, solution; parameter_gradients=true)
        @test g.variance ≈ q.covariance[1, 1] rtol=1e-12
        @test g.consistency < 1e-8
        Aω = get_spectral_field(solution; z=:initial)
        δ = _ngt_direction(Aω; seed=4)
        V(A) = _ngt_variance(parameters, A, dz, observable)
        @test 2real(dot(g.initial, δ)) ≈ _ngt_directional(V, Aω, δ, 1e-3) rtol=1e-6
        @test g.parameters.beta[3, 2] ≈ _ngt_derivative(
            b -> _ngt_variance(build(; b2=b), Aω, dz, observable), -0.02, 2e-5) rtol=1e-6
    end

    @testset "CombinedPhotonNumber and an interferometer port" begin
        # Two arms that never interact: two modes with a diagonal overlap.
        nt = 256
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 4.0))
        S = zeros(2, 2, 2, 2)
        S[1, 1, 1, 1] = S[2, 2, 2, 2] = 5e10
        parameters = MMGNLSEParameters(domain; length=0.4,
            beta=TaylorBeta(repeat([0.0, 0.0, -0.02, 2e-4], 1, 2)), S, n2=2.6e-20,
            omega0=2pi * 193.4, raman=AgarwalRaman())
        single, pulse = _ngt_single()
        ρ = 10 / 11
        field = cat(sqrt(ρ) .* pulse, sqrt(1 - ρ) .* pulse; dims=2)
        dz = 0.4 / 100
        solution = solve_mmgnlse(field, parameters, dz)
        c = [sqrt(0.9), sqrt(0.1) * cis(1.3)]
        port = CombinedPhotonNumber(c)
        # value and terminal against a mode filter and against finite differences
        @test value(CombinedPhotonNumber([1.0, 0.0]), solution) ≈
              value(SpectralPhotonNumber(; filter=1.0, modes=1), solution) rtol=1e-13
        @test terminal_condition(CombinedPhotonNumber([1.0, 0.0]), solution) ≈
              terminal_condition(SpectralPhotonNumber(; filter=1.0, modes=1), solution) rtol=1e-13
        B = get_spectral_field(solution)
        δ = _ngt_direction(B; seed=5) .* 1e-6
        moved(A) = MMGNLSESolution(; z=[0.4], fields=reshape(_ngt_time(A), nt, 2, 1, 1),
            parameters, initial_field=solution.initial_field, dz, method=RK4IP())
        @test 2real(dot(terminal_condition(port, solution), δ)) ≈
              (value(port, moved(B .+ δ)) - value(port, moved(B .- δ))) / 2 rtol=1e-8
        # The port variance from one two-mode run equals the sum over two separate arms.
        q = quantum_covariance(port, solution)
        arms = [solve_mmgnlse(sqrt(r) .* pulse, single, dz) for r in (ρ, 1 - ρ)]
        Bs, Bw = (get_spectral_field(a; units=:photon) for a in arms)
        Bport = c[1] .* Bs .+ c[2] .* Bw
        Varms = 4 * sum(quantum_covariance(HomodyneQuadrature(conj(c[i]) .* Bport), arms[i]).covariance[1, 1]
                        for i in 1:2)
        @test q.covariance[1, 1] ≈ Varms rtol=1e-9
        @test q.mean[1] ≈ sum(abs2, Bport) rtol=1e-12
        # Its noise gradient with respect to the common launch.
        g = noise_gradient(port, solution)
        @test g.variance ≈ q.covariance[1, 1] rtol=1e-12
        Aω = get_spectral_field(solution; z=:initial)[:, 1:1, :] ./ sqrt(ρ)
        launch(A) = cat(sqrt(ρ) .* A, sqrt(1 - ρ) .* A; dims=2)
        d = _ngt_direction(Aω; seed=6)
        V(A) = _ngt_variance(parameters, launch(A), dz, port)
        common = sqrt(ρ) .* g.initial[:, 1:1, :] .+ sqrt(1 - ρ) .* g.initial[:, 2:2, :]
        @test 2real(dot(common, d)) ≈ _ngt_directional(V, Aω, d, 1e-3) rtol=1e-6
    end

    @testset "argument checks" begin
        parameters, field = _ngt_single(; nt=64)
        observable = SpectralPhotonNumber(; filter=1.0)
        solution32 = solve_mmgnlse(field, parameters, 0.01; precision=:float32)
        @test_throws ArgumentError noise_gradient(observable, solution32)
        solution = solve_mmgnlse(field, parameters, 0.01)
        @test_throws ArgumentError noise_gradient(observable, solution; kick=0)
        @test_throws ArgumentError noise_gradient(observable, solution; max_bytes=1)
    end
end
