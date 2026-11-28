using LinearAlgebra
using Random

const _DK = PulsePropagation

@testset "Dense overlaps as pair-channel GEMMs" begin
    rng = MersenneTwister(4)
    nt, nm = 128, 4
    values = randn(rng, nm, 9) .* 1e5
    S = nodal_overlap_tensor(NodalOverlap(values, (rand(rng, 9) .+ 0.2) .* 1e-10))
    for np in (1, 2), raman in (NoRaman(), AgarwalRaman(), AnisotropicRaman())
        dofs = np == 2 ? degrees_of_freedom(:time, :space, :polarization) :
                         degrees_of_freedom(:time, :space)
        domain = MMGNLSEDomain(dofs, TimeGrid(nt, 4.0))
        parameters = MMGNLSEParameters(domain; length=0.1, beta=TaylorBeta(zeros(3, nm, np)),
            S=SpatialOverlap(S), n2=2.3e-20, omega0=2pi * 193.4, raman)
        cache = _DK._mmgnlse_solver_cache(parameters)
        ev = _DK._select_evaluator(parameters, cache, nt, nm, np)
        @test ev isa _DK._DenseEvaluator
        u = randn(rng, ComplexF64, nt, nm, np) .* 30
        λ = randn(rng, ComplexF64, nt, nm, np)
        out = similar(u)
        _DK._evaluate_nonlinear!(out, u, ev, parameters, cache)
        reference = _DK._mmgnlse_nonlinear_spectral(u, parameters, cache)
        @test out ≈ reference rtol=1e-12
        _DK._evaluate_nonlinear_vjp!(out, u, λ, ev, parameters, cache)
        @test out ≈ _DK._mmgnlse_nonlinear_spectral_vjp(u, λ, parameters, cache) rtol=1e-11
        # Float32 engine.
        cache32 = _DK._mmgnlse_solver_cache(parameters, Float32)
        ev32 = _DK._select_evaluator(parameters, cache32, nt, nm, np)
        out32 = similar(u, ComplexF32)
        _DK._evaluate_nonlinear!(out32, ComplexF32.(u), ev32, parameters, cache32)
        @test out32 ≈ reference rtol=2e-5
    end
end
