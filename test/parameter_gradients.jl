using LinearAlgebra
isdefined(@__MODULE__, :regression_fixture) ||
    include(joinpath(@__DIR__, "regression", "cases.jl"))

@testset "Parameter gradients from the discrete adjoint" begin
    base, initial = regression_fixture(; nm=2, raman=AgarwalRaman())
    nt = size(initial, 1)
    build(; beta=base.beta, alpha=0.3, gain=0.0, n2=base.n2) = MMGNLSEParameters(
        base.domain; length=base.length, beta, S=base.S, n2, omega0=base.omega0,
        raman=base.raman, alpha, gain)
    observable = SpectralPhotonNumber(; filter=exp.(-(((1:nt) .- 28) ./ 6) .^ 2))
    J(p) = value(observable, solve_mmgnlse(initial, p, 1e-3))
    central(f, x, h) = (f(x + h) - f(x - h)) / 2h

    parameters = build(; gain=0.1)
    solution = solve_mmgnlse(initial, parameters, 1e-3)
    adjoint = solve_adjoint(terminal_condition(observable, solution), parameters, 1e-3;
                            forward_solution=solution, parameter_gradients=true)
    gradients = get_parameter_gradients(adjoint)
    c = copy(parameters.beta.coefficients)
    @test size(gradients.beta) == size(c)
    for (k, m) in ((1, 2), (2, 2), (3, 1), (3, 2), (4, 1))     # includes the frame (1, 1)
        h = 1e-3 * max(abs(c[k, m]), 1e-2)
        shifted(x) = (b = copy(c); b[k, m] = x; J(build(; beta=TaylorBeta(b), gain=0.1)))
        @test gradients.beta[k, m] ≈ central(shifted, c[k, m], h) rtol=2e-4
    end
    @test sum(gradients.alpha) ≈ central(a -> J(build(; alpha=a, gain=0.1)), 0.3, 1e-4) rtol=1e-6
    @test sum(gradients.gain) ≈ central(g -> J(build(; gain=g)), 0.1, 1e-4) rtol=1e-6
    @test gradients.n2 ≈ central(n -> J(build(; n2=n, gain=0.1)), base.n2, 1e-4base.n2) rtol=1e-6
    # The frame: a common shift of every β0 changes nothing.
    @test sum(gradients.beta[1, :]) ≈ 0 atol=1e-8 * maximum(abs, gradients.beta[1, :])
    @test size(gradients.beta_operator) == (nt, 2, 1)
    @test_throws ArgumentError get_parameter_gradients(
        solve_adjoint(terminal_condition(observable, solution), parameters, 1e-3;
                      forward_solution=solution))
end
