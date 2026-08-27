@testset "MMGNLSE self-steepening switch" begin
    grid = TimeGrid(32, 4.0)
    domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)
    common = (
        length=1.0e-3,
        beta=TaylorBeta(zeros(3, 1)),
        S=reshape([1.0e10], 1, 1, 1, 1),
        n2=2.3e-20,
        omega0=2π * 193.4,
        raman=NoRaman(),
    )

    parameters_default = MMGNLSEParameters(domain; common...)
    parameters_on = MMGNLSEParameters(
        domain; common..., self_steepening=true)
    parameters_off = MMGNLSEParameters(
        domain; common..., self_steepening=false)

    @test parameters_default.self_steepening
    @test parameters_on.self_steepening
    @test !parameters_off.self_steepening
    @test mmgnlse_parameters_checksum(parameters_default) ==
          mmgnlse_parameters_checksum(parameters_on)
    @test mmgnlse_parameters_checksum(parameters_on) !=
          mmgnlse_parameters_checksum(parameters_off)

    cache_on = PulsePropagation._mmgnlse_solver_cache(parameters_on)
    cache_off = PulsePropagation._mmgnlse_solver_cache(parameters_off)
    index = findfirst(ω -> !iszero(ω), cache_on.omega)
    expected_ratio = (parameters_on.omega0 + cache_on.omega[index]) /
                     parameters_on.omega0
    @test cache_on.nonlinear_prefactor[index] /
          cache_off.nonlinear_prefactor[index] ≈ expected_ratio

    t = time_axis(grid)
    initial_field = reshape(
        ComplexF64.(sqrt(1.0e3) .* exp.(-(t ./ 0.4) .^ 2)),
        length(t), 1, 1)
    solution_default = solve_mmgnlse(
        initial_field, parameters_default, 2.0e-4)
    solution_on = solve_mmgnlse(
        initial_field, parameters_on, 2.0e-4)
    @test solution_default.fields == solution_on.fields

    mktempdir() do folder
        path = joinpath(folder, "self_steepening_off.jld2")
        save_mmgnlse_solution(path, solve_mmgnlse(
            initial_field, parameters_off, 2.0e-4))
        restored = load_mmgnlse_solution(path)
        @test !restored.parameters.self_steepening
        @test restored.fields == solve_mmgnlse(
            initial_field, parameters_off, 2.0e-4).fields
    end
end
