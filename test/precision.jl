using FFTW
using LinearAlgebra
using Random
isdefined(@__MODULE__, :regression_fixture) ||
    include(joinpath(@__DIR__, "regression", "cases.jl"))

_pc_relerr(a, b) = norm(ComplexF64.(a) .- b) / norm(b)

@testset "Float32 forward and discrete adjoint" begin
    cases = (
        ("scalar Agarwal", (nm=1, raman=AgarwalRaman())),
        ("dense, anisotropic Raman, loss and gain", (nm=3,)),
        ("general CP", (nm=3, cp=true)),
        ("tied CP, no loss or gain", (nm=3, cp=true, alpha=0, gain=0,
                                      raman=AgarwalRaman())),
        ("polarized dense", (nm=2, np=2)),
        ("polarized CP", (nm=2, np=2, cp=true)),
    )
    for (label, kwargs) in cases
        @testset "$label" begin
            parameters, initial = regression_fixture(; kwargs...)
            single = solve_mmgnlse(initial, parameters, 5e-4;
                                   saveat=:steps, precision=:float32)
            double = solve_mmgnlse(initial, parameters, 5e-4; saveat=:steps)
            @test eltype(single.fields) === ComplexF32
            @test single.cache.precision === :float32
            @test single.z == double.z
            @test _pc_relerr(single.fields, double.fields) < 5e-6

            terminal = _rg_terminal(initial)
            adjoint_single = solve_adjoint(terminal, parameters, 5e-4;
                                           forward_solution=single)
            adjoint_double = solve_adjoint(terminal, parameters, 5e-4;
                                           forward_solution=double)
            @test eltype(adjoint_single.fields) === ComplexF32
            @test adjoint_single.cache.precision === :float32
            @test _pc_relerr(get_spectral_field(adjoint_single; z=:initial),
                             get_spectral_field(adjoint_double; z=:initial)) < 5e-6

            # The initial_field route takes the precision explicitly.
            replayed = solve_adjoint(terminal, parameters, 5e-4;
                                     initial_field=initial, dz_forward=5e-4,
                                     precision=:float32)
            @test get_spectral_field(replayed; z=:initial) ==
                  get_spectral_field(adjoint_single; z=:initial)
        end
    end

    @testset "Float32 gradient against a Float64 finite difference" begin
        parameters, initial = regression_fixture(; nm=3, raman=AgarwalRaman())
        rng = MersenneTwister(21)
        terminal = normalize(randn(rng, ComplexF64, size(initial)))
        direction = normalize(randn(rng, ComplexF64, size(initial)))
        centered(field_t) = fftshift(ifft(field_t, 1), 1)
        objective(u) = real(sum(conj.(terminal) .* centered(
            solve_mmgnlse(u, parameters, 5e-4).fields[:, :, :, end])))
        epsilon = 1e-4 * norm(initial)
        finite_difference = (objective(initial .+ epsilon .* direction) -
                             objective(initial .- epsilon .* direction)) /
                            (2epsilon)
        adjoint = solve_adjoint(terminal, parameters, 5e-4;
                                initial_field=initial, dz_forward=5e-4,
                                precision=:float32)
        cotangent = get_spectral_field(adjoint; z=:initial)
        predicted = real(sum(conj.(cotangent) .* centered(direction)))
        @test isapprox(predicted, finite_difference; rtol=1e-4)
    end

    @testset "Unsupported combinations" begin
        parameters, initial = regression_fixture(; nm=2)
        @test_throws ArgumentError solve_mmgnlse(initial, parameters, 5e-4;
            method=Tsit5(), precision=:float32)
        @test_throws ArgumentError solve_mmgnlse(initial, parameters, 5e-4;
            precision=:mixed)
        @test_throws ArgumentError solve_mmgnlse(initial, parameters, 5e-4;
            precision=:float16)
        single = solve_mmgnlse(initial, parameters, 5e-4; precision=:float32,
                               saveat=:steps)
        @test_throws ArgumentError solve_adjoint(_rg_terminal(initial),
            parameters, 5e-4; forward_solution=single, adjoint_mode=:continuous)
    end
end
