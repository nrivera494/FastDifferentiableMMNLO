using LinearAlgebra
using Random
using Statistics
isdefined(@__MODULE__, :regression_fixture) ||
    include(joinpath(@__DIR__, "regression", "cases.jl"))

const _EN = PulsePropagation

@testset "Parallel ensembles" begin
    parameters, initial = regression_fixture(; nm=2, raman=AgarwalRaman())
    dz = 5e-4

    serial = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=11,
                                      parallel=:serial, saveat=:steps)
    threaded = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=11,
                                        parallel=:trajectories, saveat=:steps)
    @test threaded.noise.workers == min(Threads.nthreads(), 6)
    @test threaded.fields == serial.fields               # independent of threads
    again = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=11,
                                     saveat=:steps)
    @test again.fields == serial.fields
    other = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=12,
                                     saveat=:steps)
    @test other.fields != serial.fields

    # Each trajectory is the deterministic solve of its own noisy input.
    # Initial noise only (the v0 keyword), so a deterministic solve reproduces it.
    noisy = solve_mmgnlse_stochastic(initial, parameters, dz, 3; seed=11, noise=1,
                                     keep_input_noise=true, saveat=:steps)
    weights = _EN._mmgnlse_photon_weights(parameters)
    for trajectory in 1:3
        field = _EN._mmgnlse_add_photon_noise(
            initial, noisy.noise.photon_noise[:, :, :, trajectory], weights)
        reference = solve_mmgnlse(field, parameters, dz; saveat=:steps)
        @test norm(noisy.fields[:, :, :, :, trajectory] .- reference.fields) /
              norm(reference.fields) < 1e-12
    end

    # Storage options and observables.
    filter = exp.(-((1:64) .- 34) .^ 2 ./ 60)
    observables = (SpectralPhotonNumber(; filter), TemporalCentroid())
    final = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=11,
                                     store=:final, observables, saveat=:steps)
    @test size(final.fields, 4) == 1
    @test final.fields[:, :, :, 1, :] == serial.fields[:, :, :, end, :]
    @test size(final.values) == (2, length(serial.z), 6)
    for trajectory in (1, 5), (k, z) in enumerate(serial.z)
        solution = MMGNLSESolution(; z=serial.z,
            fields=serial.fields[:, :, :, :, trajectory], parameters,
            initial_field=initial, dz, method=RK4IP())
        @test final.values[1, k, trajectory] ≈ value(observables[1], solution; z) rtol=1e-12
        @test final.values[2, k, trajectory] ≈ value(observables[2], solution; z) rtol=1e-12
    end
    lean = solve_mmgnlse_stochastic(initial, parameters, dz, 6; seed=11,
                                    store=:none, observables, saveat=:steps)
    @test lean.fields === nothing
    @test lean.values == final.values
    @test_throws ArgumentError solve_mmgnlse_stochastic(initial, parameters, dz, 2;
                                                        store=:none)

    # Initial vacuum noise: E|δB|² = F/2 per occupied bin.
    many = solve_mmgnlse_stochastic(initial, parameters, dz, 400; seed=3, noise=2.0,
                                    store=:final, keep_input_noise=true)
    occupied = weights .> 0
    variance = mean(abs2, many.noise.photon_noise[occupied, :, :, :])
    @test isapprox(variance, 1.0; rtol=0.02)

    # Non-engine methods run serially through solve_mmgnlse.
    tsit = solve_mmgnlse_stochastic(initial, parameters, dz, 2; seed=11, noise=1,
                                    method=Tsit5(), saveat=:steps)
    input_only = solve_mmgnlse_stochastic(initial, parameters, dz, 2; seed=11, noise=1,
                                          saveat=:steps)
    @test norm(tsit.fields .- input_only.fields) / norm(tsit.fields) < 1e-3
    # Matched reservoirs (loss, gain and Raman in this fixture) add distributed
    # noise, so the full model differs from initial noise only.
    @test serial.fields[:, :, :, :, 1:2] != input_only.fields
end
