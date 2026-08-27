@testset "Terminal-only Raman ensemble storage" begin
    nt = 16
    dt = 0.05
    lambda0 = 1.55e-6
    f0 = 2.99792458e-4 / lambda0
    fiber = PulsePropagation.Fiber{Float64}(
        betas=zeros(3, 1),
        sr=ones(1, 1, 1, 1),
        L0=2.0e-3,
        n2=2.3e-20,
        material="agarwal",
        fr=0.18,
    )
    simulation = PulsePropagation.Simulation{Float64}(
        lambda0=lambda0,
        f0=f0,
        dz=1.0e-3,
        save_period=1.0e-3,
        midx=[1],
        scalar=true,
        include_Raman=true,
        pulse_centering=false,
    )
    time = (collect(0:nt-1) .- nt ÷ 2) .* dt
    field_t = reshape(ComplexF64.(sqrt(10.0) .* exp.(-(time ./ 0.2) .^ 2)),
                      nt, 1)
    field_w = PulsePropagation.inverse_fft(field_t, dims=1)
    ensemble_w = repeat(reshape(field_w, nt, 1, 1), 1, 1, 2)
    zsave = [0.0, 1.0e-3, 2.0e-3]

    full = PulsePropagation.stochastic_solve_raman(
        fiber, ensemble_w, dt, simulation;
        zsave,
        noise_scale=0.0,
        include_self_steepening=false,
        terminal_only=false,
        deterministic_stepper=:rk4ip,
    )
    terminal = PulsePropagation.stochastic_solve_raman(
        fiber, ensemble_w, dt, simulation;
        zsave,
        noise_scale=0.0,
        include_self_steepening=false,
        terminal_only=true,
        deterministic_stepper=:rk4ip,
    )

    @test terminal.z == [first(zsave), last(zsave)]
    @test terminal.integration_z == zsave
    @test size(terminal.fields) == (nt, 1, 2, 2)
    @test terminal.fields[:, :, 1, :] == full.fields[:, :, 1, :]
    @test terminal.fields[:, :, 2, :] == full.fields[:, :, end, :]
end
