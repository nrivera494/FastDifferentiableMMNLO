using LinearAlgebra

@testset "Spatial observables use the mode fields' (y, x) order" begin
    # An elliptical core with its long axis along x, on a rectangular grid
    # (37 y samples, 49 x samples): a transposed or mis-reshaped result fails.
    x = collect(range(-12e-6, 12e-6; length=49))
    y = collect(range(-9e-6, 9e-6; length=37))
    profile = IndexProfile((xx, yy, λ) -> silica_refractive_index(λ) +
                           ((xx / 6e-6)^2 + (yy / 4e-6)^2 <= 1 ? 0.01 : 0.0);
                           lambda0=1550e-9, x, y)
    props = compute_fiber_properties(profile, Silica(), 2)
    F = mode_fields(props)
    grid = TimeGrid(128, 4.0)
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
    parameters = MMGNLSEParameters(domain, props; length=1e-3)

    # Launch in the fundamental mode: the beam is the mode profile, (y, x).
    single = solve_mmgnlse(gaussian_pulse(domain, 2; peak_power=1e3, fwhm=0.2),
                           parameters, 2.5e-4)
    beam = get_spectrally_summed_spatial_intensity(single, props; z=:initial)
    @test size(beam) == (length(y), length(x))
    energy = sum(abs2, get_spectral_field(single; z=:initial)[:, 1, 1])
    @test beam ≈ energy .* abs2.(F[:, :, 1]) rtol=1e-12
    # Physical check, independent of how the mode fields are stored: the
    # fundamental mode is wider along the long axis of the core, x.
    @test sum(beam .* (x') .^ 2) > 1.5 * sum(beam .* y .^ 2)

    # A coherent two-mode launch: the three spatial observables agree.
    A0 = gaussian_pulse(domain, 2; peak_power=1e3, fwhm=0.2,
                        coefficients=ComplexF64[0.8, 0.6im])
    solution = solve_mmgnlse(A0, parameters, 2.5e-4; saveat=5e-4)
    spectral = get_spatiotemporal_field(solution, props; domain=:frequency)
    temporal = get_spatiotemporal_field(solution, props; domain=:time)
    @test size(spectral) == (grid.nt, length(y), length(x), 1)
    intensity = get_spectrally_summed_spatial_intensity(solution, props)
    @test intensity ≈ dropdims(sum(abs2, spectral; dims=1); dims=(1, 4)) rtol=1e-10
    k = 70                                         # a sample near the carrier
    λ = wavelength_axis(grid, props.omega0)[k]
    @test get_spatial_field(solution, props; wavelength=λ) ≈ spectral[k, :, :, 1]
    @test get_spatial_field(solution, props; time=time_axis(grid)[k]) ≈ temporal[k, :, :, 1]
    amplitudes = get_spectral_field(solution)[k, :, 1]
    @test spectral[k, :, :, 1] ≈ F[:, :, 1] .* amplitudes[1] .+ F[:, :, 2] .* amplitudes[2]
    # Saved z follows x.
    all_z = get_spectrally_summed_spatial_intensity(solution, props; z=:all)
    @test size(all_z) == (length(y), length(x), length(solution.z))
    @test all_z[:, :, end] ≈ intensity
    @test size(get_spatial_field(solution, props; wavelength=λ, z=:all)) ==
          (length(y), length(x), length(solution.z))
end
