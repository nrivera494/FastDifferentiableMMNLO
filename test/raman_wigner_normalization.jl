@testset "Raman Wigner spectrum normalization" begin
    nt = 16
    dt = 0.05
    f0 = 193.4
    gamma_eff = 1.2e-3
    hRω = fill(ComplexF64(0, 1), nt)

    legacy = PulsePropagation.raman_langevin_spectrum(
        nt, dt, f0, hRω, gamma_eff;
        temperature_K=300.0,
        ordering=:legacy,
    )
    wigner = PulsePropagation.raman_langevin_spectrum(
        nt, dt, f0, hRω, gamma_eff;
        temperature_K=300.0,
        ordering=:wigner,
    )

    omega = PulsePropagation.ifft_frequency_grid(nt, dt)
    hbar = 1.054571817e-34
    kb = 1.380649e-23
    prefactor = (hbar / gamma_eff) * (2pi * f0 * 1e12)
    for k in eachindex(omega)
        kabs = k <= (nt ÷ 2 + 1) ? k : nt - k + 2
        omega_abs_si = abs(omega[kabs]) * 1e12
        nth = omega_abs_si == 0 ? 0.0 :
              inv(exp(hbar * omega_abs_si / (kb * 300.0)) - 1)
        theta = omega[k] >= -1e-10 ? 1.0 : 0.0
        @test legacy[k] ≈ prefactor * (2nth + theta) rtol=5e-14
        @test wigner[k] ≈ prefactor * (2nth + 1) rtol=5e-14
        partner = k == 1 ? 1 : nt - k + 2
        @test wigner[k] ≈ wigner[partner] rtol=5e-14
    end

    @test RamanLangevin().ordering === :legacy
    @test RamanLangevin(ordering=:wigner).ordering === :wigner
    @test_throws ErrorException RamanLangevin(ordering=:unsupported)
end
