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
        # :legacy keeps the v0.1.0 values.
        @test legacy[k] ≈ prefactor * (2nth + theta) rtol=5e-14
        # The DC bin of :wigner is the thermal limit, checked below with a
        # physical response; this synthetic one is not odd in ω.
        k == 1 || @test wigner[k] ≈ prefactor * (2nth + 1) rtol=5e-14
        partner = k == 1 ? 1 : nt - k + 2
        @test wigner[k] ≈ wigner[partner] rtol=5e-14
    end

    # A physical response: Im hR is odd and vanishes at ω = 0.
    nt2, dt2, fR = 2^14, 1.0e-3, 0.18
    hR = PulsePropagation.agarwal_raman_response(nt2, dt2, fR)
    wig = PulsePropagation.raman_langevin_spectrum(
        nt2, dt2, f0, hR, gamma_eff; temperature_K=300.0)
    leg = PulsePropagation.raman_langevin_spectrum(
        nt2, dt2, f0, hR, gamma_eff; temperature_K=300.0, ordering=:legacy)
    # Real noise only sees the symmetric part of the spectrum. The legacy
    # factor 2nth + Θ(ω) acts as 2nth + 1/2, so the Wigner spectrum adds back
    # half a quantum: prefactor * abs(Im hR) / 2.
    for k in 2:200
        partner = nt2 - k + 2
        @test wig[k] - (leg[k] + leg[partner]) / 2 ≈
              prefactor * abs(imag(hR[k])) / 2 rtol=1e-10
    end
    # The legacy DC bin is zero; the Wigner one is the finite thermal limit
    # 2kT * dIm hR/dω / ħ. For the Agarwal model dIm hR/dω at 0 equals
    # fR * 2a / (a² + b²), with a = 1/τ2 and b = 1/τ1.
    @test leg[1] == 0.0
    a, b = 1 / 32.0e-15, 1 / 12.2e-15
    analytic_dc = prefactor * 2 * kb * 300.0 / hbar * fR * 2a / (a^2 + b^2)
    @test wig[1] ≈ analytic_dc rtol=2e-2
    @test wig[1] ≈ wig[2] rtol=1e-2
    zero_temperature = PulsePropagation.raman_langevin_spectrum(
        nt2, dt2, f0, hR, gamma_eff; temperature_K=0.0)
    @test zero_temperature[1] == 0.0
    @test zero_temperature[2] ≈ prefactor * abs(imag(hR[2])) rtol=1e-14

    @test RamanLangevin().ordering === :wigner
    @test RamanLangevin(ordering=:legacy).ordering === :legacy
    @test_throws ErrorException RamanLangevin(ordering=:unsupported)
end
