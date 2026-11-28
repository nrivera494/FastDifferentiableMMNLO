using LinearAlgebra

@testset "Band-limited Raman kernels" begin
    kernels(raman, nt, window) = PulsePropagation._mmgnlse_raman_kernels(
        MMGNLSEParameters(MMGNLSEDomain(degrees_of_freedom(:time), TimeGrid(nt, window));
            length=1.0, beta=TaylorBeta(zeros(3, 1)), S=reshape([1e10], 1, 1, 1, 1),
            n2=2.3e-20, omega0=2pi * 193.4, raman))
    coarse = kernels(BandLimited(AnisotropicRaman()), 256, 8.0)     # dt ≈ 31 fs
    @test real(coarse.ha[1]) ≈ 0.75 rtol=1e-14
    @test real(coarse.hb[1]) ≈ 0.25 rtol=1e-14
    @test coarse.fraction == PulsePropagation.raman_fraction(AnisotropicRaman())
    sampled = kernels(AnisotropicRaman(), 256, 8.0)
    @test abs(real(sampled.ha[1]) - 0.75) > 0.4                    # the sampled bias
    # On a fine grid the two discretizations agree in the resolved band.
    fine_b = kernels(BandLimited(AnisotropicRaman()), 2^14, 8.0)   # dt ≈ 0.5 fs
    fine_s = kernels(AnisotropicRaman(), 2^14, 8.0)
    omega = PulsePropagation.ifft_frequency_grid(2^14, 8.0 / 2^14)
    band = findall(x -> abs(x) < 2pi * 25, omega)
    @test maximum(abs, fine_b.ha[band] .- fine_s.ha[band]) < 5e-3
    @test maximum(abs, fine_b.hb[band] .- fine_s.hb[band]) < 5e-3
    agarwal = kernels(BandLimited(AgarwalRaman()), 256, 8.0)
    @test real(agarwal.ha[1]) ≈ 1 rtol=1e-14
    @test all(iszero, agarwal.hb)
    @test_throws ArgumentError BandLimited(NoRaman())
    # Circular polarization: Kerr 2/3, Raman 7/8 exactly, even on the coarse grid.
    overlap = VectorNodalOverlap(reshape([1.0, 0, 0, 1.0], 2, 2, 1), [1.0])
    circular = fill(ComplexF64(sqrt(0.5)), 256, 2, 1)
    circular[:, 2, 1] .*= im
    R = PulsePropagation._mmgnlse_delayed_cubic(circular, overlap, coarse)
    @test R ≈ (7 / 8) .* circular rtol=1e-12
    # Propagation uses the FFT nodal path (the streaming recursion is sampled-only).
    fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
    props = compute_fiber_properties(fiber, Silica(), 15)
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(512, 4.0))
    parameters = MMGNLSEParameters(domain; length=0.01, beta=props.beta, S=props.S,
        n2=props.n2, omega0=props.omega0, raman=BandLimited(AnisotropicRaman()))
    A0 = gaussian_pulse(domain, 15; peak_power=2e5, fwhm=0.1)
    solution = solve_mmgnlse(A0, parameters, 1e-4)
    @test solution.cache.evaluator === :nodal
    @test all(isfinite, get_temporal_field(solution))
end
