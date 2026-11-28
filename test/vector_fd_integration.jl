using LinearAlgebra
using Random
using FFTW

const _VI = PulsePropagation

@testset "Full-vector modes in the propagation pipeline" begin
    fiber = StepIndex(; lambda0=1.2e-6, core_radius=4.5e-6, NA=0.14)     # V ≈ 3.3
    common = (polarization=:vector, beta_order=3, dispersion_samples=7)
    fv = compute_fiber_properties(fiber, Silica(), 6; mode_solver=:full_vector,
                                  vector_grid_size=64, common...)
    wg = compute_fiber_properties(fiber, Silica(), 6; common...)
    @test fv.S isa VectorNodalOverlap && size(fv.S.values, 1) == 3
    @test fv.modes isa VectorFDModes
    @test fv.config.mode_solver === :full_vector
    @test fv.beta.coefficients[1, :] == propagation_constants(fv)
    # The sampled dispersion agrees with the implicit dβ/dλ of the same grid.
    derivatives = vector_mode_derivatives(fiber, Silica(), fiber.lambda0; nmodes=6,
                                          grid_size=64, half_width=fv.config.grid.half_width)
    c = 2.99792458e-4                                              # m/ps
    beta1 = -fiber.lambda0^2 / (2pi * c) .* derivatives.dbeta_dwavelength
    @test fv.beta.coefficients[2, :] ≈ beta1 rtol=1e-6
    # Weak guidance is close for this fiber: β0 to the grid error, Kerr to 2 %.
    @test maximum(abs, fv.beta.coefficients[1, :] .- sort(wg.beta.coefficients[1, :]; rev=true)) /
          (2pi / fiber.lambda0) < 1e-4
    nt = 128
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 2.0))
    field(coefficients) = reshape(ComplexF64.(coefficients), 1, 6, 1)
    K(S, A) = _VI._mmgnlse_instantaneous_cubic(A, S)[1, :, 1]
    linear = field([1, 0, 0, 0, 0, 0])
    # 1.2 % apart at 64 cells, 0.6 % at 96: grid convergence plus the genuine
    # full-vector corrections (longitudinal field, n² weighting).
    @test real(K(fv.S, linear)[1]) ≈ real(K(wg.S, linear)[1]) rtol=2e-2
    # Circular polarization of the HE11 pair: Kerr coefficient 2/3 of linear.
    circular = field([1, im, 0, 0, 0, 0] ./ sqrt(2))
    @test abs(dot(circular[1, :, 1], K(fv.S, circular))) /
          abs(dot(linear[1, :, 1], K(fv.S, linear))) ≈ 2 / 3 rtol=2e-2

    # Propagation with Raman and self-steepening conserves photon number.
    beta = copy(fv.beta.coefficients)
    parameters = MMGNLSEParameters(domain; length=0.01,
        beta=TaylorBeta(reshape(beta, size(beta)..., 1)), S=fv.S, n2=fv.n2,
        omega0=fv.omega0, raman=AnisotropicRaman())
    t = time_axis(domain.time_grid)
    A0 = zeros(ComplexF64, nt, 6, 1)
    A0[:, 1, 1] .= sqrt(2e4) .* sech.(t ./ 0.05)
    A0[:, 3, 1] .= sqrt(5e3) .* sech.((t .- 0.03) ./ 0.05)
    solution = solve_mmgnlse(A0, parameters, 1e-4)
    weights = _VI._mmgnlse_photon_weights(parameters)
    photons(A) = sum(weights .* vec(sum(abs2, fftshift(ifft(A, 1), 1); dims=(2, 3))))
    final = get_temporal_field(solution)
    @test abs(photons(final) / photons(A0) - 1) < 2e-5        # RK4IP error
    @test norm(final .- A0) / norm(A0) > 1e-2

    # Matched quantum noise with three complex components.
    result = quantum_covariance(SpectralPhotonNumber(; filter=1.0, modes=1), solution)
    @test result.sources.raman[1] > 0
    @test result.covariance[1] ≈ result.mean[1] rtol=0.2       # near shot noise, lossless
    workspace = _VI._RamanBathWorkspace(parameters, RamanBath(), Float64)
    prefactor = _VI._mmgnlse_solver_cache(parameters).nonlinear_prefactor
    u = ifft(A0, 1)
    w = _VI._unshifted_photon_weights(parameters)
    count(u) = sum(w .* vec(sum(abs2, u; dims=(2, 3))))
    before = count(u)
    _VI._sample_raman_bath!(workspace, parameters, 1e-3, MersenneTwister(2))
    _VI._raman_cayley!(u, workspace, prefactor)
    @test abs(count(u) - before) / before < 1e-9
end
