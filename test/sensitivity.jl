using LinearAlgebra

@testset "Design sensitivities" begin
    @testset "beta_sensitivity ($(nameof(typeof(fiber))), $polarization, $parameter)" for
            (fiber, polarization) in ((GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2), :scalar),
                                      (GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2), :vector),
                                      (StepIndex(; lambda0=1550e-9, core_radius=25e-6, NA=0.14), :scalar),
                                      (StepIndex(; lambda0=1550e-9, core_radius=25e-6, NA=0.14), :vector)),
            parameter in (:core_radius, :NA)
        M = 6
        sens = beta_sensitivity(fiber, Silica(), M; parameter, polarization, beta_order=3)
        value = getproperty(fiber, parameter)
        rebuilt(x) = parameter === :core_radius ? typeof(fiber)(fiber.lambda0, x, fiber.NA) :
                                                typeof(fiber)(fiber.lambda0, fiber.core_radius, x)
        # The β samples and their fit are 128-bit for analytic fibers, so finite
        # differences of every fitted order are clean (they were noise-limited
        # beyond β0 when β ≈ 6e6 1/m was rounded to Float64).
        h = 1e-3 * value
        beta(x) = compute_fiber_properties(rebuilt(x), Silica(), M; polarization, beta_order=3,
            overlap_representation=polarization === :vector ? :quadrature : :dense,
            grid_size=33).beta.coefficients
        fd = (beta(value + h) .- beta(value - h)) ./ 2h
        @test size(sens) == size(fd)
        for k in axes(fd, 1)
            @test maximum(abs, sens[k, :] .- fd[k, :]) <= 1e-4 * maximum(abs, fd[k, :])
        end
        if polarization === :scalar
            labels = fiber isa GRIN ? PulsePropagation._grin_hg_labels(M) :
                                      PulsePropagation._step_labels(fiber, M)
            beta_of(f, label, λ) = f isa GRIN ? PulsePropagation._grin_beta(f, Silica(), label, λ) :
                                                PulsePropagation._step_beta(f, Silica(), label, λ)
            for λ in (fiber.lambda0, 0.97fiber.lambda0), label in labels
                analytic = PulsePropagation._scalar_beta_derivative(fiber, Silica(), label, λ,
                                                                    parameter)
                difference = (beta_of(rebuilt(value + h), label, λ) -
                              beta_of(rebuilt(value - h), label, λ)) / 2h
                @test analytic ≈ difference rtol=1e-4
            end
        end
    end

    @testset "the dispersion fit resolves every order" begin
        # A 1e-13 change of the radius must not move the fitted coefficients by
        # more than rounding: GRIN samples are exact closed forms in 128-bit
        # floats; step-index roots are Float64, which leaves ~1e-6 in β5.
        for (fiber_at, floor) in ((a -> GRIN(; lambda0=1030e-9, core_radius=a, NA=0.2), 1e-13),
                                  (a -> StepIndex(; lambda0=1550e-9, core_radius=a, NA=0.14), 1e-4))
            b0 = compute_fiber_properties(fiber_at(25e-6), Silica(), 6).beta.coefficients
            b1 = compute_fiber_properties(fiber_at(25e-6 * (1 + 1e-13)), Silica(), 6).beta.coefficients
            for k in axes(b0, 1)
                @test maximum(abs, b1[k, :] .- b0[k, :]) <= floor * maximum(abs, b0[k, :])
            end
        end
        fiber(a) = GRIN(; lambda0=1030e-9, core_radius=a, NA=0.2)
        sens = beta_sensitivity(fiber(25e-6), Silica(), 6)                # beta_order 5
        h = 2e-9
        fd = (compute_fiber_properties(fiber(25e-6 + h), Silica(), 6).beta.coefficients .-
              compute_fiber_properties(fiber(25e-6 - h), Silica(), 6).beta.coefficients) ./ 2h
        for k in axes(sens, 1)
            @test maximum(abs, sens[k, :] .- fd[k, :]) <= 1e-6 * maximum(abs, sens[k, :])
        end
    end

    @testset "observable gradient with respect to the GRIN core radius" begin
        nt = 256
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 3.0))
        fiber(a) = GRIN(; lambda0=1030e-9, core_radius=a, NA=0.2)
        props(a) = compute_fiber_properties(fiber(a), Silica(), 6; beta_order=3,
                                            overlap_representation=:quadrature, grid_size=33)
        params(p) = MMGNLSEParameters(domain; length=0.05, beta=p.beta, S=p.S, n2=p.n2,
                                      omega0=p.omega0, raman=p.raman)
        A0 = gaussian_pulse(domain, 6; peak_power=3e5, fwhm=0.08,
                            coefficients=[1.0, 0.6, 0.6, 0.3, 0.3, 0.3])
        filter = Float64.(abs.((1:nt) .- (nt ÷ 2 + 1)) .> 12)        # spectral wings
        observable = SpectralPhotonNumber(; filter)
        J(a) = value(observable, solve_mmgnlse(A0, params(props(a)), 5e-4))
        a0 = 25e-6
        p0 = params(props(a0))
        solution = solve_mmgnlse(A0, p0, 5e-4)
        adjoint = solve_adjoint(terminal_condition(observable, solution), p0, 5e-4;
                                forward_solution=solution, parameter_gradients=true)
        g = get_parameter_gradients(adjoint)
        dbeta = beta_sensitivity(fiber(a0), Silica(), 6; parameter=:core_radius, beta_order=3)
        # Overlap ∝ k0 NA / a: dJ/da = Σ g.beta ⋅ dβ/da - n2 dJ/dn2 / a.
        chain = sum(g.beta .* dbeta) - p0.n2 * g.n2 / a0
        # Richardson-extrapolated central differences (J is strongly curved in a).
        central(h) = (J(a0 + h) - J(a0 - h)) / 2h
        fd = (4central(1e-4a0) - central(2e-4a0)) / 3
        @test chain ≈ fd rtol=2e-5
        @test abs(fd) > 0                           # the observable depends on a
    end
end
