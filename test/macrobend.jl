using Test
using PulsePropagation
using LinearAlgebra
using FFTW
using ForwardDiff

const _MB = PulsePropagation

function _macrobend_si_problem(; nmodes=6, nt=2^9, window=3.0, fiber_length=0.01,
                               n2=nothing, cp=false)
    fiber = StepIndex(lambda0=1.3e-6, core_radius=25e-6, NA=0.22)
    props = compute_fiber_properties(fiber, Silica(), nmodes;
        grid_size=97, grid_half_width=50e-6, beta_order=3,
        overlap_representation=:dense)
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space),
                           TimeGrid(nt, window))
    S = cp ? cp_compress(props.S; error=1e-8) : props.S
    parameters = MMGNLSEParameters(domain; length=fiber_length,
        beta=props.beta, S=S, n2=n2 === nothing ? props.n2 : n2,
        omega0=props.omega0, raman=props.raman)
    coefficients = [1.0, 0.4, 0.2, 0.1, 0.1, 0.3, 0.05, 0.05][1:nmodes]
    field = gaussian_pulse(domain, nmodes; peak_power=4e5, fwhm=0.1,
                           coefficients=coefficients)
    return fiber, props, parameters, field
end

@testset "Macrobend coupling" begin
    @testset "Elasto-optic factor" begin
        rho = elasto_optic_bend_factor(1.447)
        @test isapprox(rho, 0.787; atol=2e-3)
        @test isapprox(1 / rho, 1.27; atol=0.01)
    end

    @testset "kappa = 0 reproduces the straight solver" begin
        for cp in (false, true)
            fiber, props, parameters, field = _macrobend_si_problem(; cp)
            coupling = BendCoupling(fiber, props)
            straight = solve_mmgnlse(field, parameters, 2e-4; saveat=0.005)
            zero_bend = PiecewiseCurvature([0.0, 0.01], [0.0], [0.0])
            bent = solve_mmgnlse(field, parameters, 2e-4; saveat=0.005,
                                 bend=Macrobend(coupling, zero_bend))
            @test bent.z == straight.z
            # The straight solver reuses its half-step propagators across
            # equal steps; the bend path recomputes them, so they agree to
            # rounding rather than bit for bit.
            @test isapprox(bent.fields, straight.fields; rtol=1e-12)
            dense = solve_mmgnlse(field, parameters, 2e-4; saveat=0.005,
                bend=Macrobend(coupling, zero_bend; force_dense=true))
            @test norm(dense.fields .- straight.fields) /
                  norm(straight.fields) < 1e-12
            @test dense.cache.bend.dense_steps == 50
        end
    end

    @testset "Uniform bend: exact exponential and unitarity" begin
        fiber, props, parameters, field = _macrobend_si_problem(;
            nmodes=8, n2=0.0, fiber_length=0.02)
        coupling = BendCoupling(fiber, props; sample_wavelengths=[1.0e-6, 1.7e-6])
        bend = Macrobend(coupling, UniformBend(0.012; angle=0.7, stop=0.02))
        solution = solve_mmgnlse(field, parameters, 1e-3; bend)
        @test solution.cache.bend.propagator_builds == 1
        omega = solution.cache.core.omega
        beta_rel = imag.(solution.cache.core.beta_operator)[:, :, 1]
        initial_w = ifft(field, 1)[:, :, 1]
        final_w = ifft(solution.fields[:, :, 1, end], 1)
        kappa = (cos(0.7) / 0.012, sin(0.7) / 0.012)
        exact = similar(initial_w)
        for i in axes(initial_w, 1)
            H = Matrix(Diagonal(beta_rel[i, :])) .+ bend_coupling_matrix(
                coupling, kappa...; omega=parameters.omega0 + omega[i])
            exact[i, :] = exp(1im .* Symmetric(H) .* 0.02) * initial_w[i, :]
        end
        @test norm(final_w .- exact) / norm(exact) < 1e-11
        @test isapprox(sum(abs2, solution.fields[:, :, :, end]),
                       sum(abs2, field); rtol=1e-12)
    end

    @testset "GRIN: bent local modes are displaced straight modes" begin
        grin = GRIN(lambda0=1.3e-6, core_radius=25e-6, NA=0.2)
        modes = compute_fiber_modes(grin, Silica(), 36; mode_basis=:HG,
                                    grid_size=181, grid_half_width=45e-6)
        coupling = BendCoupling(grin, modes)
        radius = 0.01
        rho = coupling.elasto_optic
        n_c = coupling.core_index
        shift = n_c^2 * grin.core_radius^2 * rho / (grin.NA^2 * radius)
        @test 2.5e-6 < shift < 3.5e-6
        local_modes = bend_local_modes(coupling, 1 / radius, 0.0)
        fields = bend_local_fields(modes, local_modes.coefficients)
        shifted = _MB._grin_fields(grin, Silica(), modes.labels, :HG,
                                   modes.x .- shift, modes.y)
        dA = step(range(first(modes.x), last(modes.x); length=length(modes.x)))^2
        flat_local = reshape(fields, :, size(fields, 3))
        flat_shifted = reshape(shifted, :, size(shifted, 3))
        overlaps = abs2.(adjoint(flat_shifted) * flat_local .* dA)
        orders = [label.order for label in modes.labels]
        # Orders 0-3: the weight of each shifted mode inside its degenerate
        # group of local modes (the group is degenerate, so compare subspaces).
        for order in 0:3
            members = findall(==(order), orders)
            for mode in members
                @test sum(overlaps[mode, members]) > 0.99
            end
        end
        # Displaced oscillator: every local beta shifts by the same amount.
        k0 = 2pi / grin.lambda0
        delta = (k0 * n_c^2 * rho / radius)^2 * grin.core_radius^2 / grin.NA^2
        expected = delta / (2 * modes.beta0[1])
        shifts = local_modes.beta[1:10] .- sort(modes.beta0; rev=true)[1:10]
        @test all(abs.(shifts .- expected) .< 0.02 * expected)
    end

    @testset "SI six-mode CMT matches Qiu et al. Fig. 3e" begin
        fiber = StepIndex(lambda0=1.3e-6, core_radius=25e-6, NA=0.22)
        modes = compute_fiber_modes(fiber, Silica(), 6; grid_size=201,
                                    grid_half_width=50e-6)
        coupling = BendCoupling(fiber, modes; elasto_optic=false)
        Q = bend_coupling_matrix(coupling, 0.0, 1 / 0.01)
        # The paper's LP11 pair is rotated ~45 degrees; its colour-bar
        # extremes (+4320, -4123) 1/m give the invariant LP01-LP11 norm.
        @test isapprox(norm(Q[1, 2:3]), hypot(4320, 4123); rtol=5e-3)
        neff = modes.beta0 .* 1.3e-6 ./ (2pi)
        @test all(1.4461 .< neff .< 1.4469)
        @test norm(Q .- transpose(Q)) == 0
        @test all(abs.(diag(Q)) .< 1e-9 * maximum(abs, Q))
    end

    @testset "Nonlinear RK4IP with bends converges to an ODE reference" begin
        fiber, props, parameters, field = _macrobend_si_problem(;
            nt=2^8, window=2.0, fiber_length=0.01)
        coupling = BendCoupling(fiber, props)
        profile = PiecewiseCurvature([0.003, 0.007, 0.0095],
                                     [1 / 0.01, 0.0], [0.0, -1 / 0.02])
        bend = Macrobend(coupling, profile)
        reference = solve_mmgnlse(field, parameters, 2.5e-5;
                                  method=_MB.Vern9(), bend)
        # At R = 1 cm the local-mode spread is ~1.8e4 1/m, so Kerr acts on a
        # ~0.3 mm modal beat pattern; RK4IP is asymptotic once dz resolves it.
        errors = map((1.25e-4, 6.25e-5)) do dz
            solution = solve_mmgnlse(field, parameters, dz; bend)
            @test solution.cache.bend.propagator_builds <= 6
            norm(solution.fields[:, :, :, end] .- reference.fields[:, :, :, end]) /
                norm(reference.fields[:, :, :, end])
        end
        @test errors[2] < 1e-6
        @test log2(errors[1] / errors[2]) > 3.7
    end

    @testset "Bend parameterizations" begin
        @testset "P1 bump basis" begin
            parameters = [40.0, -60.0, 0.05, 0.12, 0.02, 0.03, 0.3, 1.1]
            function bump_x(theta, s)
                profile = BumpCurvature(; curvature=theta[1:2],
                    center=theta[3:4], half_width=theta[5:6],
                    angle=theta[7:8])
                return curvature_vector(profile, s)[1]
            end
            s = 0.105
            gradient = ForwardDiff.gradient(theta -> bump_x(theta, s), parameters)
            finite = map(eachindex(parameters)) do k
                h = 1e-6 * max(1.0, abs(parameters[k]))
                up = copy(parameters); up[k] += h
                down = copy(parameters); down[k] -= h
                (bump_x(up, s) - bump_x(down, s)) / 2h
            end
            @test isapprox(gradient, finite; rtol=1e-6, atol=1e-6)
            @test_throws ArgumentError BumpCurvature(; curvature=[150.0],
                center=[0.1], half_width=0.02)
        end

        @testset "P2 shaper spline" begin
            actuators = 0.05 .+ 0.022 .* (1:5)
            displacement = [2.0, -1.0, 3.0, 0.5, -2.0] .* 1e-3
            shaper(d) = ShaperSpline(; actuator_z=actuators, displacement=d,
                entry_z=0.05, exit_z=0.05 + 0.022 * 6, start=0.03)
            profile = shaper(displacement)
            for (i, zeta) in enumerate(profile.knots)
                interval = min(i, length(profile.knots) - 1)
                y, _, _ = _MB._shaper_spline_derivatives(
                    profile.knots, profile.values, profile.second,
                    interval, zeta)
                @test isapprox(y, profile.values[i]; atol=1e-15)
            end
            @test shaper_arc_length(profile) > 0.022 * 6
            @test isapprox(shaper_curvature(profile, profile.arc[1] + 1e-9), 0.0;
                           atol=1e-3)
            flat = shaper(zeros(5))
            @test shaper_arc_length(flat) ≈ 0.022 * 6
            @test all(iszero, (curvature_vector(flat, 0.1)))
            s = 0.03 + 0.5 * shaper_arc_length(profile)
            gradient = ForwardDiff.gradient(d -> shaper_curvature(shaper(d), s),
                                            displacement)
            finite = map(1:5) do k
                h = 1e-9
                up = copy(displacement); up[k] += h
                down = copy(displacement); down[k] -= h
                (shaper_curvature(shaper(up), s) -
                 shaper_curvature(shaper(down), s)) / 2h
            end
            @test isapprox(gradient, finite; rtol=1e-5)
            # The outside of a bend toward +displacement points along -angle.
            kappa = shaper_curvature(profile, s)
            @test curvature_vector(profile, s)[1] ≈ -kappa
        end

        @testset "Discretization and step grid" begin
            profile = BumpCurvature(; curvature=[50.0], center=[0.01],
                                    half_width=0.004)
            cells = discretize_curvature(profile, collect(0:0.001:0.02))
            @test cells.kappa_x[11] ≈ 50 * (1 + cospi(0.5 / 4)) / 2
            steps, saved = _MB._bend_step_grid(0.02, 0.003, nothing,
                                               [0.0045, 0.013])
            @test any(abs.(steps .- 0.0045) .< 1e-15)
            @test any(abs.(steps .- 0.013) .< 1e-15)
            @test saved == [0.0, 0.02]
        end
    end

    @testset "bent steps use the v1 engine's kernels" begin
        # Bends used the v0 reference contractions on every step; now the dense
        # GEMM and nodal evaluators run inside bent and straight steps alike.
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(2^8, 4.0))
        fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
        L = 0.004
        field = gaussian_pulse(domain, 6; peak_power=5e4, fwhm=0.3)
        function bent(representation; method=RK4IP(), step=5e-5)
            props = compute_fiber_properties(fiber, Silica(), 6;
                                             overlap_representation=representation)
            bend = Macrobend(BendCoupling(fiber, props), UniformBend(0.01; stop=L))
            return solve_mmgnlse(field, MMGNLSEParameters(domain, props; length=L), step;
                                 bend, method)
        end
        dense, nodal = bent(:dense), bent(:quadrature)
        @test dense.cache.evaluator === :dense
        @test nodal.cache.evaluator in (:nodal, :nodal_streaming)
        A = get_spectral_field(dense)
        relative(B) = sqrt(sum(abs2, B - A) / sum(abs2, A))
        @test relative(get_spectral_field(nodal)) < 1e-5     # dense S carries its grid error
        @test relative(get_spectral_field(bent(:dense; method=Tsit5(), step=6.25e-6))) < 1e-5
    end
end
