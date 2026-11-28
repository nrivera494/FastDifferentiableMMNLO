using Test
using PulsePropagation
using LinearAlgebra
using Random

const _SK = PulsePropagation

_sk_relerr(a, b) = norm(a .- b) / norm(b)
_sk_kind(S; kwargs...) = _SK._mmgnlse_scalar_cp_kernel_kind(S; kwargs...)
_sk_entry(S, a, b, c, d) =
    sum(S.λ .* S.U[1][a, :] .* S.U[2][b, :] .* S.U[3][c, :] .* S.U[4][d, :])

function _sk_parameters(S, nt; raman=false, beta=nothing, length_m=0.01,
                        n2=2.6e-20)
    nm = _SK.num_spatial_modes(S)
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space),
                           TimeGrid(nt, 8.0))
    beta === nothing && (beta = TaylorBeta(zeros(1, nm)))
    return MMGNLSEParameters(domain; length=length_m, beta, S, n2,
        omega0=2pi * 2.99792458e-4 / 1.064e-6,
        raman=raman ? Silica().raman : NoRaman())
end

function _sk_nonlinear(S, parameters, field_w, kernel)
    nt, nm = size(field_w)
    cache = _SK._mmgnlse_solver_cache(parameters)
    workspace = _SK._mmgnlse_scalar_cp_workspace(S, nt, nm; kernel)
    out = similar(field_w)
    _SK._mmgnlse_scalar_cp_nonlinear!(out, field_w, cache, workspace)
    # A second call exercises the cached Raman filter.
    _SK._mmgnlse_scalar_cp_nonlinear!(out, field_w, cache, workspace)
    return out, _SK._mmgnlse_scalar_cp_kernel_kind(workspace)
end

@testset "Scalar CP kernels" begin
    fiber = GRIN(lambda0=1.064e-6, core_radius=26e-6,
                 NA=1.47 * sqrt(2 * 8.8e-3))
    nmodes = 15                      # HG groups 0-4
    analytic_props = compute_fiber_properties(fiber, Silica(), nmodes;
        mode_basis=:HG, beta_order=3, dispersion_span=8.0,
        overlap_representation=:analytic_quadrature_cp,
        grid_size=129, grid_half_width=1.6 * 26e-6)
    analytic = analytic_props.S
    rng = MersenneTwister(5)
    factor = randn(rng, 6, 17)
    weights = randn(rng, 17) .* 1e10          # includes negative weights
    symmetric = MMGNLSECPDecomposition(weights, ntuple(_ -> copy(factor), 4);
                                       layout=:spatial, nmodes=6)

    @testset "Kernel selection" begin
        @test _sk_kind(symmetric) === :symmetric
        @test _sk_kind(analytic) === :separable
        raw = grin_hg_overlap_quadrature_cp(fiber, 10; quadrature_order=8)
        @test _sk_kind(raw) === :separable
        complex_cp = MMGNLSECPDecomposition(abs.(weights),
            ntuple(_ -> ComplexF64.(factor) .* cis(0.3), 4);
            layout=:spatial, nmodes=6)
        @test _sk_kind(complex_cp) === :general
        untied = MMGNLSECPDecomposition(weights,
            (factor, factor, factor, factor .+ 1e-13); layout=:spatial, nmodes=6)
        @test _sk_kind(untied) === :general
        # Any change to a factor entry disables the separable structure.
        perturbed_factor = copy(analytic.U[1])
        perturbed_factor[3, 5] += 1e-10
        perturbed = MMGNLSECPDecomposition(analytic.λ,
            ntuple(_ -> copy(perturbed_factor), 4); layout=:spatial,
            nmodes=nmodes)
        @test _sk_kind(perturbed) === :symmetric
        # A square-rank symmetric CP that is not Hermite-Gauss stays dense.
        square_factor = randn(rng, nmodes, 81)
        square = MMGNLSECPDecomposition(rand(rng, 81),
            ntuple(_ -> copy(square_factor), 4);
            layout=:spatial, nmodes=nmodes)
        @test _sk_kind(square) === :symmetric

        @test _SK._mmgnlse_with_scalar_cp_kernel(:general) do
            _sk_kind(analytic)
        end === :general
        @test _SK._mmgnlse_with_scalar_cp_kernel(:symmetric) do
            _sk_kind(analytic)
        end === :symmetric
        @test _sk_kind(analytic) === :separable
        @test_throws ArgumentError _sk_kind(complex_cp; kernel=:symmetric)
        @test_throws ArgumentError _sk_kind(symmetric; kernel=:separable)
        @test_throws ArgumentError _SK._mmgnlse_with_scalar_cp_kernel(
            () -> nothing, :fast)
        workspace = _SK._mmgnlse_with_scalar_cp_kernel(:general) do
            _SK._mmgnlse_scalar_cp_workspace(analytic, 4, nmodes)
        end
        @test workspace.cp isa _SK.CPFastRHSCache
        # The adjoint VJP reads the general cache's buffers.
        adjoint_workspace = _SK._mmgnlse_scalar_cp_adjoint_workspace(
            zeros(ComplexF64, 16, nmodes, 1), analytic,
            (ha=zeros(ComplexF64, 16), hb=zeros(ComplexF64, 16)))
        @test adjoint_workspace.cp isa _SK.CPFastRHSCache
    end

    @testset "One evaluation matches the general path" begin
        for (S, expected) in ((symmetric, :symmetric), (analytic, :separable)),
            nt in (1, 64), raman in (false, true)
            nt == 1 && raman && continue
            nm = _SK.num_spatial_modes(S)
            parameters = _sk_parameters(S, nt; raman)
            field_w = randn(MersenneTwister(nt + nm), ComplexF64, nt, nm) .* 20
            reference, reference_kind = _sk_nonlinear(
                S, parameters, field_w, :general)
            @test reference_kind === :general
            fast, kind = _sk_nonlinear(S, parameters, field_w, :auto)
            @test kind === expected
            @test _sk_relerr(fast, reference) < 1e-12
            if expected === :separable
                dense, dense_kind = _sk_nonlinear(
                    S, parameters, field_w, :symmetric)
                @test dense_kind === :symmetric
                @test _sk_relerr(dense, reference) < 1e-12
            end
        end
    end

    @testset "Large evaluation" begin
        # A longer time grid (larger FFT plans and gemms) with Raman.
        nt = 1024
        parameters = _sk_parameters(analytic, nt; raman=true)
        field_w = randn(MersenneTwister(21), ComplexF64, nt, nmodes) .* 20
        reference, _ = _sk_nonlinear(analytic, parameters, field_w, :general)
        for kernel in (:symmetric, :separable)
            fast, kind = _sk_nonlinear(analytic, parameters, field_w, kernel)
            @test kind === kernel
            @test _sk_relerr(fast, reference) < 1e-12
        end
    end

    @testset "solve_mmgnlse matches the general path" begin
        # A physical tied CP that is not Hermite-Gauss structured: the
        # sampled-mode Gauss-Legendre quadrature of the same fiber.
        sampled = compute_fiber_properties(fiber, Silica(), nmodes;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:quadrature_cp,
            overlap_quadrature_order=40, grid_size=129,
            grid_half_width=1.6 * 26e-6).S
        for (S, expected) in ((analytic, :separable), (sampled, :symmetric)),
            nt in (1, 64), raman in (false, true)
            nt == 1 && raman && continue
            nm = _SK.num_spatial_modes(S)
            beta = analytic_props.beta
            parameters = _sk_parameters(S, nt; raman, beta, length_m=0.01)
            coefficients = cis.(2pi .* rand(MersenneTwister(3), nm)) ./ sqrt(nm)
            # Tens of radians of nonlinear phase over the 100 steps.
            power = 1.5e6
            field = nt == 1 ?
                reshape(ComplexF64.(sqrt(power) .* coefficients), 1, nm, 1) :
                gaussian_pulse(parameters.domain, nm; peak_power=power,
                               fwhm=1.0, coefficients=coefficients)
            reference = _SK._mmgnlse_with_scalar_cp_kernel(:general) do
                solve_mmgnlse(field, parameters, 1e-4)
            end
            fast = solve_mmgnlse(field, parameters, 1e-4)
            @test length(fast.cache.integration_z) == 101
            @test reference.cache.evaluator === :scalar_cp_general
            @test fast.cache.evaluator === Symbol(:scalar_cp_, expected)
            @test fast.z == reference.z
            @test _sk_relerr(fast.fields, reference.fields) < 1e-10
            linear = solve_mmgnlse(field, _sk_parameters(S, nt; raman, beta,
                                   length_m=0.01, n2=0.0), 1e-4)
            # The comparison is meaningful: the nonlinearity changes the field.
            @test _sk_relerr(linear.fields[:, :, :, end],
                             reference.fields[:, :, :, end]) > 0.1
        end
    end

    @testset "Analytic GRIN Hermite-Gauss overlap" begin
        labels = analytic_props.modes.labels
        g = maximum(label.order for label in labels)
        @test analytic_props.config.overlap.representation ===
              :analytic_quadrature_cp
        @test analytic_props.config.overlap.quadrature_order == 2g + 1
        @test cp_rank(analytic) == (2g + 1)^2
        @test cp_is_symmetric(analytic)
        q = 2pi / fiber.lambda0 * fiber.NA / fiber.core_radius
        @test isapprox(_sk_entry(analytic, 1, 1, 1, 1), q / 2pi; rtol=1e-13)
        # Exact for any order >= 2g + 1.
        higher = compute_fiber_properties(fiber, Silica(), nmodes;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:analytic_quadrature_cp,
            overlap_quadrature_order=2g + 6, grid_size=129,
            grid_half_width=1.6 * 26e-6).S
        @test cp_rank(higher) == (2g + 6)^2
        @test _sk_kind(higher) === :separable
        index_rng = MersenneTwister(9)
        indices = [Tuple(rand(index_rng, 1:nmodes, 4)) for _ in 1:300]
        reference = [_sk_entry(analytic, i...) for i in indices]
        @test maximum(abs, reference) > 0.1 * q / 2pi
        @test maximum(abs, [_sk_entry(higher, i...) for i in indices] .-
                      reference) < 1e-12 * maximum(abs, reference)
        # Agreement with the sampled-mode quadrature on the same returned
        # modes (so including their signs), up to sampling and interpolation
        # error.
        sampled = compute_fiber_properties(fiber, Silica(), nmodes;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:quadrature_cp,
            overlap_quadrature_order=64, grid_size=193,
            grid_half_width=1.6 * 26e-6)
        analytic_fine = compute_fiber_properties(fiber, Silica(), nmodes;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:analytic_quadrature_cp,
            grid_size=193, grid_half_width=1.6 * 26e-6)
        @test sampled.modes.fields == analytic_fine.modes.fields
        @test cp_relative_error(sampled.S, analytic_fine.S) < 1e-3
        # Rows are signed like the given modes. (Flipping every odd-order HG
        # mode, as the sampled normalization does, leaves S unchanged because
        # nonzero overlaps have an even total order; flip one mode instead.)
        modes = analytic_fine.modes
        flipped = copy(modes.fields)
        flipped[:, :, 2] .*= -1
        aligned = _SK._grin_hg_aligned_quadrature_cp(fiber, labels, flipped,
            modes.x, modes.y; quadrature_order=2g + 1)
        @test _sk_kind(aligned) === :separable
        flipped_sampled = mode_overlap_quadrature_cp(flipped, modes.x, modes.y;
                                                     quadrature_order=64)
        @test cp_relative_error(flipped_sampled, aligned) < 1e-3
        @test cp_relative_error(flipped_sampled, analytic_fine.S) > 0.1
        # The default representation and order are unchanged.
        default_props = compute_fiber_properties(fiber, Silica(), 6;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:quadrature_cp)
        @test default_props.config.overlap.quadrature_order == 48
        expected = mode_overlap_quadrature_cp(default_props.modes;
                                              quadrature_order=48)
        @test default_props.S.λ == expected.λ
        @test default_props.S.U == expected.U
        # The automatic default for a few GRIN modes is the dense tensor.
        auto = compute_fiber_properties(fiber, Silica(), 3;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0).config.overlap
        @test auto.requested === :auto && auto.representation === :dense
        @test_throws ArgumentError compute_fiber_properties(fiber, Silica(), 6;
            mode_basis=:LP, beta_order=3, dispersion_span=8.0,
            overlap_representation=:analytic_quadrature_cp)
        @test_throws ArgumentError compute_fiber_properties(
            StepIndex(lambda0=1.064e-6, core_radius=25e-6, NA=0.22),
            Silica(), 3; beta_order=3, dispersion_span=8.0,
            overlap_representation=:analytic_quadrature_cp)
        @test_throws ArgumentError compute_fiber_properties(fiber, Silica(), 6;
            mode_basis=:HG, beta_order=3, dispersion_span=8.0,
            overlap_representation=:analytic_quadrature_cp,
            overlap_quadrature_order=4)
    end

    @testset "CPU macrobend path uses the fast kernels" begin
        nt = 32
        parameters = _sk_parameters(analytic, nt; raman=true,
                                    beta=analytic_props.beta, length_m=0.004)
        coefficients = cis.(2pi .* rand(MersenneTwister(4), nmodes)) ./
                       sqrt(nmodes)
        field = gaussian_pulse(parameters.domain, nmodes; peak_power=1e6,
                               fwhm=1.0, coefficients=coefficients)
        coupling = BendCoupling(fiber, analytic_props)
        profile = PiecewiseCurvature([0.001, 0.003], [1 / 0.02], [0.0])
        bend = Macrobend(coupling, profile)
        fast = solve_mmgnlse(field, parameters, 1e-4; bend)
        reference = _SK._mmgnlse_with_scalar_cp_kernel(:general) do
            solve_mmgnlse(field, parameters, 1e-4; bend)
        end
        @test fast.cache.bend.dense_steps > 0
        @test _SK._mmgnlse_scalar_cp_kernel_kind(fast.cache.workspace) ===
              :separable
        @test _sk_relerr(fast.fields, reference.fields) < 1e-10
        straight = solve_mmgnlse(field, parameters, 1e-4; saveat=0.002)
        zero_bend = solve_mmgnlse(field, parameters, 1e-4; saveat=0.002,
            bend=Macrobend(coupling, PiecewiseCurvature(
                [0.0, 0.004], [0.0], [0.0])))
        @test isapprox(zero_bend.fields, straight.fields; rtol=1e-12)
    end
end
