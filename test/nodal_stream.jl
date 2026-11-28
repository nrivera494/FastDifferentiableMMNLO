using LinearAlgebra
using Random

const _NS = PulsePropagation

@testset "Streaming Hermite-Gauss nodal evaluator" begin
    fiber = GRIN(lambda0=1.064e-6, core_radius=26e-6, NA=1.47 * sqrt(2 * 8.8e-3))
    nmodes = 15                                   # HG groups 0-4
    common = (mode_basis=:HG, beta_order=3, dispersion_span=8.0, grid_size=129,
              grid_half_width=1.6 * 26e-6)
    analytic = compute_fiber_properties(fiber, Silica(), nmodes;
        overlap_representation=:analytic_quadrature_cp, common...)
    nodal = compute_fiber_properties(fiber, Silica(), nmodes;
        overlap_representation=:quadrature, common...)
    @test nodal.S isa NodalOverlap
    @test nodal.S.transform isa _NS.HGNodalTransform
    @test nodal.S.exact
    # Same tensor as the analytic CP.
    @test nodal_overlap_tensor(nodal.S) ≈ cp_reconstruct_mmgnlse(analytic.S) rtol=1e-12

    function setup(props, raman; nt=256, window=8.0, n2=props.n2)
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, window))
        parameters = MMGNLSEParameters(domain; length=2e-3, beta=props.beta,
            S=props.S, n2, omega0=props.omega0, raman, alpha=0.05, gain=0.02)
        coefficients = cis.(2pi .* rand(MersenneTwister(3), nmodes)) ./ sqrt(nmodes)
        field = gaussian_pulse(domain, nmodes; peak_power=3e6, fwhm=0.2, coefficients)
        return parameters, field
    end

    for raman in (NoRaman(), AgarwalRaman(), AnisotropicRaman())
        @testset "$(nameof(typeof(raman)))" begin
            p_cp, field = setup(analytic, raman)
            p_nd, _ = setup(nodal, raman)
            reference = solve_mmgnlse(field, p_cp, 1e-4; saveat=:steps)
            streamed = solve_mmgnlse(field, p_nd, 1e-4; saveat=:steps)
            @test streamed.cache.evaluator === :nodal_streaming
            @test norm(streamed.fields .- reference.fields) / norm(reference.fields) < 1e-11
            # The comparison is meaningful: the run is strongly nonlinear.
            linear = solve_mmgnlse(field, setup(nodal, raman; n2=0.0)[1], 1e-4)
            @test norm(linear.fields[:, :, :, end] .- reference.fields[:, :, :, end]) /
                  norm(reference.fields[:, :, :, end]) > 0.05

            # Several time chunks exercise the wrap-around and Raman warm-up.
            cache = _NS._mmgnlse_solver_cache(p_nd)
            chunked = _NS._StreamingNodalEvaluator(nodal.S, cache, p_nd, 256; nchunks=5)
            single = _NS._StreamingNodalEvaluator(nodal.S, cache, p_nd, 256; nchunks=1)
            field_w = ifft(field, 1)
            a, b = similar(field_w), similar(field_w)
            _NS._evaluate_nonlinear!(a, field_w, chunked, p_nd, cache)
            _NS._evaluate_nonlinear!(b, field_w, single, p_nd, cache)
            @test norm(a .- b) / norm(b) < 1e-13

            # Streamed VJP (two passes, causal and anti-causal Raman recursions)
            # against the full-array reference, with and without time chunks.
            lambda_w = randn(MersenneTwister(6), ComplexF64, size(field_w))
            reference_vjp = similar(field_w)
            _NS._stream_reference_vjp!(reference_vjp, field_w, lambda_w, single, p_nd, cache)
            for evaluator in (single, chunked)
                streamed_vjp = similar(field_w)
                _NS._evaluate_nonlinear_vjp!(streamed_vjp, field_w, lambda_w, evaluator, p_nd, cache)
                @test norm(streamed_vjp .- reference_vjp) / norm(reference_vjp) < 1e-11
            end

            # Discrete adjoint (through the streamed VJP).
            terminal = normalize(randn(MersenneTwister(4), ComplexF64, size(field)))
            adj_cp = solve_adjoint(terminal, p_cp, 1e-4; forward_solution=reference)
            adj_nd = solve_adjoint(terminal, p_nd, 1e-4; forward_solution=streamed)
            @test norm(get_spectral_field(adj_nd; z=:initial) .-
                       get_spectral_field(adj_cp; z=:initial)) /
                  norm(get_spectral_field(adj_cp; z=:initial)) < 1e-10

            single_precision = solve_mmgnlse(field, p_nd, 1e-4; precision=:float32)
            @test single_precision.cache.evaluator === :nodal_streaming
            @test norm(single_precision.fields[:, :, :, end] .- reference.fields[:, :, :, end]) /
                  norm(reference.fields[:, :, :, end]) < 1e-5
        end
    end

    @testset "short windows fall back to the FFT nodal evaluator" begin
        p_nd, field = setup(nodal, AnisotropicRaman(); nt=64, window=1.0)
        @test solve_mmgnlse(field, p_nd, 1e-4).cache.evaluator === :nodal
    end

    @testset "LP modes through the rotated Hermite-Gauss rule" begin
        for nlp in (15, 13)      # complete groups; a partial last group
            lp_common = (mode_basis=:LP, beta_order=3, dispersion_span=8.0,
                         grid_size=161, grid_half_width=1.8 * 26e-6)
            dense_lp = compute_fiber_properties(fiber, Silica(), nlp;
                overlap_representation=:dense, lp_common...)
            nodal_lp = compute_fiber_properties(fiber, Silica(), nlp;
                overlap_representation=:quadrature, lp_common...)
            @test nodal_lp.S isa NodalOverlap
            @test nodal_lp.S.nmodes == nlp
            @test size(nodal_lp.S.transform.rotation) == (nlp, 15)
            # The rotated exact rule agrees with the grid overlaps to the grid's
            # own truncation error.
            S_dense = spatial_overlap(dense_lp)
            @test norm(nodal_overlap_tensor(nodal_lp.S) .- S_dense) / norm(S_dense) < 1e-8
            for raman in (AgarwalRaman(), AnisotropicRaman())
                p_dense, field = setup(dense_lp, raman)
                p_nodal, _ = setup(nodal_lp, raman)
                a = solve_mmgnlse(field[:, 1:nlp, :], p_nodal, 1e-4)
                b = solve_mmgnlse(field[:, 1:nlp, :], p_dense, 1e-4)
                @test a.cache.evaluator === :nodal_streaming
                @test norm(a.fields .- b.fields) / norm(b.fields) < 1e-8
                # Streamed VJP through the LP rotation.
                cache = _NS._mmgnlse_solver_cache(p_nodal)
                ev = _NS._StreamingNodalEvaluator(nodal_lp.S, cache, p_nodal, 256; nchunks=3)
                u = ifft(field[:, 1:nlp, :], 1)
                lambda_w = randn(MersenneTwister(8), ComplexF64, size(u))
                reference_vjp, streamed_vjp = similar(u), similar(u)
                _NS._stream_reference_vjp!(reference_vjp, u, lambda_w, ev, p_nodal, cache)
                _NS._evaluate_nonlinear_vjp!(streamed_vjp, u, lambda_w, ev, p_nodal, cache)
                @test norm(streamed_vjp .- reference_vjp) / norm(reference_vjp) < 1e-11
            end
        end
    end
end
