using LinearAlgebra

@testset "Automatic overlap representation" begin
    grin = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
    large = compute_fiber_properties(grin, Silica(), 21)
    @test large.S isa NodalOverlap                       # GRIN: quadrature at any M
    @test large.config.overlap.requested === :auto
    @test large.config.overlap.representation === :quadrature
    @test compute_fiber_properties(grin, Silica(), 6).S isa SpatialOverlap
    forced = compute_fiber_properties(grin, Silica(), 21; overlap_representation=:dense)
    @test forced.S isa SpatialOverlap
    # Exact GH quadrature vs dense sampled modes: equal to the grid sampling error.
    @test nodal_overlap_tensor(large.S) ≈ forced.S.values rtol=1e-6
    # The exact tied CP of a nodal overlap, for CP-only backends and compression.
    exact_cp = MMGNLSECPDecomposition(large.S)
    @test cp_rank(exact_cp) == PulsePropagation.nodal_count(large.S)
    @test cp_reconstruct_mmgnlse(exact_cp) ≈ nodal_overlap_tensor(large.S) rtol=1e-12
    compressed = cp_compress(large.S; error=1e-2, max_rank=200)
    @test compressed.relative_error <= 1e-2
    small = compute_fiber_properties(grin, Silica(), 10; overlap_representation=:dense)
    step = StepIndex(; lambda0=1550e-9, core_radius=25e-6, NA=0.14)     # V ≈ 14
    @test compute_fiber_properties(step, Silica(), 6).S isa SpatialOverlap
    @test compute_fiber_properties(step, Silica(), 20).S isa NodalOverlap
    # A memory cap below M⁴ values also selects the quadrature.
    @test compute_fiber_properties(step, Silica(), 6;
                                   overlap_max_tensor_bytes=1000).S isa NodalOverlap

    @testset "step-index polar rule" begin
        fiber = StepIndex(; lambda0=1550e-9, core_radius=10e-6, NA=0.14)
        polar = compute_fiber_properties(fiber, Silica(), 6; overlap_representation=:quadrature)
        @test polar.S isa NodalOverlap
        errors = map((129, 257)) do n
            dense = compute_fiber_properties(fiber, Silica(), 6; grid_size=n,
                                             overlap_representation=:dense)
            norm(nodal_overlap_tensor(polar.S) .- dense.S.values) / norm(dense.S.values)
        end
        @test errors[2] < errors[1] / 2            # the dense grid converges to it
        @test errors[2] < 1e-3
    end

    @testset "sampled-grid rule for custom profiles" begin
        x = collect(range(-30e-6, 30e-6; length=61))
        profile = IndexProfile((xx, yy, λ) -> silica_refractive_index(λ) +
                               0.01exp(-(xx^2 + yy^2) / (8e-6)^2); lambda0=1550e-9, x, y=x)
        dense = compute_fiber_properties(profile, Silica(), 4; overlap_representation=:dense)
        grid = compute_fiber_properties(profile, Silica(), 4; overlap_representation=:quadrature)
        @test grid.S isa NodalOverlap
        # Repeated solves return the same modes, also inside the degenerate LP11 pair.
        @test mode_fields(grid) == mode_fields(dense)
        @test nodal_overlap_tensor(grid.S) ≈ dense.S.values rtol=1e-12
    end

    @testset "staged tied CP" begin
        S = small.S.values
        first = cp_compress_tied(S, 30; maxiter=300, schedule=(0.02,))
        staged = cp_compress_tied(S, 30; maxiter=300, schedule=(0.02, 0.005))
        @test staged.relative_error <= first.relative_error * (1 + 1e-12)
        @test norm(cp_reconstruct_mmgnlse(staged) .- S) / norm(S) ≈ staged.relative_error rtol=1e-6
        early = cp_compress_tied(S, 30; maxiter=300, target_error=0.5)
        @test early.relative_error <= 0.5
    end
end

@testset "parameters from fiber properties" begin
    g = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
    props = compute_fiber_properties(g, Silica(), 6)
    domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(256, 4.0))
    p = MMGNLSEParameters(domain, props; length=0.1)
    @test p.beta === props.beta && p.n2 == props.n2 && p.omega0 == props.omega0
    @test p.raman == props.raman
    pol = MMGNLSEDomain(degrees_of_freedom(:time, :space, :polarization), TimeGrid(256, 4.0))
    @test_throws ArgumentError MMGNLSEParameters(pol, props; length=0.1)
    lin = compute_fiber_properties(g, Silica(), 6; polarization=:linear)
    pl = MMGNLSEParameters(pol, lin; length=0.1, alpha=0.1)
    @test size(pl.beta.coefficients, 3) == 2
    A0 = gaussian_pulse(pol, 6; peak_power=1e3, fwhm=0.1, npolarizations=2)
    @test all(isfinite, get_temporal_field(solve_mmgnlse(A0, pl, 1e-3)))
    vec = compute_fiber_properties(g, Silica(), 6; polarization=:vector)
    @test MMGNLSEParameters(domain, vec; length=0.1).S isa VectorNodalOverlap
end
