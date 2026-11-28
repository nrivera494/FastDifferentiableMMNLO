using LinearAlgebra
using Random

function _nd_parameters(S, nm, np; raman=AgarwalRaman(), alpha=0.02, gain=0.01,
                        nt=64, length_m=4e-3)
    grid = TimeGrid(nt, 4.0)
    dofs = np == 2 ? degrees_of_freedom(:time, :space, :polarization) :
                     degrees_of_freedom(:time, :space)
    domain = MMGNLSEDomain(dofs, grid)
    coefficients = zeros(4, nm, np)
    for m in 1:nm, p in 1:np
        coefficients[:, m, p] .= (0.03 * (m - 1) + 0.01 * (p - 1), 0.002 * (m - 1),
                                  -0.02, 1e-4)
    end
    parameters = MMGNLSEParameters(domain; length=length_m, alpha, gain,
        beta=TaylorBeta(coefficients), S, n2=2.3e-20, omega0=2pi * 193.4, raman)
    t = time_axis(grid)
    initial = zeros(ComplexF64, nt, nm, np)
    for m in 1:nm, p in 1:np
        initial[:, m, p] .= sqrt(2e3 / (nm * np)) .*
            exp.(-((t .- 0.03 * (m - 1)) ./ 0.32) .^ 2) .* cis.(0.17 .* t .+ 0.2 * m * p)
    end
    return parameters, initial
end

_nd_relerr(a, b) = norm(a .- b) / norm(b)

@testset "Nodal overlaps" begin
    rng = MersenneTwister(77)
    nm, q = 3, 9
    values = randn(rng, nm, q) .* 1e4          # mode values in m^-1
    weights = (rand(rng, q) .+ 0.1) .* 1e-8    # positive node weights (m^2)
    nodal = NodalOverlap(values, weights)
    dense = nodal_overlap_tensor(nodal)
    @test size(dense) == (nm, nm, nm, nm)
    # Spot-check the definition.
    @test dense[1, 2, 3, 1] ≈ sum(weights .* values[1, :] .* values[2, :] .*
                                  values[3, :] .* values[1, :])

    @testset "matches the dense tensor: np=$np, $(nameof(typeof(raman)))" for np in (1, 2),
            raman in (NoRaman(), AgarwalRaman(), AnisotropicRaman())
        p_nodal, initial = _nd_parameters(nodal, nm, np; raman)
        p_dense, _ = _nd_parameters(dense, nm, np; raman)
        fwd_nodal = solve_mmgnlse(initial, p_nodal, 5e-4; saveat=:steps)
        fwd_dense = solve_mmgnlse(initial, p_dense, 5e-4; saveat=:steps)
        @test fwd_nodal.cache.evaluator === :nodal
        @test _nd_relerr(fwd_nodal.fields, fwd_dense.fields) < 1e-12
        terminal = normalize(randn(MersenneTwister(5), ComplexF64, size(initial)))
        adj_nodal = solve_adjoint(terminal, p_nodal, 5e-4; forward_solution=fwd_nodal)
        adj_dense = solve_adjoint(terminal, p_dense, 5e-4; forward_solution=fwd_dense)
        @test _nd_relerr(get_spectral_field(adj_nodal; z=:initial),
                         get_spectral_field(adj_dense; z=:initial)) < 1e-11
        # Float32.
        single = solve_mmgnlse(initial, p_nodal, 5e-4; saveat=:steps, precision=:float32)
        @test eltype(single.fields) === ComplexF32
        @test _nd_relerr(ComplexF64.(single.fields), fwd_dense.fields) < 5e-6
    end

    @testset "fallbacks: Tsit5 and the continuous adjoint" begin
        p_nodal, initial = _nd_parameters(nodal, nm, 2; raman=AnisotropicRaman())
        p_dense, _ = _nd_parameters(dense, nm, 2; raman=AnisotropicRaman())
        a = solve_mmgnlse(initial, p_nodal, 5e-4; method=Tsit5())
        b = solve_mmgnlse(initial, p_dense, 5e-4; method=Tsit5())
        @test _nd_relerr(a.fields, b.fields) < 1e-12
        terminal = normalize(randn(MersenneTwister(6), ComplexF64, size(initial)))
        fa = solve_mmgnlse(initial, p_nodal, 5e-4; saveat=:steps)
        fb = solve_mmgnlse(initial, p_dense, 5e-4; saveat=:steps)
        ca = solve_adjoint(terminal, p_nodal, 5e-4; forward_solution=fa,
                           adjoint_mode=:continuous)
        cb = solve_adjoint(terminal, p_dense, 5e-4; forward_solution=fb,
                           adjoint_mode=:continuous)
        @test _nd_relerr(get_spectral_field(ca; z=:initial),
                         get_spectral_field(cb; z=:initial)) < 1e-10
    end

    @testset "tied CP converts to nodes" begin
        rng = MersenneTwister(8)
        factor = 0.2 .+ rand(rng, nm, 5)
        cp = MMGNLSECPDecomposition(fill(2e9, 5), ntuple(_ -> copy(factor), 4);
                                    layout=:spatial, nmodes=nm)
        from_cp = NodalOverlap(cp)
        @test nodal_overlap_tensor(from_cp) ≈ cp_reconstruct_mmgnlse(cp) rtol=1e-12
        p_cp, initial = _nd_parameters(cp, nm, 1; alpha=0, gain=0)
        p_nd, _ = _nd_parameters(from_cp, nm, 1; alpha=0, gain=0)
        @test _nd_relerr(solve_mmgnlse(initial, p_nd, 5e-4).fields,
                         solve_mmgnlse(initial, p_cp, 5e-4).fields) < 1e-12
        @test_throws ArgumentError NodalOverlap(MMGNLSECPDecomposition(
            fill(1.0, 5), (factor, factor, factor, factor .+ 1e-3);
            layout=:spatial, nmodes=nm))
    end
end
