using Test
using LinearAlgebra
using PulsePropagation

const _VFD_Zygote = PulsePropagation.Zygote

# Identify HE11 (pair), TE01, TM01 and the HE21 pair among the first six
# vector modes of a circular step-index fiber: TE01 has E_z = 0 and TM01 has
# H_z = 0.
function _vfd_lp11_identify(modes)
    d = modes.diagnostics
    rest = 3:6
    te = rest[argmin(d.ez_fraction[rest])]
    tm = rest[argmin(d.hz_fraction[rest])]
    he21 = [k for k in rest if k != te && k != tm]
    n = modes.neff
    return (HE11=(n[1] + n[2]) / 2, TE01=n[te], TM01=n[tm], HE21=sum(n[he21]) / 2,
            HE21_members=n[he21], te=te, tm=tm, he21=he21)
end

function _vfd_exact_lp11(fiber, wavelength)
    exact = exact_step_index_vector_modes(fiber, Silica(), wavelength)
    pick(family, l) = first(m.neff for m in exact if m.family == family && m.l == l && m.m == 1)
    return (HE11=pick(:HE, 1), TE01=pick(:TE, 0), TM01=pick(:TM, 0), HE21=pick(:HE, 2))
end

_vfd_errors(fd, ex) = (HE11=fd.HE11 - ex.HE11, TE01=fd.TE01 - ex.TE01,
                       TM01=fd.TM01 - ex.TM01, HE21=fd.HE21 - ex.HE21)
_vfd_maxerr(err) = maximum(abs, values(err))

@testset "full-vector FD fiber modes" begin
    @testset "exact step-index references" begin
        # Published OpticalFibers.jl HE11 regression: a = 2 µm, λ = 1 µm,
        # n_core = 1.47, n_clad = 1.45.
        ref = exact_step_index_vector_modes(2e-6, 1.47, 1.45, 1e-6)
        @test ref[1].family == :HE && ref[1].l == 1 && ref[1].m == 1
        @test isapprox(ref[1].neff, 1.4631371608572663; atol=1e-11)
        # The exact roots satisfy the product form of the hybrid equation.
        fiber = StepIndex(lambda0=1.55e-6, core_radius=2.2e-6, NA=0.45)
        modes = exact_step_index_vector_modes(fiber, Silica(), 1.55e-6)
        families = [(m.family, m.l, m.m) for m in modes]
        @test families[1:4] == [(:HE, 1, 1), (:TE, 0, 1), (:HE, 2, 1), (:TM, 0, 1)]
        nc = PulsePropagation.silica_refractive_index(1.55e-6)
        ns = sqrt(nc^2 - 0.45^2)
        for m in modes
            m.family in (:HE, :EH) || continue
            l, u, w = m.l, m.u, m.w
            besselj = PulsePropagation.SpecialFunctions.besselj
            besselk = PulsePropagation.SpecialFunctions.besselk
            A = (besselj(l - 1, u) - besselj(l + 1, u)) / (2u * besselj(l, u))
            B = -(besselk(l - 1, w) + besselk(l + 1, w)) / (2w * besselk(l, w))
            D = 1 / u^2 + 1 / w^2
            lhs = (A + B) * (nc^2 * A + ns^2 * B)
            rhs = l^2 * m.neff^2 * D^2
            @test isapprox(lhs, rhs; rtol=1e-9)
        end
    end

    # (a) weakly guiding: a = 4.5 µm, NA = 0.14 at 1.55 µm (V = 2.55). LP11 is
    # within 6% of its cutoff (w ≈ 0.48), so the zero-field boundary must sit
    # far out: a 40 µm half width keeps its effect near 1e-7.
    @testset "weakly guiding step index at 1.55 µm vs exact" begin
        λ = 1.55e-6
        fiber = StepIndex(lambda0=λ, core_radius=4.5e-6, NA=0.14)
        ex = _vfd_exact_lp11(fiber, λ)
        # exact ordering for this V: TE01 > TM01 > HE21 (splittings ~2e-6, 6e-6)
        @test ex.TE01 > ex.TM01 > ex.HE21
        errors = []
        for N in (160, 320)
            modes = solve_vector_modes(fiber, Silica(), λ; nmodes=6, grid_size=N, half_width=40e-6)
            fd = _vfd_lp11_identify(modes)
            push!(errors, _vfd_errors(fd, ex))
            @test maximum(abs, real.(diag(modes.gram)) .- 1) < 1e-10
            @test maximum(abs, modes.gram - I) < 1e-8
            if N == 320
                @test _vfd_maxerr(errors[end]) < 1e-5
                @test fd.TE01 > fd.TM01 > maximum(fd.HE21_members)
                @test isapprox(fd.TM01 - fd.HE21, ex.TM01 - ex.HE21; rtol=0.05)
                @test isapprox(fd.TE01 - fd.TM01, ex.TE01 - ex.TM01; rtol=0.25)
            end
        end
        for family in (:HE11, :TE01, :TM01, :HE21)
            ratio = abs(errors[1][family]) / abs(errors[2][family])
            @test 3.0 < ratio < 5.0
        end
    end

    # The same fiber at 1.2 µm (V = 3.30, LP11 w ≈ 2) fits a 16 µm half width.
    @testset "weakly guiding step index at 1.2 µm vs exact" begin
        λ = 1.2e-6
        fiber = StepIndex(lambda0=λ, core_radius=4.5e-6, NA=0.14)
        ex = _vfd_exact_lp11(fiber, λ)
        # exact ordering for this V: TE01 > TM01 > HE21 (splittings ~1e-6)
        @test ex.TE01 > ex.TM01 > ex.HE21
        errors = []
        for N in (96, 192)
            modes = solve_vector_modes(fiber, Silica(), λ; nmodes=6, grid_size=N, half_width=16e-6)
            fd = _vfd_lp11_identify(modes)
            err = _vfd_errors(fd, ex)
            push!(errors, err)
            # power normalization and orthogonality
            @test maximum(abs, real.(diag(modes.gram)) .- 1) < 1e-10
            @test maximum(abs, modes.gram - I) < 1e-8
            @test modes.groups[1] == [1, 2]
            @test abs(modes.neff[1] - modes.neff[2]) < 1e-12
            if N == 192
                @test _vfd_maxerr(err) < 5e-6
                # splittings are far more accurate than absolute values
                @test abs((fd.TE01 - fd.TM01) - (ex.TE01 - ex.TM01)) < 3e-7
                @test abs((fd.TM01 - fd.HE21) - (ex.TM01 - ex.HE21)) < 3e-7
                @test fd.TE01 > fd.TM01 > maximum(fd.HE21_members)
            end
        end
        # second-order convergence of every family
        for family in (:HE11, :TE01, :TM01, :HE21)
            ratio = abs(errors[1][family]) / abs(errors[2][family])
            @test 3.0 < ratio < 5.5
        end
    end

    # (b) high contrast: a = 2.2 µm, NA = 0.45 at 1.55 µm (V = 4.01); the LP11
    # splittings are ~1e-4 to 1e-3 and the exact order is TE01 > HE21 > TM01.
    # (Near the LP11 cutoff, e.g. a = 1.5 µm, the exact order is TE01 > TM01 >
    # HE21 instead; the HE21 shift overtakes TM01 when the interface log-slope
    # of the radial field exceeds 3.)
    @testset "high-contrast step index vs exact" begin
        λ = 1.55e-6
        fiber = StepIndex(lambda0=λ, core_radius=2.2e-6, NA=0.45)
        ex = _vfd_exact_lp11(fiber, λ)
        @test ex.TE01 > ex.HE21 > ex.TM01
        errors = []
        for N in (96, 192)
            modes = solve_vector_modes(fiber, Silica(), λ; nmodes=6, grid_size=N, half_width=6.6e-6)
            fd = _vfd_lp11_identify(modes)
            err = _vfd_errors(fd, ex)
            push!(errors, err)
            @test maximum(abs, real.(diag(modes.gram)) .- 1) < 1e-10
            @test maximum(abs, modes.gram - I) < 1e-8
            @test modes.diagnostics.ez_fraction[fd.te] < 1e-6   # pure TE
            @test modes.diagnostics.hz_fraction[fd.tm] < 1e-6   # pure TM
            if N == 192
                @test _vfd_maxerr(err) < 6e-5
                @test fd.TE01 > minimum(fd.HE21_members) > fd.TM01
                @test isapprox(fd.TE01 - fd.TM01, ex.TE01 - ex.TM01; rtol=0.03)
                @test isapprox(fd.TE01 - fd.HE21, ex.TE01 - ex.HE21; rtol=0.03)
                @test isapprox(fd.HE21 - fd.TM01, ex.HE21 - ex.TM01; rtol=0.3)
            end
        end
        for family in (:HE11, :TE01, :TM01, :HE21)
            ratio = abs(errors[1][family]) / abs(errors[2][family])
            @test 2.8 < ratio < 5.5
        end
    end

    @testset "twelve modes including EH11, HE31, HE12" begin
        λ = 1.55e-6
        fiber = StepIndex(lambda0=λ, core_radius=2.8e-6, NA=0.45)   # V = 5.11
        exact = exact_step_index_vector_modes(fiber, Silica(), λ)
        @test [(m.family, m.l) for m in exact] ==
              [(:HE, 1), (:TE, 0), (:HE, 2), (:TM, 0), (:EH, 1), (:HE, 3), (:HE, 1)]
        exact_list = reduce(vcat, [fill(m.neff, m.multiplicity) for m in exact])
        modes = solve_vector_modes(fiber, Silica(), λ; nmodes=12, grid_size=128, half_width=8e-6)
        @test maximum(abs, modes.neff .- exact_list[1:12]) < 1.2e-4
        @test modes.groups == [[1, 2], [3], [4], [5], [6], [7, 8], [9, 10], [11, 12]]
        @test modes.diagnostics.ez_fraction[3] < 1e-6       # TE01
        @test modes.diagnostics.hz_fraction[6] < 1e-6       # TM01
        @test maximum(abs, real.(diag(modes.gram)) .- 1) < 1e-10
        # EH11 and HE31 are nearly degenerate members of the same C4v class;
        # the non-self-adjoint interface discretization couples them, so their
        # discrete eigenvectors overlap at first order in h.
        @test maximum(abs, modes.gram - I) < 2e-2
        orthonormal = solve_vector_modes(fiber, Silica(), λ; nmodes=12, grid_size=128,
                                         half_width=8e-6, orthogonalize=true)
        @test maximum(abs, orthonormal.gram - I) < 1e-12
        @test orthonormal.beta == modes.beta
        # Degenerate pairs are x-mirror eigenvectors: x-polarized HE11 first.
        ex2(k) = sum(abs2, modes.E[:, :, 1, k])
        ey2(k) = sum(abs2, modes.E[:, :, 2, k])
        @test ex2(1) > 10ey2(1) && ey2(2) > 10ex2(2)
        mirror_x(F) = reverse(F; dims=2)            # x -> -x on the cell grid
        for k in (7, 9, 11)                          # EH11, HE31, HE12 pairs
            Ea, Eb = modes.E[:, :, 1, k], modes.E[:, :, 1, k + 1]
            # E_x is odd under the x mirror for parity +1 (polar vector), even for -1
            pa = sum(Ea .* mirror_x(Ea)) / sum(abs2, Ea)
            pb = sum(Eb .* mirror_x(Eb)) / sum(abs2, Eb)
            @test isapprox(abs(pa), 1; atol=1e-8) && isapprox(abs(pb), 1; atol=1e-8)
            @test sign(real(pa)) == -sign(real(pb))
        end
    end

    @testset "symmetry completion of a missed partner" begin
        λ = 1.55e-6
        fiber = StepIndex(lambda0=λ, core_radius=2.2e-6, NA=0.45)
        _, state = PulsePropagation._vfd_solve(fiber, Silica(), λ; nmodes=6, grid_size=48,
                                               half_width=6.6e-6)
        keep = [1, 3, 4, 5, 6]                       # drop the second HE11 partner
        added, eta, R = PulsePropagation._vfd_complete_partners(
            state.eta[keep], state.R[:, keep], state.A, state.grid,
            PulsePropagation._VFD_DEGENERACY_TOL)
        @test added == 1
        @test length(eta) == 6 && eta[1] == eta[2] == state.eta[1]
        r = R[:, 2]
        @test norm(state.A * r - eta[2] * r) / (eta[2] * norm(r)) < 1e-10
        @test abs(dot(R[:, 1], r)) / (norm(R[:, 1]) * norm(r)) < 1e-8
    end

    @testset "implicit derivatives vs finite differences" begin
        λ = 1.55e-6
        a, NA = 2.2e-6, 0.45
        opts = (nmodes=6, grid_size=64, half_width=6.6e-6)
        fiber = StepIndex(lambda0=λ, core_radius=a, NA=NA)
        d = vector_mode_derivatives(fiber, Silica(), λ; opts...)
        @test d.modes.groups[1] == [1, 2]
        @test d.modes.diagnostics.residual_left < 1e-10
        betas(f, lam) = solve_vector_modes(f, Silica(), lam; opts...).beta
        δ = 1e-4
        fd_radius = (betas(StepIndex(lambda0=λ, core_radius=a * (1 + δ), NA=NA), λ) .-
                     betas(StepIndex(lambda0=λ, core_radius=a * (1 - δ), NA=NA), λ)) ./ (2δ * a)
        fd_NA = (betas(StepIndex(lambda0=λ, core_radius=a, NA=NA * (1 + δ)), λ) .-
                 betas(StepIndex(lambda0=λ, core_radius=a, NA=NA * (1 - δ)), λ)) ./ (2δ * NA)
        fd_lambda = (betas(fiber, λ * (1 + δ)) .- betas(fiber, λ * (1 - δ))) ./ (2δ * λ)
        @test maximum(abs.(d.dbeta_dcore_radius .- fd_radius) ./ abs.(fd_radius)) < 1e-5
        @test maximum(abs.(d.dbeta_dNA .- fd_NA) ./ abs.(fd_NA)) < 1e-5
        @test maximum(abs.(d.dbeta_dwavelength .- fd_lambda) ./ abs.(fd_lambda)) < 1e-5
        # Exactly degenerate HE11 pair: degenerate perturbation theory gives one
        # rate for the pair, equal to the derivative of the pair mean.
        for (analytic, fd) in ((d.dbeta_dcore_radius, fd_radius), (d.dbeta_dNA, fd_NA),
                               (d.dbeta_dwavelength, fd_lambda))
            @test isapprox(analytic[1], analytic[2]; rtol=1e-9)
            @test isapprox((analytic[1] + analytic[2]) / 2, (fd[1] + fd[2]) / 2; rtol=1e-5)
        end
        # The inverse-iteration fallback for left eigenvectors (used when the
        # transposed Arpack run misses part of a group) gives the same rates.
        _, state = PulsePropagation._vfd_solve(fiber, Silica(), λ; left=true, opts...)
        dA = PulsePropagation._vfd_operator_derivative(state, :core_radius)
        reference, _ = PulsePropagation._vfd_eta_derivative(state, dA)
        L = copy(state.L)
        for group in state.groups
            L[:, group] = PulsePropagation._vfd_left_inverse_iteration(
                state.A, sum(state.eta[group]) / length(group), state.R[:, group])
        end
        fallback_state = PulsePropagation._VFDState(
            state.fiber, state.material, state.wavelength, state.grid, state.smoothing,
            state.rows, state.cols, state.n, state.A, state.eta, state.R, L, state.groups,
            state.nmodes)
        fallback, _ = PulsePropagation._vfd_eta_derivative(fallback_state, dA)
        @test isapprox(fallback, reference; rtol=1e-8)
    end

    # The discrete derivatives are exact for the discrete problem; against the
    # continuum they converge cleanly in λ and NA, while ∂β/∂a carries the
    # slope of an O(h²) sawtooth in the smoothing error (period h in a), here
    # about 1-2% at h = a/32.
    @testset "derivatives vs exact continuum derivatives" begin
        λ = 1.55e-6
        a, NA = 2.2e-6, 0.45
        function exact_lp11_beta(R, A, lam)
            ex = exact_step_index_vector_modes(StepIndex(lambda0=lam, core_radius=R, NA=A),
                                               Silica(), lam)
            pick(f, l) = first(m.beta for m in ex if m.family == f && m.l == l && m.m == 1)
            return [pick(:HE, 1), pick(:TE, 0), pick(:HE, 2), pick(:TM, 0)]
        end
        δ = 1e-6
        exact_R = (exact_lp11_beta(a * (1 + δ), NA, λ) .- exact_lp11_beta(a * (1 - δ), NA, λ)) ./ (2δ * a)
        exact_NA = (exact_lp11_beta(a, NA * (1 + δ), λ) .- exact_lp11_beta(a, NA * (1 - δ), λ)) ./ (2δ * NA)
        exact_λ = (exact_lp11_beta(a, NA, λ * (1 + δ)) .- exact_lp11_beta(a, NA, λ * (1 - δ))) ./ (2δ * λ)
        d = vector_mode_derivatives(StepIndex(lambda0=λ, core_radius=a, NA=NA), Silica(), λ;
                                    nmodes=6, grid_size=192, half_width=6.6e-6)
        id = _vfd_lp11_identify(d.modes)
        family(v) = [(v[1] + v[2]) / 2, v[id.te], sum(v[id.he21]) / 2, v[id.tm]]
        @test maximum(abs.(family(d.dbeta_dwavelength) ./ exact_λ .- 1)) < 1e-4
        @test maximum(abs.(family(d.dbeta_dNA) ./ exact_NA .- 1)) < 1e-2
        @test maximum(abs.(family(d.dbeta_dcore_radius) ./ exact_R .- 1)) < 4e-2
        # staircase cells give a zero radius derivative on a fixed grid
        stair = vector_mode_derivatives(StepIndex(lambda0=λ, core_radius=a, NA=NA), Silica(), λ;
                                        nmodes=2, grid_size=64, half_width=6.6e-6,
                                        smoothing=:staircase)
        @test all(iszero, stair.dbeta_dcore_radius)
    end

    @testset "rrule through Zygote" begin
        λ = 1.55e-6
        a, NA = 2.2e-6, 0.45
        opts = (nmodes=6, grid_size=64, half_width=6.6e-6)
        objective(R, A, lam) = begin
            β = vector_mode_betas(StepIndex(lambda0=λ, core_radius=R, NA=A), Silica(), lam; opts...)
            β[1] - β[3] + 0.5 * β[6]
        end
        gradient = _VFD_Zygote.gradient(objective, a, NA, λ)
        d = vector_mode_derivatives(StepIndex(lambda0=λ, core_radius=a, NA=NA), Silica(), λ; opts...)
        weights = [1.0, 0.0, -1.0, 0.0, 0.0, 0.5]
        @test isapprox(gradient[1], dot(weights, d.dbeta_dcore_radius); rtol=1e-10)
        @test isapprox(gradient[2], dot(weights, d.dbeta_dNA); rtol=1e-10)
        @test isapprox(gradient[3], dot(weights, d.dbeta_dwavelength); rtol=1e-10)
        # gradient with respect to the fiber struct
        total(fiber) = sum(vector_mode_betas(fiber, Silica(), λ; opts...))
        (gfiber,) = _VFD_Zygote.gradient(total, StepIndex(lambda0=λ, core_radius=a, NA=NA))
        @test isapprox(gfiber.core_radius, sum(d.dbeta_dcore_radius); rtol=1e-10)
        @test isapprox(gfiber.NA, sum(d.dbeta_dNA); rtol=1e-10)
        @test vector_mode_betas(StepIndex(lambda0=λ, core_radius=a, NA=NA), Silica(), λ; opts...) ≈ d.beta
    end

    @testset "nodal values, GRIN and callable profiles" begin
        λ = 1.2e-6
        fiber = StepIndex(lambda0=λ, core_radius=4.5e-6, NA=0.14)
        modes = solve_vector_modes(fiber, Silica(), λ; nmodes=6, grid_size=96, half_width=16e-6)
        nodal = vector_fd_nodal_values(modes)
        values, weights = nodal
        @test size(values, 1) == 3 && size(values, 2) == 6 && size(values, 3) == length(weights)
        @test all(>(0), weights)
        area = (modes.x[2] - modes.x[1]) * (modes.y[2] - modes.y[1])
        for k in 1:6
            # weak guidance: ∫|f_t|² ≈ 1 with f = e sqrt(ε0 c n_ref / 2)
            @test isapprox(sum(abs2, values[1:2, k, :]) * area, 1; atol=1e-2)
        end
        all_nodes = vector_fd_nodal_values(modes; threshold=0)
        @test length(all_nodes.weights) == length(modes.x) * length(modes.y)
        @test isapprox(sum(all_nodes.weights), area * sum(modes.n .^ 2) / modes.n_core^2)

        # GRIN: weak-guidance comparison with the harmonic-oscillator β and
        # identity with the equivalent callable n(x, y, λ).
        λg = 1.55e-6
        grin = GRIN(lambda0=λg, core_radius=10e-6, NA=0.2)
        gm = solve_vector_modes(grin, Silica(), λg; nmodes=6, grid_size=96)
        nc = PulsePropagation.silica_refractive_index(λg)
        k0 = 2pi / λg
        beta_ho(g) = sqrt((k0 * nc)^2 - 2 * (g + 1) * k0 * 0.2 / 10e-6)
        @test maximum(abs, gm.beta[1:2] ./ beta_ho(0) .- 1) < 2e-5
        @test maximum(abs, gm.beta[3:6] ./ beta_ho(1) .- 1) < 2e-5
        model(x, y, lam) = sqrt(PulsePropagation.silica_refractive_index(lam)^2 -
                                0.2^2 * min((x^2 + y^2) / 10e-6^2, 1.0))
        cm = solve_vector_modes(model, nothing, λg; nmodes=6, grid_size=96,
                                half_width=gm.diagnostics.half_width[1])
        @test isapprox(cm.beta, gm.beta; rtol=1e-12)
        dg = vector_mode_derivatives(model, nothing, λg; nmodes=6, grid_size=96,
                                     half_width=gm.diagnostics.half_width[1])
        dG = vector_mode_derivatives(grin, Silica(), λg; nmodes=6, grid_size=96)
        @test isapprox(dg.dbeta_dwavelength, dG.dbeta_dwavelength; rtol=1e-8)
        @test dg.dbeta_dcore_radius === nothing
        # a sampled IndexProfile on the same cell centres is the same problem
        samples = [model(x, y, λg) for y in gm.y, x in gm.x]
        profile = IndexProfile(gm.x, gm.y, samples; lambda0=λg)
        pm = solve_vector_modes(profile, Silica(), λg; nmodes=6)
        @test isapprox(pm.beta, gm.beta; rtol=1e-12)
        # GRIN radius and NA derivatives vs finite differences of the solver
        # (fixed grid)
        hw = gm.diagnostics.half_width[1]
        gopts = (nmodes=6, grid_size=48, half_width=hw)
        dgr = vector_mode_derivatives(grin, Silica(), λg; gopts...)
        δ = 1e-4
        gb(r, na) = solve_vector_modes(GRIN(lambda0=λg, core_radius=r, NA=na), Silica(), λg;
                                       gopts...).beta
        fd_r = (gb(10e-6 * (1 + δ), 0.2) .- gb(10e-6 * (1 - δ), 0.2)) ./ (2δ * 10e-6)
        fd_na = (gb(10e-6, 0.2 * (1 + δ)) .- gb(10e-6, 0.2 * (1 - δ))) ./ (2δ * 0.2)
        # pair means (the first excited group is nearly degenerate)
        @test isapprox(sum(dgr.dbeta_dcore_radius), sum(fd_r); rtol=1e-5)
        @test isapprox(sum(dgr.dbeta_dNA), sum(fd_na); rtol=1e-5)
        @test isapprox(dgr.dbeta_dcore_radius[1], fd_r[1]; rtol=1e-5)
        @test isapprox(dgr.dbeta_dNA[1], fd_na[1]; rtol=1e-5)
    end
end
