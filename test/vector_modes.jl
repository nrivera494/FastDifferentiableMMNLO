using LinearAlgebra
using Random
using Statistics
using FFTW

const _VM = PulsePropagation

_vm_step() = StepIndex(; lambda0=1550e-9, core_radius=52.5e-6, NA=0.22)
_vm_grin() = GRIN(; lambda0=1550e-9, core_radius=25e-6, NA=0.2)

# Package convolution h ⊛ x = fft(H .* ifft(x)) (unshifted H).
_vm_conv(H, x) = fft(H .* ifft(x, 1), 1)

@testset "Weak-guidance vector modes" begin
    @testset "mode maps and signs ($(nameof(typeof(fiber))))" for fiber in (_vm_step(), _vm_grin())
        props = compute_fiber_properties(fiber, Silica(), 12; polarization=:vector)
        scalar = compute_fiber_properties(fiber, Silica(), 6;
                                          mode_basis=fiber isa GRIN ? :LP : nothing)
        U = props.modes.vector_to_lp
        @test U' * U ≈ I atol=1e-13
        F = reshape(mode_fields(scalar), :, 6)
        for c in 1:2, v in 1:12
            reconstructed = F * U[(1:6) .+ 6(c - 1), v]
            @test vec(props.modes.fields[:, :, c, v]) ≈ reconstructed rtol=1e-12
        end
        x, y = props.modes.x, props.modes.y
        X = [xi for yi in y, xi in x]
        Y = [yi for yi in y, xi in x]
        phi = atan.(Y, X)
        labels = props.modes.labels
        te = findfirst(l -> l.family === :TE, labels)
        tm = findfirst(l -> l.family === :TM, labels)
        fx(v) = props.modes.fields[:, :, 1, v]
        fy(v) = props.modes.fields[:, :, 2, v]
        scale = maximum(abs, fx(tm))
        # TM01 is radial (no azimuthal part), TE01 azimuthal (no radial part).
        @test maximum(abs, -sin.(phi) .* fx(tm) .+ cos.(phi) .* fy(tm)) < 1e-12scale
        @test maximum(abs, cos.(phi) .* fx(te) .+ sin.(phi) .* fy(te)) < 1e-12scale
        # A stored LP sign flip changes U but not the vector fields.
        flipped = copy(mode_fields(scalar))
        flipped[:, :, 2] .*= -1
        signs = _VM._lp_signs(fiber, scalar.modes.labels, flipped, x, y)
        @test signs[2] == -_VM._lp_signs(fiber, scalar.modes.labels, mode_fields(scalar), x, y)[2]
        U2, _ = _VM._weak_guidance_basis(scalar.modes.labels, signs)
        @test _VM._vector_fields(flipped, U2) ≈ props.modes.fields rtol=1e-12
    end

    @testset "incomplete LP groups are rejected" begin
        @test_throws ArgumentError compute_fiber_properties(_vm_step(), Silica(), 8;
                                                            polarization=:vector)
        @test_throws ArgumentError compute_fiber_properties(_vm_step(), Silica(), 7;
                                                            polarization=:vector)
        @test_throws ArgumentError compute_fiber_properties(_vm_grin(), Silica(), 6;
                                                            polarization=:vector, mode_basis=:HG)
    end

    @testset "first-order polarization splitting" begin
        # 105 μm, NA 0.22 at 1550 nm: independent values of the design notes.
        props = compute_fiber_properties(_vm_step(), Silica(), 12; polarization=:vector)
        delta(family, l) = props.modes.delta_beta0[findfirst(
            v -> v.family === family && v.l == l, props.modes.labels)]
        @test delta(:TE, 0) == 0
        @test delta(:HE, 2) ≈ -0.217826 rtol=3e-6
        @test delta(:TM, 0) ≈ -0.417567 rtol=3e-6
        @test delta(:HE, 3) ≈ -0.398677 rtol=3e-6
        @test delta(:EH, 1) ≈ -0.366191 rtol=3e-6
        # Parabolic GRIN: -(l + 1) C_v for HE, (l - 1) C_v for EH, 0 for TE and TM.
        grin = _vm_grin()
        g = compute_fiber_properties(grin, Silica(), 12; polarization=:vector)
        Cv = grin.NA^2 / (2 * (2pi / 1550e-9) * silica_refractive_index(1550e-9)^3 *
                          grin.core_radius^2)
        for (v, label) in enumerate(g.modes.labels)
            l = label.lp[1]
            expected = label.family === :HE ? -(l + 1) * Cv :
                       label.family === :EH ? (l - 1) * Cv : 0.0
            @test g.modes.delta_beta0[v] ≈ expected atol=1e-12 * Cv
        end
        scalar = compute_fiber_properties(grin, Silica(), 6; mode_basis=:LP)
        lp = [findfirst(l -> (l.l, l.m) == v.lp, scalar.modes.labels) for v in g.modes.labels]
        @test g.modes.beta0 ≈ scalar.modes.beta0[lp] .+ g.modes.delta_beta0 rtol=1e-14
        @test g.beta.coefficients[1, :] ≈ g.modes.beta0 rtol=1e-14
    end

    @testset "first-order splitting against the exact Maxwell roots" begin
        for (a, NA) in ((52.5e-6, 0.22), (25e-6, 0.12))
            fiber = StepIndex(; lambda0=1550e-9, core_radius=a, NA)
            props = compute_fiber_properties(fiber, Silica(), 12; polarization=:vector,
                                             beta_order=2, dispersion_samples=5)
            nc = silica_refractive_index(1550e-9)
            exact = exact_step_index_vector_modes(a, nc, sqrt(nc^2 - NA^2), 1550e-9)
            scalar = props.modes.scalar_labels
            for (v, label) in enumerate(props.modes.labels)
                lp = scalar[findfirst(l -> (l.l, l.m) == label.lp, scalar)]
                reference = exact[findfirst(x -> x.family == label.family && x.l == label.l &&
                                                 x.m == label.m, exact)].beta -
                            _VM._step_beta(fiber, Silica(), lp, 1550e-9)
                if label.family === :TE
                    @test abs(reference) < 1e-6 && props.modes.delta_beta0[v] == 0
                else
                    @test props.modes.delta_beta0[v] ≈ reference rtol=1e-2   # 0.1–0.5 %
                end
            end
        end
    end

    rng = MersenneTwister(3)
    nt, Q = 64, 7
    kernels = (ha=ComplexF64.(fft(exp.(-(0:nt-1) ./ 3) .* sin.((0:nt-1) ./ 2))) ./ 4,
               hb=ComplexF64.(fft(exp.(-(0:nt-1) ./ 5))) ./ 9)

    @testset "local response matches the two-polarization nodal code" begin
        vector_ws = _VM._VectorWorkspace(Float64, nt, Q, 2, kernels)
        nodal = NodalOverlap(randn(rng, 2, Q), rand(rng, Q))
        nodal_ws = _VM._NodalWorkspace(nodal, nt, 2, kernels)
        E = randn(rng, ComplexF64, nt, Q, 2)
        L = randn(rng, ComplexF64, nt, Q, 2)
        vector_ws.nodal .= E
        nodal_ws.nodal .= E
        @test _VM._vector_response!(vector_ws, 0.3) ≈ _VM._nodal_response!(nodal_ws, 0.3) rtol=1e-12
        vector_ws.cotangent .= L
        nodal_ws.cotangent .= L
        @test _VM._vector_response_vjp!(vector_ws, 0.3) ≈
              _VM._nodal_response_vjp!(nodal_ws, 0.3) rtol=1e-12
    end

    @testset "three-component response VJP" begin
        ws = _VM._VectorWorkspace(Float64, nt, Q, 3, kernels)
        E = randn(rng, ComplexF64, nt, Q, 3)
        dE = randn(rng, ComplexF64, nt, Q, 3)
        L = randn(rng, ComplexF64, nt, Q, 3)
        response(field) = (ws.nodal .= field; copy(_VM._vector_response!(ws, 0.4)))
        h = 1e-6
        jvp = (response(E .+ h .* dE) .- response(E .- h .* dE)) ./ (2h)
        ws.nodal .= E
        ws.cotangent .= L
        Ebar = copy(_VM._vector_response_vjp!(ws, 0.4))
        @test 2real(dot(L, jvp)) ≈ 2real(dot(Ebar, dE)) rtol=1e-7
    end

    @testset "nodal evaluation equals the dense tensors of eq. (8)-(9)" begin
        for nc in (2, 3)
            M = 4
            values = nc == 2 ? randn(rng, nc, M, Q) : randn(rng, ComplexF64, nc, M, Q)
            overlap = VectorNodalOverlap(values, rand(rng, Q))
            tensors = vector_overlap_tensors(overlap)
            A = randn(rng, ComplexF64, nt, M, 1)
            K = _VM._mmgnlse_instantaneous_cubic(A, overlap)
            Kd = zeros(ComplexF64, nt, M)
            for a in 1:M, b in 1:M, c in 1:M, d in 1:M
                Kd[:, a] .+= tensors.kerr[a, b, c, d] .* A[:, b, 1] .* A[:, c, 1] .*
                             conj.(A[:, d, 1])
            end
            @test K[:, :, 1] ≈ Kd rtol=1e-11
            R = _VM._mmgnlse_delayed_cubic(A, overlap, kernels)
            Rd = zeros(ComplexF64, nt, M)
            for a in 1:M, b in 1:M, c in 1:M, d in 1:M
                pair = A[:, c, 1] .* conj.(A[:, d, 1])
                Rd[:, a] .+= A[:, b, 1] .* (tensors.raman_a[a, b, c, d] .* _vm_conv(kernels.ha, pair) .+
                                            tensors.raman_b[a, b, c, d] .* _vm_conv(kernels.hb, pair))
            end
            @test R[:, :, 1] ≈ Rd rtol=1e-11
        end
    end

    @testset "polarization coefficients" begin
        f, w = 1.3e5, 2e-10
        overlap = VectorNodalOverlap(reshape([f, 0, 0, f], 2, 2, 1), [w])
        S = w * f^4
        raman = _VM._mmgnlse_raman_kernels(begin
            domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(256, 8.0))
            MMGNLSEParameters(domain; length=1.0, beta=TaylorBeta(zeros(3, 2, 1)), S=overlap,
                              n2=2.3e-20, omega0=2pi * 193.4, raman=AnisotropicRaman())
        end)
        P = 2.0
        linear = fill(ComplexF64(sqrt(P)), 256, 2, 1)
        linear[:, 2, 1] .= 0
        circular = fill(ComplexF64(sqrt(P / 2)), 256, 2, 1)
        circular[:, 2, 1] .*= im
        @test _VM._mmgnlse_instantaneous_cubic(linear, overlap) ≈ S * P .* linear rtol=1e-12
        @test _VM._mmgnlse_instantaneous_cubic(circular, overlap) ≈ (2 / 3) * S * P .* circular rtol=1e-12
        Ha, Hb = real(raman.ha[1]), real(raman.hb[1])          # discrete ∫h
        @test _VM._mmgnlse_delayed_cubic(linear, overlap, raman) ≈ (Ha + Hb) * S * P .* linear rtol=1e-10
        @test _VM._mmgnlse_delayed_cubic(circular, overlap, raman) ≈
              (Ha + Hb / 2) * S * P .* circular rtol=1e-10
        # Continuum value 7/8 once the kernels are resolved (dt ≈ 2 fs).
        fine = _VM._mmgnlse_raman_kernels(begin
            domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(4096, 8.0))
            MMGNLSEParameters(domain; length=1.0, beta=TaylorBeta(zeros(3, 2, 1)), S=overlap,
                              n2=2.3e-20, omega0=2pi * 193.4, raman=AnisotropicRaman())
        end)
        @test real(fine.ha[1]) + real(fine.hb[1]) / 2 ≈ 7 / 8 rtol=2e-2
    end

    @testset "zero splitting reproduces LP × x/y propagation" begin
        grin = _vm_grin()
        vec_props = compute_fiber_properties(grin, Silica(), 6; polarization=:vector)
        lp_props = compute_fiber_properties(grin, Silica(), 3; mode_basis=:LP,
                                            overlap_representation=:quadrature)
        U = vec_props.modes.vector_to_lp
        scalar_of = [findfirst(l -> (l.l, l.m) == v.lp, lp_props.modes.labels)
                     for v in vec_props.modes.labels]
        nt = 256
        beta_lp = lp_props.beta.coefficients
        beta_vec = beta_lp[:, scalar_of]
        domain_vec = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 4.0))
        domain_lp = MMGNLSEDomain(degrees_of_freedom(:time, :space, :polarization),
                                  TimeGrid(nt, 4.0))
        common = (; length=0.05, n2=2.3e-20, omega0=lp_props.omega0, raman=AnisotropicRaman())
        p_vec = MMGNLSEParameters(domain_vec; beta=TaylorBeta(reshape(beta_vec, size(beta_vec)..., 1)),
                                  S=vec_props.S, common...)
        p_lp = MMGNLSEParameters(domain_lp; beta=TaylorBeta(cat(beta_lp, beta_lp; dims=3)),
                                 S=lp_props.S, common...)
        t = time_axis(domain_vec.time_grid)
        A_vec = zeros(ComplexF64, nt, 6, 1)
        for v in 1:6
            A_vec[:, v, 1] .= sqrt(4e3) .* randn(rng, ComplexF64) .* sech.((t .- 0.1v) ./ 0.08)
        end
        to_lp(A) = reshape(reshape(A, nt, 6) * transpose(U), nt, 3, 2)
        out_vec = solve_mmgnlse(A_vec, p_vec, 5e-4)
        out_lp = solve_mmgnlse(to_lp(A_vec), p_lp, 5e-4)
        final_vec = get_temporal_field(out_vec)
        @test norm(get_temporal_field(out_lp) .- to_lp(final_vec)) / norm(final_vec) < 1e-11
        @test norm(final_vec .- A_vec) / norm(A_vec) > 1e-2      # nonlinear and dispersive
    end

    @testset "linear HE-EH beating" begin
        grin = _vm_grin()
        props = compute_fiber_properties(grin, Silica(), 12; polarization=:vector)
        labels = props.modes.labels
        he = findfirst(l -> l.family === :HE && l.lp == (2, 1) && l.parity === :even, labels)
        eh = findfirst(l -> l.family === :EH && l.lp == (2, 1) && l.parity === :even, labels)
        dbeta = props.modes.beta0[eh] - props.modes.beta0[he]
        beat = 2pi / abs(dbeta)
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(16, 4.0))
        beta = zeros(1, 12, 1)
        beta[1, :, 1] .= props.modes.beta0
        parameters = MMGNLSEParameters(domain; length=beat / 2, beta=TaylorBeta(beta),
                                       S=props.S, n2=0.0, omega0=props.omega0)
        A = zeros(ComplexF64, 16, 12, 1)
        A[:, he, 1] .= 1 / sqrt(2)
        A[:, eh, 1] .= 1 / sqrt(2)
        out = get_temporal_field(solve_mmgnlse(A, parameters, beat / 20))
        U = props.modes.vector_to_lp
        lp = reshape(out, 16, 12) * transpose(U)            # c_x launched, s_y receives it
        scalar = props.modes.scalar_labels
        sy = 6 + findfirst(l -> (l.l, l.m) == (2, 1) && l.parity === :sin, scalar)
        @test abs2(lp[1, sy]) ≈ 1 rtol=1e-10
    end

    @testset "nonlinear polarization rotation" begin
        f, w = 1.0e5, 1e-10
        overlap = VectorNodalOverlap(reshape([f, 0, 0, f], 2, 2, 1), [w])
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(16, 4.0))
        L, P = 2.0, 600.0
        parameters = MMGNLSEParameters(domain; length=L, beta=TaylorBeta(zeros(1, 2, 1)),
            S=overlap, n2=2.3e-20, omega0=2pi * 193.4, raman=NoRaman(), self_steepening=false)
        gamma = 2.3e-20 * 2pi * 193.4 / 2.99792458e-4 * w * f^4
        Pp, Pm = 3P / 4, P / 4                         # a± = (Ax ∓ i Ay)/√2
        ap, am = sqrt(Pp), sqrt(Pm) * cis(0.4)
        A = zeros(ComplexF64, 16, 2, 1)
        A[:, 1, 1] .= (ap + am) / sqrt(2)
        A[:, 2, 1] .= im * (ap - am) / sqrt(2)
        out = get_temporal_field(solve_mmgnlse(A, parameters, 0.01))[1, :, 1]
        ap_L, am_L = (out[1] - im * out[2]) / sqrt(2), (out[1] + im * out[2]) / sqrt(2)
        @test abs2(ap_L) ≈ Pp rtol=1e-10
        @test abs2(am_L) ≈ Pm rtol=1e-10
        @test angle(ap_L / ap) ≈ 2gamma / 3 * (Pp + 2Pm) * L rtol=1e-8
        @test angle(am_L / am) ≈ 2gamma / 3 * (Pm + 2Pp) * L rtol=1e-8
    end

    @testset "matched quantum noise for vector modes" begin
        grin = _vm_grin()
        props = compute_fiber_properties(grin, Silica(), 6; polarization=:vector)
        nt = 128
        domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), TimeGrid(nt, 4.0))
        beta = copy(props.beta.coefficients)
        parameters = MMGNLSEParameters(domain; length=0.2, alpha=0.4,
            beta=TaylorBeta(reshape(beta, size(beta)..., 1)), S=props.S, n2=2.3e-20,
            omega0=props.omega0, raman=AnisotropicRaman())
        t = time_axis(domain.time_grid)
        A = zeros(ComplexF64, nt, 6, 1)
        A[:, 1, 1] .= sqrt(3e4) .* sech.(t ./ 0.06)
        A[:, 3, 1] .= sqrt(1e4) .* sech.((t .- 0.05) ./ 0.06)
        solution = solve_mmgnlse(A, parameters, 2e-3)
        f = (1:nt) .- (nt ÷ 2 + 1)
        # Bright outputs only: an empty mode has a zero linearized response.
        observables = (SpectralPhotonNumber(; filter=Float64.(f .< -3), modes=1),
                       SpectralPhotonNumber(; filter=Float64.(f .> 3), modes=1),
                       SpectralPhotonNumber(; filter=1.0, modes=3))
        result = quantum_covariance(observables, solution)
        @test all(result.sources.raman[i, i] > 0 for i in 1:3)
        # The Raman bath conserves photon number for vector modes too.
        workspace = _VM._RamanBathWorkspace(parameters, RamanBath(), Float64)
        prefactor = _VM._mmgnlse_solver_cache(parameters).nonlinear_prefactor
        u = ifft(A, 1)
        weights = _VM._unshifted_photon_weights(parameters)
        photons(u) = sum(weights .* vec(sum(abs2, u; dims=(2, 3))))
        before = photons(u)
        _VM._sample_raman_bath!(workspace, parameters, 1e-3, rng)
        _VM._raman_cayley!(u, workspace, prefactor)
        @test abs(photons(u) - before) / before < 1e-9
        ntraj = 4000
        ensemble = solve_mmgnlse_stochastic(A, parameters, 2e-3, ntraj; seed=12, store=:none,
                                            observables)
        C = cov(ensemble.values[:, end, :]; dims=2)
        for i in 1:3
            @test C[i, i] / result.covariance[i, i] ≈ 1 atol=5sqrt(2 / ntraj)
        end
    end
end
