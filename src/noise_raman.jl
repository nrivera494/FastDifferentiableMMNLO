# Multimode Raman noise: a spatially local phonon bath.
#
# The Raman part of the nonlinearity is a real index perturbation driven by
# the intensity at each point. Its fluctuation–dissipation partner is a real
# random index field with local, delta-correlated spatial covariance and the
# symmetrized (Wigner) spectrum
#
#     c_r(Ω) = (ħ c / n2) |Im χ_r(Ω)| coth(ħ|Ω| / 2kT),  χ_r = f_R H_r
#
# per response channel r. Projected on the modes it is a random Hermitian
# operator dX(t) with E[dX_mn dX_pq] = dz K(t - t') S_mnpq. We write it as
#
#     dX(t) A = Σ_n V[:, n] c_n ζ_{p(n)}(t) (V[:, n]ᵀ A),
#
# with real node values V, coefficients c and independent real processes ζ_p:
# one process per node for a positive quadrature (c = sqrt(w)), or the
# positive factorization of the pair matrix S_(mn),(pq) for a dense overlap.
# One polarization uses a single channel with χ = f_R (H_a + H_b); x/y uses
# h_a on I and h_b on diag(1,0), diag(0,1) and the symmetric x-y matrix / √2,
# which reproduces the deterministic anisotropic Raman term. Vector modes act
# on the Cartesian components at the nodes in the same way (with the six
# symmetric 3 × 3 matrices when a longitudinal component is present).
#
# The noise enters (Stratonovich) as du = p ⊙ ifft(dX fft(u)), applied once
# per step by the Cayley update (I - M/2) u⁺ = (I + M/2) u⁻, which conserves
# photon number for the self-steepened prefactor.

struct _RamanBathGeometry{T,V}
    values::V                 # nm × K node values, or nm × K × nc for vector modes
    coefficient::Vector{T}    # K
    process::Vector{Int}      # K → 1:nprocesses
    nprocesses::Int
    components::Int           # 0: modal amplitudes; 2 or 3: Cartesian components
end
_RamanBathGeometry{T}(values, coefficient, process, nprocesses) where {T} =
    _RamanBathGeometry{T,typeof(values)}(values, coefficient, process, nprocesses, 0)

# Local channels per node: 1 (scalar), 2 (x/y or vector x, y) or 3 (x, y, z).
_bath_local_components(geometry, np) = geometry.components > 0 ? geometry.components : np
# Symmetric-matrix channels after the isotropic one: diagonals, then pairs / √2.
_bath_pairs(lc) = lc == 2 ? ((1, 1), (2, 2), (1, 2)) :
                  ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))

function _raman_bath_geometry(overlap::VectorNodalOverlap, ::Type{T}) where {T}
    all(>=(0), overlap.weights) || throw(ArgumentError(
        "A Raman bath needs nonnegative node weights."))
    K = nodal_count(overlap)
    values = _vector_layout(_mmgnlse_eltype_in(eltype(overlap.values), T).(overlap.values))
    return _RamanBathGeometry{T,typeof(values)}(values, T.(sqrt.(overlap.weights)),
                                               collect(1:K), K, vector_components(overlap))
end

function _raman_bath_geometry(overlap::NodalOverlap, ::Type{T}) where {T}
    all(>=(0), overlap.weights) || throw(ArgumentError(
        "A Raman bath needs nonnegative node weights; this nodal overlap is not " *
        "a positive quadrature."))
    K = nodal_count(overlap)
    return _RamanBathGeometry{T}(T.(nodal_values(overlap)), T.(sqrt.(overlap.weights)),
                                 collect(1:K), K)
end

# `tolerance` is the relative size of negative pair-matrix eigenvalues that are
# accepted (and dropped): roundoff for an exact overlap, the compression error
# for a reconstructed CP overlap.
function _raman_bath_geometry(overlap::SpatialOverlap, ::Type{T};
                              tolerance::Real=1e-10) where {T}
    S = overlap.values
    all(isreal, S) || throw(ArgumentError(
        "The pair factorization of the Raman bath assumes real modes."))
    nm = size(S, 1)
    # Orthonormal basis e_μ of real symmetric nm × nm matrices, as columns of
    # E (nm² × nb); the pair matrix is C = Eᵀ S E with S as an nm² × nm² matrix.
    pairs = [(m, n) for n in 1:nm for m in 1:n]
    E = zeros(nm^2, length(pairs))
    for (μ, (m, n)) in enumerate(pairs)
        if m == n
            E[m + (n - 1) * nm, μ] = 1
        else
            E[m + (n - 1) * nm, μ] = E[n + (m - 1) * nm, μ] = 1 / sqrt(2)
        end
    end
    C = transpose(E) * (reshape(real.(S), nm^2, nm^2) * E)
    C = (C + transpose(C)) / 2
    F = eigen(Symmetric(C))
    scale = maximum(abs, F.values)
    minimum(F.values) >= -tolerance * scale || throw(ArgumentError(
        "The overlap's pair matrix is not positive semidefinite " *
        "(minimum eigenvalue $(minimum(F.values)) of $scale); it has no local " *
        "Raman bath."))
    values, coefficient, process = Vector{Float64}[], Float64[], Int[]
    nprocess = 0
    for (μ, eigenvalue) in enumerate(F.values)
        eigenvalue > 1e-12 * scale || continue
        nprocess += 1
        H = sqrt(eigenvalue) .* reshape(E * F.vectors[:, μ], nm, nm)
        G = eigen(Symmetric(H))
        for (j, λ) in enumerate(G.values)
            abs(λ) > 1e-14 * maximum(abs, G.values) || continue
            push!(values, G.vectors[:, j]); push!(coefficient, λ); push!(process, nprocess)
        end
    end
    return _RamanBathGeometry{T}(T.(reduce(hcat, values)), T.(coefficient), process, nprocess)
end

function _raman_bath_geometry(overlap::MMGNLSECPDecomposition, ::Type{T}) where {T}
    cp_is_symmetric(overlap) && all(>=(0), real.(overlap.λ)) &&
        return _raman_bath_geometry(NodalOverlap(overlap), T)
    # A compressed overlap of real modes (cp_compress fits complex factors, a
    # tied fit may have negative weights): the bath uses the real part of the
    # reconstruction and tolerates departures from a real, positive
    # semidefinite pair matrix at the level of the compression error.
    S = cp_reconstruct_mmgnlse(overlap)
    fit = isfinite(overlap.relative_error) ? overlap.relative_error : 0.0
    drift = eltype(S) <: Complex ? norm(imag.(S)) / norm(real.(S)) : 0.0
    drift <= max(10fit, 1e-2) || throw(ArgumentError(
        "This CP overlap is complex (imaginary part $(round(drift; sigdigits=2)) of " *
        "the real part); the Raman bath assumes real modes."))
    tolerance = max(1e-10, 10 * max(fit, drift))
    return _raman_bath_geometry(SpatialOverlap(real.(S)), T; tolerance)
end

_raman_bath_geometry(overlap, ::Type) = throw(ArgumentError(
    "No Raman bath for overlap type $(typeof(overlap)); use a dense, nodal or tied CP overlap."))

"""Symmetrized bath spectra c_r(Ω) (unshifted order), one per channel."""
function _raman_bath_spectra(parameters, bath::RamanBath, lc::Int)
    grid = parameters.domain.time_grid
    kernels = _mmgnlse_raman_kernels(parameters, Float64)
    c_si = 2.99792458e8
    f0 = parameters.omega0 / (2pi)
    reference_gamma = parameters.n2 * parameters.omega0 * 1e12 / c_si
    spectrum(h) = raman_langevin_spectrum(grid.nt, grid.dt, f0,
        ComplexF64.(kernels.fraction .* h), reference_gamma;
        temperature_K=Float64(bath.temperature_K))
    lc == 1 && return [spectrum(kernels.ha .+ kernels.hb)]
    cb = spectrum(kernels.hb)
    return [spectrum(kernels.ha), ntuple(_ -> cb, length(_bath_pairs(lc)))...]
end

_raman_bath_active(::Nothing, parameters) = false
_raman_bath_active(::RamanBath, parameters) =
    !(parameters.raman isa NoRaman) && parameters.n2 > 0 &&
    raman_fraction(parameters.raman) > 0

mutable struct _RamanBathWorkspace{T,G,PF,PI,PR}
    geometry::G
    amplitude::Matrix{T}            # (nt÷2+1) × channels: N sqrt(dz df c_k)
    np::Int                         # local components per node
    step::Float64
    zeta::Array{T,3}                # nt × nprocesses × channels
    spectrum::Matrix{Complex{T}}    # (nt÷2+1) × nprocesses
    node_field::Array{Complex{T},3} # nt × K × local components
    node_out::Array{Complex{T},3}
    field_t::Array{Complex{T},3}    # nt × nm × np
    midpoint::Array{Complex{T},3}
    previous::Array{Complex{T},3}
    increment::Array{Complex{T},3}
    fft!::PF
    ifft!::PI
    irfft!::PR
    spectra::Vector{Vector{Float64}}
end

function _RamanBathWorkspace(parameters, bath::RamanBath, ::Type{T}) where {T}
    nt, nm, np = _mmgnlse_public_shape(parameters)
    geometry = _raman_bath_geometry(parameters.S, T)
    lc = _bath_local_components(geometry, np)
    spectra = _raman_bath_spectra(parameters, bath, lc)
    nchannels = length(spectra)
    P, K = geometry.nprocesses, length(geometry.coefficient)
    field = zeros(Complex{T}, nt, nm, np)
    spectrum = zeros(Complex{T}, nt ÷ 2 + 1, P)
    zeta = zeros(T, nt, P, nchannels)
    return _RamanBathWorkspace(geometry, zeros(T, nt ÷ 2 + 1, nchannels), lc, NaN, zeta,
        spectrum, zeros(Complex{T}, nt, K, lc), zeros(Complex{T}, nt, K, lc),
        field, similar(field), similar(field), similar(field),
        plan_fft!(similar(field), 1), plan_ifft!(similar(field), 1),
        plan_irfft(spectrum, nt, 1), spectra)
end

# Real increments ζ for one step: E|fft(ζ)_k|² = N² dz df c_k (Hermitian, real DC
# and Nyquist), drawn for every process and channel.
function _sample_raman_bath!(workspace::_RamanBathWorkspace{T}, parameters, dz, rng) where {T}
    grid = parameters.domain.time_grid
    nt = grid.nt
    if workspace.step != dz
        df = 1 / (nt * grid.dt * 1e-12)
        for (channel, c) in enumerate(workspace.spectra), k in 1:(nt ÷ 2 + 1)
            workspace.amplitude[k, channel] = T(nt * sqrt(dz * df * max(c[k], 0.0)))
        end
        workspace.step = dz
    end
    spectrum = workspace.spectrum
    for channel in axes(workspace.zeta, 3)
        @inbounds for p in axes(spectrum, 2), k in axes(spectrum, 1)
            a = workspace.amplitude[k, channel]
            spectrum[k, p] = (k == 1 || (iseven(nt) && k == nt ÷ 2 + 1)) ?
                a * randn(rng, T) : a * complex(randn(rng, T), randn(rng, T)) / sqrt(T(2))
        end
        mul!(view(workspace.zeta, :, :, channel), workspace.irfft!, spectrum)
    end
    return workspace.zeta
end

# out_t = X(t) A_t for the sampled increments (time domain, all samples).
function _apply_raman_bath!(out_t, A_t, workspace::_RamanBathWorkspace{T}) where {T}
    g = workspace.geometry
    V, c, process = g.values, g.coefficient, g.process
    E, P = workspace.node_field, workspace.node_out
    ζ = workspace.zeta
    vector = g.components > 0
    vector ? _vector_synthesize!(E, A_t, V) : _nodal_synthesize!(E, A_t, V)
    lc = workspace.np
    if lc == 1
        @inbounds for n in axes(E, 2)
            coefficient, column = c[n], process[n]
            @simd for t in axes(E, 1)
                P[t, n, 1] = coefficient * ζ[t, column, 1] * E[t, n, 1]
            end
        end
    elseif lc == 2
        s = inv(sqrt(T(2)))
        @inbounds for n in axes(E, 2)
            coefficient, column = c[n], process[n]
            @simd for t in axes(E, 1)
                ex, ey = E[t, n, 1], E[t, n, 2]
                a, b1, b2, b3 = ζ[t, column, 1], ζ[t, column, 2], ζ[t, column, 3],
                                ζ[t, column, 4] * s
                P[t, n, 1] = coefficient * ((a + b1) * ex + b3 * ey)
                P[t, n, 2] = coefficient * ((a + b2) * ey + b3 * ex)
            end
        end
    else
        s = inv(sqrt(T(2)))
        pairs = _bath_pairs(lc)
        @inbounds for n in axes(E, 2), t in axes(E, 1)
            coefficient, column = c[n], process[n]
            a = ζ[t, column, 1]
            for i in 1:lc
                P[t, n, i] = a * E[t, n, i]
            end
            for (μ, (i, j)) in enumerate(pairs)
                z = ζ[t, column, 1 + μ]
                if i == j
                    P[t, n, i] += z * E[t, n, i]
                else
                    P[t, n, i] += s * z * E[t, n, j]
                    P[t, n, j] += s * z * E[t, n, i]
                end
            end
            for i in 1:lc
                P[t, n, i] *= coefficient
            end
        end
    end
    vector || return _nodal_analyze!(out_t, P, V)
    return _vector_analyze!(out_t, P, eltype(V) <: Real ? V : conj.(V))
end

# M u = p ⊙ ifft(X fft(u)).
function _raman_bath_operator!(out_w, u_w, workspace::_RamanBathWorkspace, prefactor)
    A = workspace.field_t
    A .= u_w
    workspace.fft! * A
    _apply_raman_bath!(out_w, A, workspace)
    workspace.ifft! * out_w
    out_w .*= prefactor
    return out_w
end

"""Cayley update (I - M/2) u⁺ = (I + M/2) u⁻ by fixed-point iteration on the midpoint."""
function _raman_cayley!(u_w, workspace::_RamanBathWorkspace{T}, prefactor;
                        tolerance=10eps(T), maxiter::Int=20) where {T}
    v, previous, Mv = workspace.midpoint, workspace.previous, workspace.increment
    previous .= u_w
    v .= u_w
    scale = norm(u_w)
    for iteration in 1:maxiter
        _raman_bath_operator!(Mv, v, workspace, prefactor)
        change = zero(real(T))
        @inbounds for i in eachindex(v)
            new = previous[i] + Mv[i] / 2
            change += abs2(new - v[i])
            v[i] = new
        end
        sqrt(change) <= tolerance * max(scale, floatmin(real(T))) && break
        iteration == maxiter && @warn "Raman bath Cayley update did not converge" maxlog=1
    end
    @. u_w = 2 * v - previous
    return u_w
end
