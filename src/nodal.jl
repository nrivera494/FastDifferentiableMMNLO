# Nodal (quadrature) overlaps.
#
#     S[l, m, n, p] = Σ_q w_q V[l, q] V[m, q] V[n, q] V[p, q]
#
# with real mode values V at Q spatial nodes and node weights w. An exact
# quadrature of real modes (Gauss-Hermite for GRIN HG modes, the sampling grid
# for finite-difference modes), a tied real CP decomposition, or a fitted
# positive rule all have this form. The nonlinearity is then local at the
# nodes:
#
#   one polarization   K = |E|²E,                 R = ((h_a + h_b) ⊛ |E|²) E
#   x/y polarization   K = (2/3)(E·E*)E + (1/3)(E·E)E*
#                      R = (h_a ⊛ |E|²) E + (h_b ⊛ Re(E Eᴴ)) E
#
# with E = A V the field at the nodes and the cubic term (1 - f) K + f R
# returned to modes as (w .* P) Vᵀ. These match the dense, CP and component
# contractions of the package (same isotropic coefficients, same circular
# Raman convolution). The same nodes carry the multimode Raman noise bath.

abstract type AbstractNodalTransform end

"""Mode values at the nodes as a dense real `nmodes × nnodes` matrix."""
struct DenseNodalTransform{T<:AbstractFloat} <: AbstractNodalTransform
    values::Matrix{T}
end

"""
    NodalOverlap(values, weights; exact=false, description="")

Overlap tensor `S[l,m,n,p] = Σ_q weights[q] V[l,q] V[m,q] V[n,q] V[p,q]` for
the real mode values `V = values` (`nmodes × nnodes`, in m^-1 for normalized
modes) and node weights (m^2 for an area quadrature). `exact` records whether
the rule reproduces the overlap integrals exactly (for example a sufficient
Gauss-Hermite order for GRIN Hermite-Gauss modes).
"""
struct NodalOverlap{T<:AbstractFloat,X<:AbstractNodalTransform} <: AbstractOverlap
    transform::X
    weights::Vector{T}
    nmodes::Int
    exact::Bool
    description::String
end

function NodalOverlap(values::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real};
                      exact::Bool=false, description::AbstractString="")
    size(values, 2) == length(weights) || throw(DimensionMismatch(
        "values has $(size(values, 2)) nodes but weights has $(length(weights))."))
    T = float(promote_type(eltype(values), eltype(weights)))
    all(isfinite, values) && all(isfinite, weights) || throw(ArgumentError(
        "Nodal values and weights must be finite."))
    return NodalOverlap{T,DenseNodalTransform{T}}(
        DenseNodalTransform(Matrix{T}(values)), Vector{T}(weights),
        size(values, 1), exact, String(description))
end

"""
    NodalOverlap(cp::MMGNLSECPDecomposition)

The nodal form of an exactly tied real CP (`cp_is_symmetric(cp)`): the CP
components are the nodes, `λ` the weights and the shared factor the values.
"""
function NodalOverlap(cp::MMGNLSECPDecomposition; description::AbstractString="")
    cp.metadata.layout == :spatial || throw(ArgumentError(
        "Only a spatial-layout CP has a nodal form."))
    cp_is_symmetric(cp) || throw(ArgumentError(
        "Only an exactly tied real CP has a nodal form; use cp_is_symmetric to check."))
    # The analytic GRIN Hermite-Gauss quadrature keeps its separable form.
    structure = _grin_hg_quadrature_structure(cp)
    if structure !== nothing
        separable = _hg_nodal_overlap(cp, structure;
            description=isempty(description) ? "GRIN Hermite-Gauss" : description)
        separable === nothing || return separable
    end
    return NodalOverlap(real.(cp.U[1]), real.(cp.λ);
                        exact=cp.relative_error == 0,
                        description=isempty(description) ? "tied CP" : description)
end

num_spatial_modes(overlap::NodalOverlap) = overlap.nmodes
has_component_overlap(::NodalOverlap) = false
nodal_count(overlap::NodalOverlap) = length(overlap.weights)
nodal_values(overlap::NodalOverlap{T,<:DenseNodalTransform}) where {T} =
    overlap.transform.values
_mmgnlse_overlap_iszero(overlap::NodalOverlap) =
    all(iszero, overlap.weights) || all(iszero, nodal_values(overlap))

function Base.show(io::IO, overlap::NodalOverlap)
    print(io, "NodalOverlap(", overlap.nmodes, " modes, ", nodal_count(overlap),
          " nodes", overlap.exact ? ", exact" : "",
          isempty(overlap.description) ? "" : ", " * overlap.description, ")")
end

"""Dense overlap tensor of a nodal overlap (for tests and small problems)."""
function nodal_overlap_tensor(overlap::NodalOverlap)
    V, w = nodal_values(overlap), overlap.weights
    nm = size(V, 1)
    S = zeros(eltype(V), nm, nm, nm, nm)
    @inbounds for q in eachindex(w), p in 1:nm, n in 1:nm, m in 1:nm
        vmnp = w[q] * V[m, q] * V[n, q] * V[p, q]
        @simd for l in 1:nm
            S[l, m, n, p] += vmnp * V[l, q]
        end
    end
    return S
end

_mmgnlse_converted_overlap(overlap::NodalOverlap, ::Type{T}) where {T} =
    NodalOverlap{T,DenseNodalTransform{T}}(
        DenseNodalTransform(T.(nodal_values(overlap))), T.(overlap.weights),
        overlap.nmodes, overlap.exact, overlap.description)

# -- Workspace and transforms ------------------------------------------------

struct _NodalWorkspace{T,PR,PI}
    nodal::Array{Complex{T},3}        # E: nt × Q × np
    cotangent::Array{Complex{T},3}    # Λ: nt × Q × np
    response::Array{Complex{T},3}     # P or Ē: nt × Q × np
    channel::Matrix{T}                # real nt × Q scratch
    filtered::Matrix{T}               # real nt × Q scratch
    spectrum::Matrix{Complex{T}}      # (nt ÷ 2 + 1) × Q
    rfft!::PR
    irfft!::PI
    raman_a::Vector{Complex{T}}       # half-spectrum conj(H_a) etc.
    raman_b::Vector{Complex{T}}
    raman_total::Vector{Complex{T}}
end

function _NodalWorkspace(overlap::NodalOverlap{T}, nt::Int, np::Int, raman) where {T}
    q = nodal_count(overlap)
    channel = zeros(T, nt, q)
    spectrum = zeros(Complex{T}, nt ÷ 2 + 1, q)
    forward = plan_rfft(channel, 1)
    backward = plan_irfft(spectrum, nt, 1)
    half(h) = isempty(h) ? zeros(Complex{T}, nt ÷ 2 + 1) :
              Complex{T}.(h[1:nt÷2+1])
    ha, hb = half(raman.ha), half(raman.hb)
    return _NodalWorkspace(zeros(Complex{T}, nt, q, np), zeros(Complex{T}, nt, q, np),
                           zeros(Complex{T}, nt, q, np), channel, similar(channel),
                           spectrum, forward, backward, ha, hb, ha .+ hb)
end

# E[:, :, p] = A[:, :, p] V as a real gemm on the (2nt × nm) reinterpreted field.
function _nodal_synthesize!(nodal, field_t, V)
    for p in axes(field_t, 3)
        mul!(reinterpret(real(eltype(nodal)), view(nodal, :, :, p)),
             reinterpret(real(eltype(field_t)), view(field_t, :, :, p)), V)
    end
    return nodal
end

# out[:, :, p] = P[:, :, p] Wᵀ for a real nm × Q matrix W.
function _nodal_analyze!(out, response, W)
    for p in axes(out, 3)
        mul!(reinterpret(real(eltype(out)), view(out, :, :, p)),
             reinterpret(real(eltype(response)), view(response, :, :, p)),
             transpose(W))
    end
    return out
end

# filtered = h ⊛ channel along time for every node column: the package's
# fft(H .* ifft(x)) for real x equals irfft(conj(H) .* rfft(x)). With
# `adjoint=true` apply the transpose, irfft(H .* rfft(x)).
function _nodal_filter!(filtered, channel, kernel, workspace; adjoint::Bool=false)
    mul!(workspace.spectrum, workspace.rfft!, channel)
    if adjoint
        workspace.spectrum .*= kernel
    else
        workspace.spectrum .*= conj.(kernel)
    end
    mul!(filtered, workspace.irfft!, workspace.spectrum)
    return filtered
end

# -- Local response ------------------------------------------------------------

# P = (1 - f) K(E) + f R(E) at every node and time sample.
function _nodal_response!(workspace::_NodalWorkspace{T}, fraction) where {T}
    E, P = workspace.nodal, workspace.response
    f = T(fraction)
    np = size(E, 3)
    if np == 1
        I = workspace.channel
        @. I = abs2(E[:, :, 1])
        G = workspace.filtered
        if iszero(f)
            G .= I
        else
            _nodal_filter!(G, I, workspace.raman_total, workspace)
            @. G = (1 - f) * I + f * G
        end
        @. P[:, :, 1] = G * E[:, :, 1]
        return P
    end
    Ex, Ey = view(E, :, :, 1), view(E, :, :, 2)
    c23, c13 = T(2) / 3, T(1) / 3
    @. P[:, :, 1] = (1 - f) * ((abs2(Ex) + c23 * abs2(Ey)) * Ex + c13 * Ey^2 * conj(Ex))
    @. P[:, :, 2] = (1 - f) * ((abs2(Ey) + c23 * abs2(Ex)) * Ey + c13 * Ex^2 * conj(Ey))
    iszero(f) && return P
    channel, filtered = workspace.channel, workspace.filtered
    # Isotropic part h_a ⊛ (|Ex|² + |Ey|²).
    @. channel = abs2(Ex) + abs2(Ey)
    _nodal_filter!(filtered, channel, workspace.raman_a, workspace)
    @. P[:, :, 1] += f * filtered * Ex
    @. P[:, :, 2] += f * filtered * Ey
    # Anisotropic part (h_b ⊛ Re(E Eᴴ)) E.
    @. channel = abs2(Ex)
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. P[:, :, 1] += f * filtered * Ex
    @. channel = abs2(Ey)
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. P[:, :, 2] += f * filtered * Ey
    @. channel = real(Ex * conj(Ey))
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. P[:, :, 1] += f * filtered * Ey
    @. P[:, :, 2] += f * filtered * Ex
    return P
end

# Ē = VJP of P(E) for the cotangent Λ (real pairing 2Re Σ conj(Λ) δP).
function _nodal_response_vjp!(workspace::_NodalWorkspace{T}, fraction) where {T}
    E, Λ, Ē = workspace.nodal, workspace.cotangent, workspace.response
    f = T(fraction)
    np = size(E, 3)
    channel, filtered = workspace.channel, workspace.filtered
    if np == 1
        e, λ, ē = view(E, :, :, 1), view(Λ, :, :, 1), view(Ē, :, :, 1)
        # Ē = G Λ + b E with a = 2Re(conj(Λ) E), b = (1 - f) a + f hᵀ ⊛ a.
        @. channel = abs2(e)
        if iszero(f)
            @. ē = channel * λ
            @. channel = 2 * real(conj(λ) * e)
            @. ē += channel * e
            return Ē
        end
        _nodal_filter!(filtered, channel, workspace.raman_total, workspace)
        @. ē = ((1 - f) * channel + f * filtered) * λ
        @. channel = 2 * real(conj(λ) * e)
        _nodal_filter!(filtered, channel, workspace.raman_total, workspace; adjoint=true)
        @. ē += ((1 - f) * channel + f * filtered) * e
        return Ē
    end
    Ex, Ey = view(E, :, :, 1), view(E, :, :, 2)
    Lx, Ly = view(Λ, :, :, 1), view(Λ, :, :, 2)
    Gx, Gy = view(Ē, :, :, 1), view(Ē, :, :, 2)
    c23, c13 = T(2) / 3, T(1) / 3
    # Kerr: Ē = (2/3)[2Re(ΛᴴE) E + s Λ + (ΛᵀE) E*] + (1/3) p Λ*.
    @. Gx = (1 - f) * (c23 * (2 * real(conj(Lx) * Ex + conj(Ly) * Ey) * Ex +
                              (abs2(Ex) + abs2(Ey)) * Lx +
                              (Lx * Ex + Ly * Ey) * conj(Ex)) +
                       c13 * (Ex^2 + Ey^2) * conj(Lx))
    @. Gy = (1 - f) * (c23 * (2 * real(conj(Lx) * Ex + conj(Ly) * Ey) * Ey +
                              (abs2(Ex) + abs2(Ey)) * Ly +
                              (Lx * Ex + Ly * Ey) * conj(Ey)) +
                       c13 * (Ex^2 + Ey^2) * conj(Ly))
    iszero(f) && return Ē
    # Raman: Ē = (Q_a + M) Λ + (h_aᵀ ⊛ a) E + sym(h_bᵀ ⊛ B) E, with
    # a = 2Re(ΛᴴE) and B_ij = 2Re(conj(Λ_i) E_j).
    @. channel = abs2(Ex) + abs2(Ey)
    _nodal_filter!(filtered, channel, workspace.raman_a, workspace)
    @. Gx += f * filtered * Lx
    @. Gy += f * filtered * Ly
    @. channel = abs2(Ex)
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. Gx += f * filtered * Lx
    @. channel = abs2(Ey)
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. Gy += f * filtered * Ly
    @. channel = real(Ex * conj(Ey))
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace)
    @. Gx += f * filtered * Ly
    @. Gy += f * filtered * Lx
    @. channel = 2 * real(conj(Lx) * Ex + conj(Ly) * Ey)
    _nodal_filter!(filtered, channel, workspace.raman_a, workspace; adjoint=true)
    @. Gx += f * filtered * Ex
    @. Gy += f * filtered * Ey
    @. channel = 2 * real(conj(Lx) * Ex)                 # B_xx
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace; adjoint=true)
    @. Gx += f * filtered * Ex
    @. channel = 2 * real(conj(Ly) * Ey)                 # B_yy
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace; adjoint=true)
    @. Gy += f * filtered * Ey
    @. channel = real(conj(Lx) * Ey + conj(Ly) * Ex)     # (B_xy + B_yx) / 2
    _nodal_filter!(filtered, channel, workspace.raman_b, workspace; adjoint=true)
    @. Gx += f * filtered * Ey
    @. Gy += f * filtered * Ex
    return Ē
end

# -- Evaluator -----------------------------------------------------------------

struct _NodalEvaluator{T,O<:NodalOverlap{T},W<:_NodalWorkspace{T},A,PF,PI} <:
       _AbstractNonlinearEvaluator
    overlap::O
    values::Matrix{T}          # V, nm × Q
    weighted::Matrix{T}        # V .* wᵀ, nm × Q
    workspace::W
    field_t::A
    out_t::A
    fft!::PF
    ifft!::PI
end

function _NodalEvaluator(overlap::NodalOverlap{T}, cache, nt::Int, np::Int) where {T}
    np in (1, 2) || throw(ArgumentError("Nodal overlaps support one or two polarizations."))
    nm = overlap.nmodes
    field_t = zeros(Complex{T}, nt, nm, np)
    out_t = similar(field_t)
    values = Matrix{T}(nodal_values(overlap))
    return _NodalEvaluator(overlap, values, values .* transpose(overlap.weights),
                           _NodalWorkspace(overlap, nt, np, cache.raman), field_t, out_t,
                           plan_fft!(field_t, 1), plan_ifft!(out_t, 1))
end

_evaluator_kind(::_NodalEvaluator) = :nodal

# Time-domain cubic term of the field already stored in evaluator.field_t.
function _nodal_cubic!(evaluator::_NodalEvaluator, fraction)
    workspace = evaluator.workspace
    _nodal_synthesize!(workspace.nodal, evaluator.field_t, evaluator.values)
    _nodal_response!(workspace, fraction)
    _nodal_analyze!(evaluator.out_t, workspace.response, evaluator.weighted)
    return evaluator.out_t
end

function _evaluate_nonlinear!(out, field_w, evaluator::_NodalEvaluator, parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    evaluator.field_t .= field_w
    evaluator.fft! * evaluator.field_t
    _nodal_cubic!(evaluator, cache.raman.fraction)
    evaluator.ifft! * evaluator.out_t
    out .= cache.nonlinear_prefactor .* evaluator.out_t
    return out
end

function _evaluate_nonlinear_vjp!(out, field_w, cotangent_w, evaluator::_NodalEvaluator,
                                  parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    workspace = evaluator.workspace
    V = evaluator.values
    # Field at the nodes.
    evaluator.field_t .= field_w
    evaluator.fft! * evaluator.field_t
    _nodal_synthesize!(workspace.nodal, evaluator.field_t, V)
    # Cotangent of the time-domain cubic term, fft(conj(prefactor) .* λ),
    # pulled to the nodes with the weights: Λ = cubic_cotangent (V .* wᵀ).
    evaluator.out_t .= conj.(cache.nonlinear_prefactor) .* cotangent_w
    evaluator.fft! * evaluator.out_t
    _nodal_synthesize!(workspace.cotangent, evaluator.out_t, evaluator.weighted)
    _nodal_response_vjp!(workspace, cache.raman.fraction)
    _nodal_analyze!(evaluator.out_t, workspace.response, V)
    evaluator.ifft! * evaluator.out_t
    out .= evaluator.out_t
    return out
end

# -- Tensor-interface fallbacks ----------------------------------------------
# Tsit5 and the continuous adjoint call the instantaneous and delayed terms
# separately; the nodal response is linear in the Raman fraction, so these are
# the fraction-0 and fraction-1 nodal terms.

function _nodal_in(overlap::NodalOverlap, field)
    T = real(eltype(field))
    return eltype(overlap.weights) === T ? overlap : _mmgnlse_converted_overlap(overlap, T)
end

function _nodal_time_cubic(field_t, overlap::NodalOverlap, raman, fraction)
    o = _nodal_in(overlap, field_t)
    nt, _, np = size(field_t)
    workspace = _NodalWorkspace(o, nt, np, raman)
    field = Array(field_t)
    _nodal_synthesize!(workspace.nodal, field, nodal_values(o))
    _nodal_response!(workspace, fraction)
    out = similar(field)
    return _nodal_analyze!(out, workspace.response,
                           nodal_values(o) .* transpose(o.weights))
end

function _nodal_time_cubic_vjp(field_t, cotangent_t, overlap::NodalOverlap, raman, fraction)
    o = _nodal_in(overlap, field_t)
    nt, _, np = size(field_t)
    workspace = _NodalWorkspace(o, nt, np, raman)
    V = nodal_values(o)
    _nodal_synthesize!(workspace.nodal, Array(field_t), V)
    _nodal_synthesize!(workspace.cotangent, Array(cotangent_t), V .* transpose(o.weights))
    _nodal_response_vjp!(workspace, fraction)
    out = similar(Array(field_t))
    return _nodal_analyze!(out, workspace.response, V)
end

_nodal_no_raman(field) = (ha=Complex{real(eltype(field))}[], hb=Complex{real(eltype(field))}[])

_mmgnlse_instantaneous_cubic(field_t, overlap::NodalOverlap) =
    _nodal_time_cubic(field_t, overlap, _nodal_no_raman(field_t), 0)
_mmgnlse_delayed_cubic(field_t, overlap::NodalOverlap, kernels) =
    _nodal_time_cubic(field_t, overlap, kernels, 1)
_mmgnlse_vjp_instantaneous(field, cotangent, overlap::NodalOverlap) =
    _nodal_time_cubic_vjp(field, cotangent, overlap, _nodal_no_raman(field), 0)
_mmgnlse_vjp_delayed(field, cotangent, overlap::NodalOverlap, raman) =
    _nodal_time_cubic_vjp(field, cotangent, overlap, raman, 1)

"""
    MMGNLSECPDecomposition(overlap::NodalOverlap)

The exact tied CP of a nodal overlap: the node weights as `λ` and the node
values as the four shared factors (`relative_error = 0`). Use it with backends
that take CP overlaps, or compress it further with `cp_compress`.
"""
function MMGNLSECPDecomposition(overlap::NodalOverlap)
    V = Matrix{Float64}(nodal_values(overlap))
    w = Vector{Float64}(overlap.weights)
    return MMGNLSECPDecomposition(w, ntuple(_ -> V, 4); layout=:spatial,
        nmodes=num_spatial_modes(overlap), npolarizations=1, relative_error=0.0,
        converged=true, zero_tensor=isempty(w))
end

"""
    cp_compress(overlap::NodalOverlap; kwargs...)

Compress the exact tied CP of a nodal overlap (rank = node count) to a lower
rank with the same keywords as `cp_compress` for CP sources.
"""
cp_compress(overlap::NodalOverlap; kwargs...) =
    cp_compress(MMGNLSECPDecomposition(overlap); kwargs...)
