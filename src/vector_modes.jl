# Vector modes: one amplitude per vector eigenmode, Cartesian components at
# quadrature nodes.
#
# Mode a carries the field f_a(r) = (f_ax, f_ay[, f_az]) in package units
# (m⁻¹, ∫|f_t|² = 1 in weak guidance). At node q the field is
# E_c(q, t) = Σ_a f_ac(q) A_a(t); the isotropic Kerr and Raman responses act
# locally,
#
#   K   = (2/3)(E†E) E + (1/3)(EᵀE) E*,
#   R_i = E_i h_a ⊛ |E|² + Σ_j E_j h_b ⊛ Re(E_i E_j*),
#
# and project back with the node weights, N_a = Σ_q w_q Σ_c conj(f_ac) P_c, with
# P = (1 - f_R) K + f_R R. This is eq. (10)-(11) of the weak-guidance design
# notes: O(Q C) node values instead of the Kerr tensor and the two Raman
# tensors of eq. (8), which differ and cannot share one ComponentOverlap.

"""
    VectorNodalOverlap(values, weights; description="")

Nonlinear coupling of vector modes through quadrature nodes. `values[c, a, q]`
is Cartesian component `c` (x, y and optionally z) of mode `a` at node `q`, in
m⁻¹; `weights[q]` are node weights in m². Kerr and both Raman channels
(`AnisotropicRaman` `h_a`, `h_b`) are evaluated locally at the nodes. Use one
amplitude per vector mode: the domain has no `:polarization` degree of
freedom, because the polarization lives in the modes.
"""
struct VectorNodalOverlap{T<:Number,R<:AbstractFloat} <: AbstractOverlap
    values::Array{T,3}
    weights::Vector{R}
    description::String
end

function VectorNodalOverlap(values::AbstractArray{<:Number,3},
                            weights::AbstractVector{<:Real}; description::AbstractString="")
    size(values, 1) in (2, 3) || throw(ArgumentError(
        "values needs 2 (x, y) or 3 (x, y, z) Cartesian components on its first axis."))
    size(values, 3) == length(weights) || throw(DimensionMismatch(
        "values has $(size(values, 3)) nodes but weights has $(length(weights))."))
    all(isfinite, values) && all(isfinite, weights) || throw(ArgumentError(
        "values and weights must be finite."))
    R = float(promote_type(real(eltype(values)), eltype(weights)))
    T = eltype(values) <: Complex ? Complex{R} : R
    return VectorNodalOverlap{T,R}(Array{T,3}(values), Vector{R}(weights), String(description))
end

num_spatial_modes(overlap::VectorNodalOverlap) = size(overlap.values, 2)
has_component_overlap(::VectorNodalOverlap) = false
nodal_count(overlap::VectorNodalOverlap) = size(overlap.values, 3)
vector_components(overlap::VectorNodalOverlap) = size(overlap.values, 1)
_mmgnlse_overlap_iszero(overlap::VectorNodalOverlap) =
    all(iszero, overlap.values) || all(iszero, overlap.weights)
_mmgnlse_converted_overlap(overlap::VectorNodalOverlap, ::Type{T}) where {T<:AbstractFloat} =
    VectorNodalOverlap(_mmgnlse_eltype_in(eltype(overlap.values), T).(overlap.values),
                       T.(overlap.weights); description=overlap.description)

function Base.show(io::IO, overlap::VectorNodalOverlap)
    print(io, "VectorNodalOverlap(", num_spatial_modes(overlap), " modes, ",
          vector_components(overlap), " components, ", nodal_count(overlap), " nodes")
    isempty(overlap.description) || print(io, "; ", overlap.description)
    print(io, ")")
end

"""
    vector_overlap_tensors(overlap::VectorNodalOverlap)

Dense reference tensors of eq. (8), `(; kerr, raman_a, raman_b)` with
`kerr = (raman_a + 2 raman_b) / 3`, in solver index order (output, input,
input, conjugated input). Memory `O(M⁴)`: for small systems and tests.
"""
function vector_overlap_tensors(overlap::VectorNodalOverlap)
    V, w = overlap.values, overlap.weights
    nc, M, Q = size(V)
    T = promote_type(eltype(V), Float64)
    Ta = zeros(T, M, M, M, M)
    Tb = zeros(T, M, M, M, M)
    dot_cc(a, b, q) = sum(conj(V[c, a, q]) * V[c, b, q] for c in 1:nc)   # f_a* · f_b
    dot_nn(a, b, q) = sum(V[c, a, q] * V[c, b, q] for c in 1:nc)         # f_a · f_b
    for q in 1:Q, d in 1:M, c in 1:M, b in 1:M, a in 1:M
        Ta[a, b, c, d] += w[q] * dot_cc(a, b, q) * conj(dot_cc(c, d, q))
        Tb[a, b, c, d] += w[q] / 2 * (dot_cc(a, c, q) * conj(dot_cc(b, d, q)) +
                                      conj(dot_nn(a, d, q)) * dot_nn(b, c, q))
    end
    return (; kerr=(Ta .+ 2 .* Tb) ./ 3, raman_a=Ta, raman_b=Tb)
end

# -- Local response at the nodes ----------------------------------------------

struct _VectorWorkspace{T,PR,PI}
    nodal::Array{Complex{T},3}       # E: nt × Q × nc
    cotangent::Array{Complex{T},3}   # Λ
    response::Array{Complex{T},3}    # P or Ē
    s::Matrix{T}                     # Σ|E|²
    p::Matrix{Complex{T}}            # Σ E²
    a::Matrix{T}                     # 2Re Σ conj(Λ) E
    c::Matrix{Complex{T}}            # Σ Λ E
    channel::Matrix{T}
    filtered::Matrix{T}
    spectrum::Matrix{Complex{T}}
    rfft!::PR
    irfft!::PI
    raman_a::Vector{Complex{T}}
    raman_b::Vector{Complex{T}}
end

function _VectorWorkspace(::Type{T}, nt::Int, Q::Int, nc::Int, raman) where {T}
    channel = zeros(T, nt, Q)
    spectrum = zeros(Complex{T}, nt ÷ 2 + 1, Q)
    half(h) = isempty(h) ? zeros(Complex{T}, nt ÷ 2 + 1) : Complex{T}.(h[1:nt÷2+1])
    field = zeros(Complex{T}, nt, Q, nc)
    return _VectorWorkspace(field, similar(field), similar(field), similar(channel),
                            zeros(Complex{T}, nt, Q), similar(channel),
                            zeros(Complex{T}, nt, Q), channel, similar(channel), spectrum,
                            plan_rfft(channel, 1), plan_irfft(spectrum, nt, 1),
                            half(raman.ha), half(raman.hb))
end

_vector_filter!(filtered, channel, kernel, ws; adjoint::Bool=false) =
    _nodal_filter!(filtered, channel, kernel, ws; adjoint)

function _vector_response!(ws::_VectorWorkspace{T}, fraction) where {T}
    E, P = ws.nodal, ws.response
    nc = size(E, 3)
    f = T(fraction)
    s, p = ws.s, ws.p
    s .= 0
    p .= 0
    for i in 1:nc
        Ei = view(E, :, :, i)
        @. s += abs2(Ei)
        @. p += Ei^2
    end
    c23, c13 = T(2) / 3, T(1) / 3
    for i in 1:nc
        Ei, Pi = view(E, :, :, i), view(P, :, :, i)
        @. Pi = (1 - f) * (c23 * s * Ei + c13 * p * conj(Ei))
    end
    iszero(f) && return P
    channel, filtered = ws.channel, ws.filtered
    _vector_filter!(filtered, s, ws.raman_a, ws)
    for i in 1:nc
        @. P[:, :, i] += f * filtered * E[:, :, i]
    end
    for i in 1:nc, j in i:nc
        Ei, Ej = view(E, :, :, i), view(E, :, :, j)
        @. channel = real(Ei * conj(Ej))
        _vector_filter!(filtered, channel, ws.raman_b, ws)
        @. P[:, :, i] += f * filtered * Ej
        i == j || (@. P[:, :, j] += f * filtered * Ei)
    end
    return P
end

# Ē for the real pairing 2Re Σ conj(Λ) δP.
function _vector_response_vjp!(ws::_VectorWorkspace{T}, fraction) where {T}
    E, Λ, Ē = ws.nodal, ws.cotangent, ws.response
    nc = size(E, 3)
    f = T(fraction)
    s, p, a, c = ws.s, ws.p, ws.a, ws.c
    s .= 0; p .= 0; a .= 0; c .= 0
    for i in 1:nc
        Ei, Li = view(E, :, :, i), view(Λ, :, :, i)
        @. s += abs2(Ei)
        @. p += Ei^2
        @. a += 2 * real(conj(Li) * Ei)
        @. c += Li * Ei
    end
    c23, c13 = T(2) / 3, T(1) / 3
    # Kerr: (2/3)[a E + s Λ + c E*] + (1/3) p Λ*.
    for i in 1:nc
        Ei, Li, Gi = view(E, :, :, i), view(Λ, :, :, i), view(Ē, :, :, i)
        @. Gi = (1 - f) * (c23 * (a * Ei + s * Li + c * conj(Ei)) + c13 * p * conj(Li))
    end
    iszero(f) && return Ē
    channel, filtered = ws.channel, ws.filtered
    # Isotropic: (h_a ⊛ s) Λ + (h_aᵀ ⊛ a) E.
    _vector_filter!(filtered, s, ws.raman_a, ws)
    for i in 1:nc
        @. Ē[:, :, i] += f * filtered * Λ[:, :, i]
    end
    _vector_filter!(filtered, a, ws.raman_a, ws; adjoint=true)
    for i in 1:nc
        @. Ē[:, :, i] += f * filtered * E[:, :, i]
    end
    # Anisotropic: B Λ + sym(h_bᵀ ⊛ M) E with M_ij = 2Re(conj(Λ_i) E_j).
    for i in 1:nc, j in i:nc
        Ei, Ej, Li, Lj = view(E, :, :, i), view(E, :, :, j), view(Λ, :, :, i), view(Λ, :, :, j)
        @. channel = real(Ei * conj(Ej))
        _vector_filter!(filtered, channel, ws.raman_b, ws)
        @. Ē[:, :, j] += f * filtered * Li
        i == j || (@. Ē[:, :, i] += f * filtered * Lj)
        if i == j
            @. channel = 2 * real(conj(Li) * Ei)
        else
            @. channel = real(conj(Li) * Ej) + real(conj(Lj) * Ei)
        end
        _vector_filter!(filtered, channel, ws.raman_b, ws; adjoint=true)
        @. Ē[:, :, i] += f * filtered * Ej
        i == j || (@. Ē[:, :, j] += f * filtered * Ei)
    end
    return Ē
end

# Internal layout M × Q × nc, so each component matrix is contiguous for BLAS.
_vector_layout(values) = permutedims(values, (2, 3, 1))

# E[:, :, c] = A V_c (A: nt × M, V_c: M × Q).
function _vector_synthesize!(nodal, field, values)
    A = view(field, :, :, 1)
    for c in axes(values, 3)
        V = view(values, :, :, c)
        if eltype(values) <: Real
            mul!(reinterpret(real(eltype(nodal)), view(nodal, :, :, c)),
                 reinterpret(real(eltype(A)), A), V)
        else
            mul!(view(nodal, :, :, c), A, V)
        end
    end
    return nodal
end

# out[:, :, 1] = Σ_c P_c W_cᵀ (W_c: M × Q).
function _vector_analyze!(out, response, W)
    O = view(out, :, :, 1)
    for c in axes(W, 3)
        Wc = transpose(view(W, :, :, c))
        beta = c > 1
        if eltype(W) <: Real
            mul!(reinterpret(real(eltype(O)), O),
                 reinterpret(real(eltype(response)), view(response, :, :, c)), Wc, true, beta)
        else
            mul!(O, view(response, :, :, c), Wc, true, beta)
        end
    end
    return out
end

# Synthesis V, analysis conj(V) w, cotangent synthesis V w, cotangent analysis conj(V).
function _vector_matrices(overlap::VectorNodalOverlap)
    values = _vector_layout(overlap.values)
    w = reshape(overlap.weights, 1, :, 1)
    return values, conj.(values) .* w, values .* w, conj.(values)
end

struct _VectorNodalEvaluator{T,V,W,PF,PI} <: _AbstractNonlinearEvaluator
    values::V
    weighted::V
    projected::V
    conjugate::V
    workspace::W
    field_t::Array{Complex{T},3}
    out_t::Array{Complex{T},3}
    fft!::PF
    ifft!::PI
end

function _VectorNodalEvaluator(overlap::VectorNodalOverlap, cache, nt::Int, np::Int)
    np == 1 || throw(ArgumentError(
        "Vector modes carry their own polarization: use a domain without the " *
        ":polarization degree of freedom."))
    T = real(eltype(overlap.weights))
    nc, M, Q = size(overlap.values)
    field_t = zeros(Complex{T}, nt, M, 1)
    out_t = similar(field_t)
    return _VectorNodalEvaluator(_vector_matrices(overlap)...,
                                 _VectorWorkspace(T, nt, Q, nc, cache.raman), field_t, out_t,
                                 plan_fft!(field_t, 1), plan_ifft!(out_t, 1))
end

_evaluator_kind(::_VectorNodalEvaluator) = :vector_nodal

function _evaluate_nonlinear!(out, field_w, evaluator::_VectorNodalEvaluator, parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    ws = evaluator.workspace
    evaluator.field_t .= field_w
    evaluator.fft! * evaluator.field_t
    _vector_synthesize!(ws.nodal, evaluator.field_t, evaluator.values)
    _vector_response!(ws, cache.raman.fraction)
    _vector_analyze!(evaluator.out_t, ws.response, evaluator.weighted)
    evaluator.ifft! * evaluator.out_t
    out .= cache.nonlinear_prefactor .* evaluator.out_t
    return out
end

function _evaluate_nonlinear_vjp!(out, field_w, cotangent_w, evaluator::_VectorNodalEvaluator,
                                  parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    ws = evaluator.workspace
    evaluator.field_t .= field_w
    evaluator.fft! * evaluator.field_t
    _vector_synthesize!(ws.nodal, evaluator.field_t, evaluator.values)
    # Λ_c = fft(conj(p) λ) (V_c w): the transpose of the analysis.
    evaluator.out_t .= conj.(cache.nonlinear_prefactor) .* cotangent_w
    evaluator.fft! * evaluator.out_t
    _vector_synthesize!(ws.cotangent, evaluator.out_t, evaluator.projected)
    _vector_response_vjp!(ws, cache.raman.fraction)
    # λ_in = Σ_c Ē_c conj(V_c)ᵀ, the transpose of the synthesis.
    _vector_analyze!(evaluator.out_t, ws.response, evaluator.conjugate)
    evaluator.ifft! * evaluator.out_t
    out .= evaluator.out_t
    return out
end

# Tensor-interface fallbacks (Tsit5, continuous adjoint): the response is linear
# in the Raman fraction, so these are its fraction-0 and fraction-1 parts.
function _vector_time_cubic(field_t, overlap::VectorNodalOverlap, raman, fraction;
                            cotangent=nothing)
    T = real(eltype(field_t))
    o = real(eltype(overlap.weights)) === T ? overlap : _mmgnlse_converted_overlap(overlap, T)
    nt = size(field_t, 1)
    nc, _, Q = size(o.values)
    ws = _VectorWorkspace(T, nt, Q, nc, raman)
    values, weighted, projected, conjugate = _vector_matrices(o)
    field = Array(field_t)
    _vector_synthesize!(ws.nodal, field, values)
    out = similar(field)
    if cotangent === nothing
        _vector_response!(ws, fraction)
        return _vector_analyze!(out, ws.response, weighted)
    end
    _vector_synthesize!(ws.cotangent, Array(cotangent), projected)
    _vector_response_vjp!(ws, fraction)
    return _vector_analyze!(out, ws.response, conjugate)
end

_mmgnlse_instantaneous_cubic(field_t, overlap::VectorNodalOverlap) =
    _vector_time_cubic(field_t, overlap, _nodal_no_raman(field_t), 0)
_mmgnlse_delayed_cubic(field_t, overlap::VectorNodalOverlap, kernels) =
    _vector_time_cubic(field_t, overlap, kernels, 1)
_mmgnlse_vjp_instantaneous(field, cotangent, overlap::VectorNodalOverlap) =
    _vector_time_cubic(field, overlap, _nodal_no_raman(field), 0; cotangent)
_mmgnlse_vjp_delayed(field, cotangent, overlap::VectorNodalOverlap, raman) =
    _vector_time_cubic(field, overlap, raman, 1; cotangent)

# -- Weak-guidance vector modes from LP × polarization -------------------------

"""
    VectorModeData

Vector carrier modes: `fields[y, x, c, a]` is Cartesian component `c` of mode
`a` on the grid, `beta0` the propagation constants, `labels` the vector labels
`(family, l, m, parity)` with family `:HE`, `:EH`, `:TE` or `:TM`, and
`vector_to_lp` the orthogonal map `a_LP = U a_vector` onto the scalar LP modes
times x/y (mode-fast: all x components, then all y components).
"""
struct VectorModeData{T<:Real,L,SL}
    x::Vector{T}
    y::Vector{T}
    fields::Array{T,4}
    beta0::Vector{T}
    labels::L
    wavelength::T
    scalar_labels::SL
    vector_to_lp::Matrix{T}
    delta_beta0::Vector{T}
end

# Complete LP groups (l, m) in label order: (indices, l) with cos then sin.
function _lp_groups(labels)
    groups = Tuple{Vector{Int},Int,Int}[]
    seen = Dict{Tuple{Int,Int},Int}()
    for (j, label) in enumerate(labels)
        key = (label.l, label.m)
        if haskey(seen, key)
            push!(groups[seen[key]][1], j)
        else
            push!(groups, ([j], label.l, label.m))
            seen[key] = length(groups)
        end
    end
    for (indices, l, m) in groups
        expected = l == 0 ? 1 : 2
        length(indices) == expected || throw(ArgumentError(
            "LP$(l)$(m) is incomplete (only one of its cos/sin partners); vector modes " *
            "need complete LP groups. Request a mode count that ends on a full group."))
        if l > 0
            labels[indices[1]].parity == :cos || reverse!(indices)
        end
    end
    return groups
end

"""
LP×polarization → vector map `U` (a_LP = U a_vector) and vector labels, with
`signs[j]` the sign of stored LP mode j relative to its canonical analytic form
(positive leading radial coefficient, cos/sin angular factor).
"""
function _weak_guidance_basis(labels, signs)
    M = length(labels)
    U = zeros(2M, 2M)
    vector_labels = NamedTuple[]
    r = inv(sqrt(2.0))
    column = 0
    for (indices, l, m) in _lp_groups(labels)
        if l == 0
            j = indices[1]
            for (pol, parity) in ((0, :even), (M, :odd))
                column += 1
                U[j + pol, column] = signs[j]
                push!(vector_labels, (family=:HE, l=1, m=m, parity=parity, lp=(0, m)))
            end
            continue
        end
        jc, js = indices
        # (rows: c_x, s_x, c_y, s_y) for HE^e, HE^o, then EH^e / TM, EH^o / TE.
        patterns = ((r, 0, 0, -r), (0, r, r, 0), (r, 0, 0, r), (0, r, -r, 0))
        families = l == 1 ?
            ((:HE, 2, :even), (:HE, 2, :odd), (:TM, 0, :none), (:TE, 0, :none)) :
            ((:HE, l + 1, :even), (:HE, l + 1, :odd), (:EH, l - 1, :even), (:EH, l - 1, :odd))
        for (pattern, (family, order, parity)) in zip(patterns, families)
            column += 1
            U[jc, column] = pattern[1] * signs[jc]
            U[js, column] = pattern[2] * signs[js]
            U[jc + M, column] = pattern[3] * signs[jc]
            U[js + M, column] = pattern[4] * signs[js]
            push!(vector_labels, (family=family, l=order, m=m, parity=parity, lp=(l, m)))
        end
    end
    return U, vector_labels
end

# First-order polarization correction δβ (m⁻¹) of eq. (2)-(4) from I1, I2.
function _family_delta_beta(family, l_lp, I1, I2)
    l_lp == 0 && return I1
    family === :TE && return zero(I1)
    family === :TM && return 2 * (I1 + I2)
    family === :HE && return I1 - I2
    return I1 + I2                                   # EH
end

function _lp_polarization_integrals(fiber::GRIN, material, label, wavelength)
    k0 = 2pi / wavelength
    core = _material_index_checked(material, wavelength)
    Cv = fiber.NA^2 / (2k0 * core^3 * fiber.core_radius^2)
    return -Cv, label.l * Cv
end

function _lp_polarization_integrals(fiber::StepIndex, material, label, wavelength)
    V = 2pi * fiber.core_radius * fiber.NA / wavelength
    u = _tracked_step_root(label, V)
    w = sqrt(V^2 - u^2)
    l = label.l
    J(n) = SpecialFunctions.besselj(n, u)
    kk = exp(_log_besselk(l - 1, w) + _log_besselk(l + 1, w) - 2_log_besselk(l, w))
    D = (J(l)^2 * kk - J(l - 1) * J(l + 1)) / 2
    k0 = 2pi / wavelength
    core = _material_index_checked(material, wavelength)
    Delta = fiber.NA^2 / (2core^2)
    scale = Delta / (2k0 * core * fiber.core_radius^2 * D)
    derivative = u * (J(l - 1) - J(l + 1)) / 2        # u J_l'(u)
    return scale * J(l) * derivative, scale * l * J(l)^2
end

function _vector_delta_beta(fiber, material, scalar_labels, vector_labels, wavelength)
    by_group = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    for label in scalar_labels
        key = (label.l, label.m)
        haskey(by_group, key) ||
            (by_group[key] = _lp_polarization_integrals(fiber, material, label, wavelength))
    end
    return [_family_delta_beta(v.family, v.lp[1], by_group[v.lp]...) for v in vector_labels]
end

# Canonical (unsigned) LP radial profile at radius r, unnormalized.
function _lp_canonical_radial(fiber::GRIN, label, r)
    q = 2pi / fiber.lambda0 * fiber.NA / fiber.core_radius
    return (sqrt(q) * r)^label.l * _associated_laguerre(label.p, label.l, q * r^2) *
           exp(-q * r^2 / 2)
end

function _lp_canonical_radial(fiber::StepIndex, label, r)
    V = 2pi * fiber.core_radius * fiber.NA / fiber.lambda0
    u, rho = label.u, r / fiber.core_radius
    w = sqrt(V^2 - u^2)
    rho <= 1 && return SpecialFunctions.besselj(label.l, u * rho)
    return SpecialFunctions.besselj(label.l, u) * _besselk_ratio(label.l, w * rho, label.l, w)
end

_lp_angular(label, phi) = label.parity == :axisymmetric ? 1.0 :
                          label.parity == :cos ? cos(label.l * phi) : sin(label.l * phi)

function _lp_signs(fiber, labels, fields, x, y)
    map(enumerate(labels)) do (j, label)
        overlap = 0.0
        for ix in eachindex(x), iy in eachindex(y)
            r, phi = hypot(x[ix], y[iy]), atan(y[iy], x[ix])
            overlap += fields[iy, ix, j] * _lp_canonical_radial(fiber, label, r) *
                       _lp_angular(label, phi)
        end
        overlap == 0 && throw(ArgumentError("Cannot determine the sign of LP mode $j."))
        sign(overlap)
    end
end

# Polar product rule for step-index LP modes: Gauss-Legendre radii in the core
# and in the evanescent cladding (cut where the slowest decay is e^-36), N_φ
# uniform angles exact for the quartic angular products.
function _step_polar_nodes(fiber::StepIndex, labels; radial_order=nothing,
                           angular_points=nothing)
    V = 2pi * fiber.core_radius * fiber.NA / fiber.lambda0
    a = fiber.core_radius
    wmin = minimum(sqrt(V^2 - label.u^2) for label in labels)
    outer = a * (1 + 36 / (2wmin))
    lmax = maximum(label.l for label in labels)
    nphi = angular_points === nothing ? 4lmax + 4 : Int(angular_points)
    # Quartic products of J_l(u r/a): about two points per radial oscillation
    # beyond a floor (24 per segment gives 1e-15 at V ≈ 15).
    umax = maximum(label.u for label in labels)
    radial_order = radial_order === nothing ?
                   clamp(ceil(Int, 16 + 1.2umax + lmax / 2), 24, 160) : Int(radial_order)
    radii, radial_weights = Float64[], Float64[]
    for (lo, hi) in ((0.0, a), (a, outer))
        r, w = _gauss_legendre_rule(radial_order, lo, hi)
        append!(radii, r)
        append!(radial_weights, w .* r)
    end
    phis = (0:nphi-1) .* (2pi / nphi)
    nodes = [(r * cos(phi), r * sin(phi)) for phi in phis for r in radii]
    weights = [w * 2pi / nphi for _ in phis for w in radial_weights]
    return first.(nodes), last.(nodes), weights, radii, radial_weights
end

# Analytically normalized step-index LP values at the polar nodes (rows: modes).
function _step_nodal_values(fiber::StepIndex, labels, signs; kwargs...)
    xs, ys, weights, radii, radial_weights = _step_polar_nodes(fiber, labels; kwargs...)
    values = zeros(length(labels), length(xs))
    for (j, label) in enumerate(labels)
        Nr = sum(radial_weights .* _lp_canonical_radial.(Ref(fiber), Ref(label), radii) .^ 2)
        norm = label.l == 0 ? sqrt(2pi * Nr) : sqrt(pi * Nr)
        for q in eachindex(xs)
            r, phi = hypot(xs[q], ys[q]), atan(ys[q], xs[q])
            values[j, q] = signs[j] * _lp_canonical_radial(fiber, label, r) *
                           _lp_angular(label, phi) / norm
        end
    end
    return values, weights
end

function _vector_values(scalar_values, U)
    M = size(scalar_values, 1)
    Vx = transpose(U[1:M, :]) * scalar_values
    Vy = transpose(U[M+1:2M, :]) * scalar_values
    values = zeros(eltype(Vx), 2, 2M, size(scalar_values, 2))
    values[1, :, :] .= Vx
    values[2, :, :] .= Vy
    return values
end

function _vector_fields(fields, U)
    ny, nx, M = size(fields)
    flat = reshape(fields, :, M)
    out = zeros(ny, nx, 2, 2M)
    out[:, :, 1, :] .= reshape(flat * U[1:M, :], ny, nx, 2M)
    out[:, :, 2, :] .= reshape(flat * U[M+1:2M, :], ny, nx, 2M)
    return out
end

# Vector channels for compute_fiber_properties(...; polarization=:vector).
function _weak_guidance_vector_modes(fiber, material, labels, fields, x, y, beta_samples,
                                     offsets, omega0; quadrature_order)
    signs = _lp_signs(fiber, labels, fields, x, y)
    U, vector_labels = _weak_guidance_basis(labels, signs)
    M = length(labels)
    lp_index = Dict((l.l, l.m) => j for (j, l) in enumerate(labels))
    scalar_of = [lp_index[v.lp] for v in vector_labels]
    c_ps = 2.99792458e-4
    vector_samples = similar(beta_samples, size(beta_samples, 1), 2M)
    for (k, offset) in enumerate(offsets)
        wavelength = 2pi * c_ps / (omega0 + offset)
        delta = _vector_delta_beta(fiber, material, labels, vector_labels, wavelength)
        vector_samples[k, :] .= beta_samples[k, scalar_of] .+ delta
    end
    delta0 = _vector_delta_beta(fiber, material, labels, vector_labels, fiber.lambda0)
    scalar_values, weights = if fiber isa GRIN
        nodal = _grin_quadrature_nodal_overlap(fiber, material, labels, fields, :LP, x, y;
                                               quadrature_order)
        Matrix(nodal_values(nodal)), Vector{Float64}(nodal.weights)
    else
        _step_nodal_values(fiber, labels, signs)
    end
    description = fiber isa GRIN ? "weak-guidance vector, Gauss-Hermite order $quadrature_order" :
                  "weak-guidance vector, polar rule"
    overlap = VectorNodalOverlap(_vector_values(scalar_values, U), weights; description)
    return (; U, labels=vector_labels, samples=vector_samples, delta0, overlap,
            fields=_vector_fields(fields, U), scalar_of)
end

# -- Sensitivities of the dispersion to the fiber design -----------------------

# ∂β/∂p (m⁻¹ per unit of p) of one scalar mode at one wavelength.
function _scalar_beta_derivative(fiber::GRIN, material, label, wavelength, parameter)
    k0 = 2pi / wavelength
    beta = _grin_beta(fiber, material, label, wavelength)
    g1, a, NA = label.order + 1, fiber.core_radius, fiber.NA
    parameter === :core_radius && return k0 * NA * g1 / (a^2 * beta)
    parameter === :NA && return -k0 * g1 / (a * beta)
    throw(ArgumentError("parameter must be :core_radius or :NA."))
end

function _scalar_beta_derivative(fiber::StepIndex, material, label, wavelength, parameter)
    k0 = 2pi / wavelength
    a, NA = fiber.core_radius, fiber.NA
    V = k0 * a * NA
    u = _tracked_step_root(label, Float64(V))           # Bessel roots in Float64
    beta = _step_beta(fiber, material, label, wavelength)
    # du/dV = (u/V)(1 - κ_l(w)) with κ_l = K_l² / (K_{l-1} K_{l+1}) (Snyder & Love,
    # step profile), in scaled Bessel functions; replaces central differences of
    # the characteristic equation, which left ~1e-10 relative noise.
    w = sqrt(Float64(V)^2 - u^2)
    l = label.l
    kappa = SpecialFunctions.besselkx(l, w)^2 /
            (SpecialFunctions.besselkx(abs(l - 1), w) * SpecialFunctions.besselkx(l + 1, w))
    du_dV = u / V * (1 - kappa)
    # β² = (k0 n_c)² - (u/a)².
    parameter === :core_radius && return (u^2 / a^3 - (u / a^2) * du_dV * k0 * NA) / beta
    parameter === :NA && return -(u / a^2) * du_dV * k0 * a / beta
    throw(ArgumentError("parameter must be :core_radius or :NA."))
end

# ∂δβ/∂p of the first-order polarization correction, by central differences of
# the closed forms (smooth in the parameters).
function _vector_delta_beta_derivative(fiber, material, labels, vector_labels, wavelength,
                                       parameter)
    value = getproperty(fiber, parameter)
    h = 1e-6 * value
    shifted(x) = parameter === :core_radius ?
        typeof(fiber)(fiber.lambda0, x, fiber.NA) : typeof(fiber)(fiber.lambda0, fiber.core_radius, x)
    plus = _vector_delta_beta(shifted(value + h), material, labels, vector_labels, wavelength)
    minus = _vector_delta_beta(shifted(value - h), material, labels, vector_labels, wavelength)
    return (plus .- minus) ./ 2h
end

"""
    beta_sensitivity(fiber, material, num_modes; parameter=:core_radius,
                     polarization=:scalar, mode_basis=nothing, beta_order=5,
                     dispersion_span=35.0, dispersion_samples=13, dispersion_fit_order=12)

Derivative of the `TaylorBeta` coefficients that `compute_fiber_properties`
returns with respect to the fiber `parameter` (`:core_radius` or `:NA`), for
`GRIN` and `StepIndex` fibers (scalar or weak-guidance vector modes): an array
shaped like `props.beta.coefficients` (ps^k/m per unit of the parameter). The
scalar β derivatives are analytic (GRIN closed form; step index from
`du/dV = (u/V)(1 - K_l²/(K_{l-1} K_{l+1}))`), evaluated and fitted in 128-bit
floats like the β samples; the Taylor fit is linear in the samples, so it
carries them exactly. Combine with
`get_parameter_gradients(adjoint).beta` for dJ/dparameter through β. For GRIN
the overlap scales exactly as `k0 NA / a`, which `get_parameter_gradients(…).n2`
covers: `dJ/dlnS = n2 · dJ/dn2`.
"""
function beta_sensitivity(fiber::Union{GRIN,StepIndex}, material, num_modes::Integer;
                          parameter::Symbol=:core_radius, polarization=:scalar,
                          mode_basis=nothing, beta_order::Integer=5,
                          dispersion_span::Real=35.0,
                          dispersion_samples::Integer=max(13, 2beta_order + 3),
                          dispersion_fit_order::Integer=min(12, dispersion_samples - 1))
    parameter in (:core_radius, :NA) || throw(ArgumentError(
        "parameter must be :core_radius or :NA."))
    vector = _normalize_polarization(polarization) === :vector
    basis = fiber isa GRIN ? (mode_basis === nothing ? (vector ? :LP : :HG) : mode_basis) : :LP
    scalar_modes = vector ? num_modes ÷ 2 : num_modes
    labels = fiber isa GRIN ? (basis == :HG ? _grin_hg_labels(scalar_modes) :
                               _grin_lp_labels(scalar_modes)) :
                              _step_labels(fiber, scalar_modes)
    offsets, omega0 = _dispersion_offsets(fiber.lambda0, beta_order, dispersion_span,
                                          dispersion_samples)
    # In 128-bit floats, like the β samples of compute_fiber_properties: the
    # derivative is dominated by a smooth part, and Float64 rounding of it would
    # swamp its high-order Taylor coefficients.
    derivative = setprecision(BigFloat, 128) do
        samples = Matrix{BigFloat}(undef, length(offsets), length(labels))
        for (k, offset) in enumerate(offsets), (m, label) in enumerate(labels)
            wavelength = 2 * BigFloat(pi) * _FIBER_C_M_PER_PS / (BigFloat(omega0) + offset)
            samples[k, m] = _scalar_beta_derivative(fiber, material, label, wavelength,
                                                    parameter)
        end
        samples
    end
    if vector
        signs = ones(length(labels))                 # δβ does not depend on the signs
        _, vector_labels = _weak_guidance_basis(labels, signs)
        lp_index = Dict((l.l, l.m) => j for (j, l) in enumerate(labels))
        scalar_of = [lp_index[v.lp] for v in vector_labels]
        vector_derivative = similar(derivative, length(offsets), length(vector_labels))
        for (k, offset) in enumerate(offsets)
            wavelength = 2pi * _FIBER_C_M_PER_PS / (omega0 + offset)
            vector_derivative[k, :] .= derivative[k, scalar_of] .+
                _vector_delta_beta_derivative(fiber, material, labels, vector_labels,
                                              wavelength, parameter)
        end
        derivative = vector_derivative
    end
    return _fit_taylor_beta(offsets, derivative, beta_order, dispersion_fit_order).coefficients
end
