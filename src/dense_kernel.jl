# Dense spatial overlaps as matrix products over pair channels.
#
# With pair channels X_cd(t) = A_c(t) conj(A_d(t)), the Kerr and Raman terms of a
# dense overlap are P_a = Σ_b Z_ab A_b with Z = G(X) Sᵀ, S viewed as an
# M² × M² matrix (row ab, column cd) and G(X) = (1 - f) X + f h ⊛ X. Two
# polarizations use four such terms:
#
#   G1 = (1-f)(Xxx + 2/3 Xyy) + f(h_a ⊛ (Xxx + Xyy) + h_b ⊛ Xxx)   -> P_x += Z1 A_x
#   G2 = (1-f) 1/3 Xyx + f/2 h_b ⊛ (Xxy + Xyx)                      -> P_x += Z2 A_y
#   G3 = (1-f)(Xyy + 2/3 Xxx) + f(h_a ⊛ (Xxx + Xyy) + h_b ⊛ Xyy)   -> P_y += Z3 A_y
#   G4 = (1-f) 1/3 Xxy + f/2 h_b ⊛ (Xxy + Xyx)                      -> P_y += Z4 A_x
#
# with Xαβ_cd = A_cα conj(A_dβ). This is the reference contraction of
# `dense_spatial_isotropic_cubic` and `_mmgnlse_dense_spatial_raman` with one
# GEMM per term instead of an M⁴ loop over time slices.

mutable struct _DenseEvaluator{T,C,PF,PI} <: _AbstractNonlinearEvaluator
    Smat::Matrix{C}                  # M² × M²
    nm::Int
    np::Int
    field_t::Array{Complex{T},3}     # nt × M × np
    out_t::Array{Complex{T},3}
    X::Vector{Matrix{Complex{T}}}    # pair channels: [X] or [Xxx, Xyy, Xxy, Xyx]
    F::Vector{Matrix{Complex{T}}}    # filtered channels / scratch
    G::Matrix{Complex{T}}            # (terms·nt) × M²
    Z::Matrix{Complex{T}}
    ha::Vector{Complex{T}}
    hb::Vector{Complex{T}}
    htotal::Vector{Complex{T}}
    cotangent::Array{Complex{T},3}
    fft!::PF                         # along time, on an nt × M² matrix
    ifft!::PI
    fft_field!::Any
    ifft_field!::Any
end

_dense_terms(np) = np == 1 ? 1 : 4

function _DenseEvaluator(overlap::SpatialOverlap, cache, nt::Int, np::Int)
    T = _mmgnlse_cache_precision(cache)
    S = overlap.values
    nm = size(S, 1)
    C = eltype(S) <: Real ? T : Complex{T}
    Smat = Matrix{C}(reshape(S, nm^2, nm^2))
    nterms = _dense_terms(np)
    channel() = zeros(Complex{T}, nt, nm^2)
    X = [channel() for _ in 1:(np == 1 ? 1 : 4)]
    F = [channel() for _ in 1:(np == 1 ? 2 : 6)]
    full(h) = isempty(h) ? zeros(Complex{T}, nt) : Complex{T}.(h)
    field_t = zeros(Complex{T}, nt, nm, np)
    out_t = similar(field_t)
    ha, hb = full(cache.raman.ha), full(cache.raman.hb)
    return _DenseEvaluator(Smat, nm, np, field_t, out_t, X, F,
                           zeros(Complex{T}, nterms * nt, nm^2),
                           zeros(Complex{T}, nterms * nt, nm^2),
                           ha, hb, ha .+ hb, similar(field_t),
                           plan_fft!(F[1], 1), plan_ifft!(F[1], 1),
                           plan_fft!(field_t, 1), plan_ifft!(out_t, 1))
end

_evaluator_kind(::_DenseEvaluator) = :dense

# Z = G B for complex G and real or complex B (real B as a real GEMM).
function _dense_gemm!(Z, G, B)
    if eltype(B) <: Real
        mul!(reinterpret(real(eltype(Z)), Z), reinterpret(real(eltype(G)), G), B)
    else
        mul!(Z, G, B)
    end
    return Z
end

# out = h ⊛ x = fft(H .* ifft(x)) per column; `adjoint` uses conj(H).
function _dense_filter!(out, x, H, ev::_DenseEvaluator; adjoint::Bool=false)
    out .= x
    ev.ifft! * out
    adjoint ? (out .*= conj.(H)) : (out .*= H)
    ev.fft! * out
    return out
end

# Xαβ[:, c + (d-1)M] = A_α[:, c] .* conj(A_β[:, d]).
function _dense_pairs!(X, A, α, β, nm)
    @inbounds for d in 1:nm, c in 1:nm
        col = c + (d - 1) * nm
        @simd for t in axes(A, 1)
            X[t, col] = A[t, c, α] * conj(A[t, d, β])
        end
    end
    return X
end

# out[:, a, o] += Σ_b Z[rows, a + (b-1)M] A[:, b, i].
function _dense_apply!(out, Z, rows, A, o, i, nm)
    nt = size(A, 1)
    @inbounds for b in 1:nm, a in 1:nm
        col = a + (b - 1) * nm
        @simd for t in 1:nt
            out[t, a, o] += Z[rows[t], col] * A[t, b, i]
        end
    end
    return out
end

function _dense_cubic!(ev::_DenseEvaluator{T}, fraction) where {T}
    A, P = ev.field_t, ev.out_t
    nt, nm = size(A, 1), ev.nm
    f = T(fraction)
    fill!(P, 0)
    if ev.np == 1
        X, Xh = ev.X[1], ev.F[1]
        _dense_pairs!(X, A, 1, 1, nm)
        G = view(ev.G, 1:nt, :)
        if iszero(f)
            G .= X
        else
            _dense_filter!(Xh, X, ev.htotal, ev)
            @. G = (1 - f) * X + f * Xh
        end
        _dense_gemm!(ev.Z, ev.G, transpose(ev.Smat))
        return _dense_apply!(P, ev.Z, 1:nt, A, 1, 1, nm)
    end
    Xxx, Xyy, Xxy, Xyx = ev.X
    _dense_pairs!(Xxx, A, 1, 1, nm); _dense_pairs!(Xyy, A, 2, 2, nm)
    _dense_pairs!(Xxy, A, 1, 2, nm); _dense_pairs!(Xyx, A, 2, 1, nm)
    c23, c13 = T(2) / 3, T(1) / 3
    G1, G2 = view(ev.G, 1:nt, :), view(ev.G, nt+1:2nt, :)
    G3, G4 = view(ev.G, 2nt+1:3nt, :), view(ev.G, 3nt+1:4nt, :)
    @. G1 = (1 - f) * (Xxx + c23 * Xyy)
    @. G2 = (1 - f) * c13 * Xyx
    @. G3 = (1 - f) * (Xyy + c23 * Xxx)
    @. G4 = (1 - f) * c13 * Xxy
    if !iszero(f)
        qa, qxx, qyy, qxy, tmp = ev.F[1], ev.F[2], ev.F[3], ev.F[4], ev.F[5]
        @. tmp = Xxx + Xyy
        _dense_filter!(qa, tmp, ev.ha, ev)
        _dense_filter!(qxx, Xxx, ev.hb, ev)
        _dense_filter!(qyy, Xyy, ev.hb, ev)
        @. tmp = Xxy + Xyx
        _dense_filter!(qxy, tmp, ev.hb, ev)
        @. G1 += f * (qa + qxx)
        @. G2 += f / 2 * qxy
        @. G3 += f * (qa + qyy)
        @. G4 += f / 2 * qxy
    end
    _dense_gemm!(ev.Z, ev.G, transpose(ev.Smat))
    _dense_apply!(P, ev.Z, 1:nt, A, 1, 1, nm)
    _dense_apply!(P, ev.Z, nt+1:2nt, A, 1, 2, nm)
    _dense_apply!(P, ev.Z, 2nt+1:3nt, A, 2, 2, nm)
    _dense_apply!(P, ev.Z, 3nt+1:4nt, A, 2, 1, nm)
    return P
end

function _evaluate_nonlinear!(out, field_w, ev::_DenseEvaluator, parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    ev.field_t .= field_w
    ev.fft_field! * ev.field_t
    _dense_cubic!(ev, cache.raman.fraction)
    ev.ifft_field! * ev.out_t
    out .= cache.nonlinear_prefactor .* ev.out_t
    return out
end

# Cotangent of pair channels X̄αβ -> Ā: X_cd = A_cα conj(A_dβ).
function _dense_pairs_vjp!(Abar, Xbar, A, α, β, nm)
    @inbounds for d in 1:nm, c in 1:nm
        col = c + (d - 1) * nm
        @simd for t in axes(A, 1)
            x = Xbar[t, col]
            Abar[t, c, α] += x * A[t, d, β]
            Abar[t, d, β] += conj(x) * A[t, c, α]
        end
    end
    return Abar
end

# For P_o += Z A_i: Ā_i += Zᴴ Λ_o per time, and Ξ[rows] = Λ_o ⊗ conj(A_i).
function _dense_apply_vjp!(Abar, Xi, Z, rows, Λ, A, o, i, nm)
    nt = size(A, 1)
    @inbounds for b in 1:nm, a in 1:nm
        col = a + (b - 1) * nm
        @simd for t in 1:nt
            Abar[t, b, i] += conj(Z[rows[t], col]) * Λ[t, a, o]
            Xi[rows[t], col] = Λ[t, a, o] * conj(A[t, b, i])
        end
    end
    return Abar
end

function _evaluate_nonlinear_vjp!(out, field_w, cotangent_w, ev::_DenseEvaluator{T},
                                  parameters, cache) where {T}
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    nt, nm, np = size(field_w, 1), ev.nm, ev.np
    f = T(cache.raman.fraction)
    A = ev.field_t
    A .= field_w
    ev.fft_field! * A
    _dense_cubic!(ev, f)                         # fills G, Z and the pair channels
    Λ = ev.cotangent                             # cotangent of the time-domain cubic term
    Λ .= conj.(cache.nonlinear_prefactor) .* cotangent_w
    ev.fft_field! * Λ
    Abar = ev.out_t
    fill!(Abar, 0)
    Xi, Gbar = ev.G, ev.Z                        # reuse: Ξ, then Ḡ = Ξ conj(S)
    Sconj = eltype(ev.Smat) <: Real ? ev.Smat : conj.(ev.Smat)
    if np == 1
        _dense_apply_vjp!(Abar, Xi, ev.Z, 1:nt, Λ, A, 1, 1, nm)
        _dense_gemm!(Gbar, Xi, Sconj)
        Xbar, scratch = ev.F[1], ev.F[2]
        Gb = view(Gbar, 1:nt, :)
        if iszero(f)
            Xbar .= Gb
        else
            _dense_filter!(scratch, Gb, ev.htotal, ev; adjoint=true)
            @. Xbar = (1 - f) * Gb + f * scratch
        end
        _dense_pairs_vjp!(Abar, Xbar, A, 1, 1, nm)
    else
        Z = ev.Z                                 # read before Ḡ overwrites it
        _dense_apply_vjp!(Abar, Xi, Z, 1:nt, Λ, A, 1, 1, nm)
        _dense_apply_vjp!(Abar, Xi, Z, nt+1:2nt, Λ, A, 1, 2, nm)
        _dense_apply_vjp!(Abar, Xi, Z, 2nt+1:3nt, Λ, A, 2, 2, nm)
        _dense_apply_vjp!(Abar, Xi, Z, 3nt+1:4nt, Λ, A, 2, 1, nm)
        _dense_gemm!(Gbar, Xi, Sconj)
        G1, G2 = view(Gbar, 1:nt, :), view(Gbar, nt+1:2nt, :)
        G3, G4 = view(Gbar, 2nt+1:3nt, :), view(Gbar, 3nt+1:4nt, :)
        Xxx, Xyy, Xxy, Xyx, s1, s2 = ev.F
        c23, c13 = T(2) / 3, T(1) / 3
        @. Xxx = (1 - f) * (G1 + c23 * G3)
        @. Xyy = (1 - f) * (c23 * G1 + G3)
        @. Xxy = (1 - f) * c13 * G4
        @. Xyx = (1 - f) * c13 * G2
        if !iszero(f)
            @. s2 = G1 + G3
            _dense_filter!(s1, s2, ev.ha, ev; adjoint=true)
            @. Xxx += f * s1
            @. Xyy += f * s1
            _dense_filter!(s1, G1, ev.hb, ev; adjoint=true)
            @. Xxx += f * s1
            _dense_filter!(s1, G3, ev.hb, ev; adjoint=true)
            @. Xyy += f * s1
            @. s2 = G2 + G4
            _dense_filter!(s1, s2, ev.hb, ev; adjoint=true)
            @. Xxy += f / 2 * s1
            @. Xyx += f / 2 * s1
        end
        _dense_pairs_vjp!(Abar, Xxx, A, 1, 1, nm)
        _dense_pairs_vjp!(Abar, Xyy, A, 2, 2, nm)
        _dense_pairs_vjp!(Abar, Xxy, A, 1, 2, nm)
        _dense_pairs_vjp!(Abar, Xyx, A, 2, 1, nm)
    end
    ev.ifft_field! * Abar
    out .= Abar
    return out
end
