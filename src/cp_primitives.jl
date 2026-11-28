# CP decomposition primitives: the CPDecomposition container, unfoldings,
# Khatri-Rao products, MTTKRP, warm-started ALS (used by mmgnlse_cp.jl) and
# the cached scalar CP right-hand side (used by the scalar kernels).

Base.@kwdef struct CPDecomposition{T}
    λ::Vector{T}
    U::NTuple{4,Matrix{T}}
end


function _as_cp(cp::CPDecomposition{T}) where {T}
    return cp
end

function _as_cp(cp)
    λ = collect(cp.λ)
    U = ntuple(i -> Matrix(cp.U[i]), 4)
    return CPDecomposition(; λ=λ, U=U)
end

function _scaled_cp(cp, scale)
    cpd = _as_cp(cp)
    return CPDecomposition(; λ=scale .* cpd.λ, U=cpd.U)
end

function cp_reconstruct(cp, dims::NTuple{4,Int})
    cpd = _as_cp(cp)
    T = eltype(cpd.λ)
    out = zeros(T, dims)
    U1, U2, U3, U4 = cpd.U
    @inbounds for r in eachindex(cpd.λ)
        λr = cpd.λ[r]
        for i4 in 1:dims[4], i3 in 1:dims[3], i2 in 1:dims[2], i1 in 1:dims[1]
            out[i1, i2, i3, i4] += λr * U1[i1, r] * U2[i2, r] * U3[i3, r] * U4[i4, r]
        end
    end
    return out
end

cp_reconstruct(cp, template::AbstractArray{<:Any,4}) = cp_reconstruct(cp, size(template))

function _mode_unfold(X::AbstractArray, n::Integer)
    order = (n, (k for k in 1:ndims(X) if k != n)...)
    return reshape(permutedims(X, order), size(X, n), :)
end

function _mode_unfold!(workspace, X::AbstractArray, n::Integer)
    order = (n, (k for k in 1:ndims(X) if k != n)...)
    destination_shape = ntuple(index -> size(X, order[index]), ndims(X))
    destination = reshape(workspace, destination_shape)
    permutedims!(destination, X, order)
    return reshape(destination, size(X, n), :)
end

function _khatri_rao_rows(factors::Vector{<:AbstractMatrix})
    kr = Array(factors[1])
    R = size(kr, 2)
    for F in factors[2:end]
        old_rows = size(kr, 1)
        new_rows = size(F, 1)
        out = similar(kr, old_rows * new_rows, R)
        @inbounds for j in 1:new_rows, i in 1:old_rows
            out[(j - 1) * old_rows + i, :] .= kr[i, :] .* F[j, :]
        end
        kr = out
    end
    return kr
end

function _khatri_rao_rows3!(destination, factors;
                            conjugate_factors::Bool=false)
    length(factors) == 3 || throw(ArgumentError(
        "Fourth-order CP MTTKRP requires exactly three factors."))
    first_factor, second_factor, third_factor = factors
    rows1, rank = size(first_factor)
    rows2 = size(second_factor, 1)
    rows3 = size(third_factor, 1)
    size(destination) == (rows1 * rows2 * rows3, rank) ||
        throw(DimensionMismatch(
            "Khatri–Rao destination has size $(size(destination)); expected " *
            "$((rows1 * rows2 * rows3, rank))."))
    shaped = reshape(destination, rows1, rows2, rows3, rank)
    if conjugate_factors
        shaped .= conj.(reshape(first_factor, rows1, 1, 1, rank)) .*
                  conj.(reshape(second_factor, 1, rows2, 1, rank)) .*
                  conj.(reshape(third_factor, 1, 1, rows3, rank))
    else
        shaped .= reshape(first_factor, rows1, 1, 1, rank) .*
                  reshape(second_factor, 1, rows2, 1, rank) .*
                  reshape(third_factor, 1, 1, rows3, rank)
    end
    return destination
end

function _cp_mttkrp_blocked(unfolded, factors, rest,
                            rank_block_size::Integer;
                            conjugate_factors::Bool=false)
    rank = size(factors[1], 2)
    block = min(Int(rank_block_size), rank)
    block > 0 || throw(ArgumentError(
        "rank_block_size must be positive."))
    result = similar(factors[1], size(unfolded, 1), rank)
    khatri_rao_workspace = similar(
        factors[1], size(unfolded, 2), block)
    for first_column in 1:block:rank
        last_column = min(first_column + block - 1, rank)
        columns = first_column:last_column
        khatri_rao = view(
            khatri_rao_workspace, :, 1:length(columns))
        _khatri_rao_rows3!(
            khatri_rao,
            [view(factors[index], :, columns) for index in rest];
            conjugate_factors)
        mul!(view(result, :, columns), unfolded, khatri_rao)
    end
    return result
end

function _cp_relative_error_from_mttkrp(X, weights, factors,
                                        rank_block_size::Integer;
                                        symmetric_source::Bool=false)
    source_norm2 = sum(abs2, X)
    source_norm2 == 0 && return 0.0
    # Mode one is already contiguous in Julia's column-major storage.
    unfolded = reshape(X, size(X, 1), :)
    mttkrp = _cp_mttkrp_blocked(
        unfolded, factors, (2, 3, 4), rank_block_size;
        conjugate_factors=eltype(X) <: Complex)
    cross = sum(weights .* vec(sum(conj.(factors[1]) .* mttkrp; dims=1)))
    gram = ones(promote_type(eltype(weights), eltype(factors[1])),
                length(weights), length(weights))
    for factor in factors
        gram .*= adjoint(factor) * factor
    end
    approximation_norm2 = real(dot(weights, gram * weights))
    residual2 = real(source_norm2 + approximation_norm2 - 2cross)
    return sqrt(max(Float64(residual2 / source_norm2), 0.0))
end

function _normalize_columns!(A; floor_norm=eps(real(eltype(A))))
    R = size(A, 2)
    norms = zeros(real(eltype(A)), R)
    @inbounds for r in 1:R
        nr = norm(view(A, :, r))
        if nr <= floor_norm
            nr = one(real(eltype(A)))
        else
            A[:, r] ./= nr
        end
        norms[r] = nr
    end
    return norms
end

function _warm_started_factors(X::AbstractArray{T,4}, rank::Integer;
                               init=nothing, rng=Random.default_rng(),
                               source_norm=nothing) where {T}
    rank > 0 || error("rank must be positive.")
    U = ntuple(n -> 0.01 .* randn(rng, T, size(X, n), rank), 4)
    λ = ones(T, rank)
    if init !== nothing
        init_cp = _as_cp(init)
        r0 = min(length(init_cp.λ), rank)
        @inbounds for n in 1:4
            U[n][:, 1:r0] .= init_cp.U[n][:, 1:r0]
        end
        λ[1:r0] .= init_cp.λ[1:r0]
        if r0 < rank
            resolved_source_norm = source_norm === nothing ? norm(X) :
                                   source_norm
            scale = (resolved_source_norm / sqrt(rank))^(1 / 4)
            @inbounds for n in 1:4
                U[n][:, r0+1:rank] .*= scale / T(0.01)
                _normalize_columns!(view(U[n], :, r0+1:rank))
            end
        end
    else
        resolved_source_norm = source_norm === nothing ? norm(X) :
                               source_norm
        scale = (resolved_source_norm / sqrt(rank))^(1 / 4)
        @inbounds for n in 1:4
            U[n] .*= scale / T(0.01)
            _normalize_columns!(U[n])
        end
    end
    return λ, U
end

"""
    cp_als_warm(X, rank; init=nothing, maxiter=75, tol=1e-5, ...)

Fit a rank-`rank` CP decomposition of a real fourth-order tensor using
alternating least squares. If `init` is supplied, its existing columns are
copied into the new rank and only the added columns are freshly initialized.
The return value is `(cp, history)`, where `cp.λ` and `cp.U` match the layout
used by the earlier notebook-local GCP objects.
"""
function cp_als_warm(X::AbstractArray{T,4}, rank::Integer;
                     init=nothing, maxiter::Integer=75, tol=1e-5,
                     ridge=T(1e-8), check_every::Integer=5,
                     rng=Random.default_rng(), verbose::Bool=false,
                     rank_block_size::Integer=rank,
                     symmetric_source::Bool=false) where {T}
    Xnorm = norm(X)
    Xnorm > zero(T) || error("Cannot decompose a zero tensor.")
    λ, U = _warm_started_factors(
        X, rank; init=init, rng=rng, source_norm=Xnorm)
    history = Float64[]
    unfolding_workspace = symmetric_source ? nothing :
                          similar(X, length(X))
    for it in 1:maxiter
        for n in 1:4
            rest = [k for k in 1:4 if k != n]
            gram = ones(T, rank, rank)
            for k in rest
                gram .*= U[k]' * U[k]
            end
            @inbounds for r in 1:rank
                gram[r, r] += ridge
            end
            unfolded = symmetric_source || n == 1 ?
                         reshape(X, size(X, 1), :) :
                         _mode_unfold!(unfolding_workspace, X, n)
            mttkrp = _cp_mttkrp_blocked(
                unfolded, U, rest, rank_block_size)
            U[n] .= mttkrp / gram
            λ .= _normalize_columns!(U[n])
        end
        if it == 1 || it % check_every == 0 || it == maxiter
            err = _cp_relative_error_from_mttkrp(
                X, λ, U, rank_block_size; symmetric_source)
            push!(history, Float64(err))
            verbose && @info "CP-ALS" iter=it rank=rank relerr=err
            if length(history) >= 2 &&
               abs(history[end-1] - history[end]) <= tol * max(history[end-1], eps())
                break
            end
        end
    end
    cp = CPDecomposition(; λ=copy(λ), U=ntuple(n -> copy(U[n]), 4))
    return cp, history
end

struct CPFastRHSCache{T,PFM,PIM,PFR,PIR,WT}
    rank::Int
    at::Matrix{Complex{T}}
    conj_at::Matrix{Complex{T}}
    b2::Matrix{Complex{T}}
    b3::Matrix{Complex{T}}
    b4::Matrix{Complex{T}}
    p::Matrix{Complex{T}}
    k::Matrix{Complex{T}}
    conv::Matrix{Complex{T}}
    nonlinear::Matrix{Complex{T}}
    u2::Matrix{Complex{T}}
    u3::Matrix{Complex{T}}
    u4::Matrix{Complex{T}}
    wu1t::WT
    fft_modes!::PFM
    ifft_modes!::PIM
    fft_rank!::PFR
    ifft_rank!::PIR
end


function _rank_product2!(dest::AbstractMatrix{Complex{T}},
                         a::AbstractMatrix{Complex{T}},
                         b::AbstractMatrix{Complex{T}}) where {T}
    nt, nr = size(dest)
    @inbounds for r in 1:nr
        @simd for t in 1:nt
            dest[t, r] = a[t, r] * b[t, r]
        end
    end
    return dest
end

function _rank_product3!(dest::AbstractMatrix{Complex{T}},
                         a::AbstractMatrix{Complex{T}},
                         b::AbstractMatrix{Complex{T}},
                         c::AbstractMatrix{Complex{T}}) where {T}
    nt, nr = size(dest)
    @inbounds for r in 1:nr
        @simd for t in 1:nt
            dest[t, r] = a[t, r] * b[t, r] * c[t, r]
        end
    end
    return dest
end

function _rank_filter_time!(dest::AbstractMatrix{Complex{T}},
                            h::AbstractVector{Complex{T}}) where {T}
    nt, nr = size(dest)
    @inbounds for r in 1:nr
        @simd for t in 1:nt
            dest[t, r] *= h[t]
        end
    end
    return dest
end

function CPFastRHSCache(cp, nt::Integer; T=Float64, flags=FFTW.MEASURE)
    cpd = _as_cp(cp)
    nm = size(cpd.U[1], 1)
    rank = length(cpd.λ)
    u1 = Complex{T}.(cpd.U[1])
    u2 = Complex{T}.(cpd.U[2])
    u3 = Complex{T}.(cpd.U[3])
    u4 = Complex{T}.(cpd.U[4])
    λ = Complex{T}.(cpd.λ)
    wu1 = u1 .* reshape(λ, 1, :)

    at = zeros(Complex{T}, nt, nm)
    conj_at = similar(at)
    b2 = zeros(Complex{T}, nt, rank)
    b3 = similar(b2)
    b4 = similar(b2)
    p = similar(b2)
    k = similar(at)
    conv = similar(b2)
    nonlinear = similar(at)

    fft_modes! = plan_fft!(at, 1; flags)
    ifft_modes! = plan_ifft!(nonlinear, 1; flags)
    fft_rank! = plan_fft!(conv, 1; flags)
    ifft_rank! = plan_ifft!(conv, 1; flags)

    return CPFastRHSCache(rank, at, conj_at, b2, b3, b4, p, k, conv,
                          nonlinear, u2, u3, u4, transpose(wu1),
                          fft_modes!, ifft_modes!, fft_rank!, ifft_rank!)
end
