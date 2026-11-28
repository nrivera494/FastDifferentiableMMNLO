# Streaming evaluation of nodal overlaps on a separable Hermite-Gauss grid.
#
# Ported from studies/fast_kernel_10x_20261110/streaming/kernel.jl. For GRIN
# Hermite-Gauss modes the node values factor as H[nx, ix] H[ny, iy], so the
# mode -> node transform is two small gemms. Time is processed in cache-sized
# blocks, so the Nt × nodes array is never formed; the Raman convolution runs
# as an exact recursion along time (the package's circular FFT filter of the
# sampled response, to rounding); and threads take contiguous time chunks.
# One polarization. The VJP uses the full-array nodal evaluator.

"""
Separable Hermite-Gauss transform: node `(iy, ix)` (iy fastest) has HG-mode
value `sign[h] * hermite[ny[h], iy] * hermite[nx[h], ix]`. The node weights
are folded into `hermite` (each node weight is 1), which keeps the node values
bounded in Float32.

When the overlap's modes are another basis of the same GRIN mode groups (for
example LP modes), `rotation` (`nmodes × nhg`) maps HG amplitudes to them:
user mode `l` is `Σ_h rotation[l, h] HG_h`, so `A_hg = A_user * rotation`.
It is block diagonal over the mode groups; `blocks` lists the
`(user_range, hg_range)` pairs. An empty `rotation` means the modes are the
HG modes themselves.
"""
struct HGNodalTransform{T<:AbstractFloat} <: AbstractNodalTransform
    hermite::Matrix{T}
    nx::Vector{Int}
    ny::Vector{Int}
    sign::Vector{T}
    rotation::Matrix{T}
    blocks::Vector{Tuple{UnitRange{Int},UnitRange{Int}}}
end

HGNodalTransform(hermite, nx, ny, sign) =
    HGNodalTransform(hermite, nx, ny, sign, zeros(eltype(hermite), 0, 0),
                     Tuple{UnitRange{Int},UnitRange{Int}}[])

_hg_rotated(X::HGNodalTransform) = !isempty(X.rotation)

function nodal_values(overlap::NodalOverlap{T,<:HGNodalTransform}) where {T}
    X = overlap.transform
    q = size(X.hermite, 2)
    nhg = length(X.nx)
    V = zeros(T, nhg, q * q)
    @inbounds for ix in 1:q, iy in 1:q, m in 1:nhg
        V[m, iy + (ix - 1) * q] = X.sign[m] * X.hermite[X.ny[m], iy] *
                                  X.hermite[X.nx[m], ix]
    end
    return _hg_rotated(X) ? X.rotation * V : V
end

_mmgnlse_converted_overlap(overlap::NodalOverlap{<:AbstractFloat,<:HGNodalTransform},
                           ::Type{T}) where {T} =
    NodalOverlap{T,HGNodalTransform{T}}(
        HGNodalTransform(T.(overlap.transform.hermite), copy(overlap.transform.nx),
                         copy(overlap.transform.ny), T.(overlap.transform.sign),
                         T.(overlap.transform.rotation), copy(overlap.transform.blocks)),
        T.(overlap.weights), overlap.nmodes, overlap.exact, overlap.description)

"""
Rotate the analytic HG nodal overlap `hg` (complete mode groups) to the modes
`fields` sampled on `x, y` (the same GRIN mode groups, `group[l]` the group
order of mode `l`): inner products on the grid, restricted to same-group
blocks and orthonormalized block by block.
"""
function _hg_rotate_nodal(hg::NodalOverlap{T,<:HGNodalTransform}, hg_fields, fields,
                          groups_user, groups_hg, x, y; description) where {T}
    dx, dy = x[2] - x[1], y[2] - y[1]
    nm, nhg = size(fields, 3), size(hg_fields, 3)
    rotation = zeros(Float64, nm, nhg)
    blocks = Tuple{UnitRange{Int},UnitRange{Int}}[]
    for order in unique(groups_user)
        users = findall(==(order), groups_user)
        hgs = findall(==(order), groups_hg)
        users == first(users):last(users) && hgs == first(hgs):last(hgs) ||
            throw(ArgumentError("Mode groups must be contiguous."))
        length(users) <= length(hgs) || throw(ArgumentError(
            "Mode group $order has more modes than its Hermite-Gauss group."))
        block = [sum(view(fields, :, :, l) .* view(hg_fields, :, :, h)) * dx * dy
                 for l in users, h in hgs]
        # Orthonormal rows: the polar factor of the sampled overlaps.
        F = svd(block)
        rotation[users, hgs] .= F.U * F.Vt
        push!(blocks, (first(users):last(users), first(hgs):last(hgs)))
    end
    X = hg.transform
    return NodalOverlap{T,HGNodalTransform{T}}(
        HGNodalTransform(X.hermite, X.nx, X.ny, X.sign, T.(rotation), blocks),
        hg.weights, nm, hg.exact, description)
end

# The HG form of an analytic GRIN Hermite-Gauss quadrature CP: weights
# w(ix, iy) = λ / n^4 factor as u_ix u_iy, and u^(1/4) is folded into the table.
function _hg_nodal_overlap(cp::MMGNLSECPDecomposition, structure; description)
    q = size(structure.hermite, 2)
    weight = _mmgnlse_separable_weights(cp, structure)      # [ix, iy]
    axis = sqrt.(diag(weight))
    all(>(0), axis) && isapprox(weight, axis * transpose(axis); rtol=1e-10) ||
        return nothing
    hermite = Matrix{Float64}(structure.hermite) .* transpose(axis .^ 0.25)
    transform = HGNodalTransform(hermite, copy(structure.nx), copy(structure.ny),
                                 Float64.(structure.sign))
    return NodalOverlap{Float64,HGNodalTransform{Float64}}(
        transform, ones(Float64, q * q), cp.metadata.nmodes, true, description)
end

# -- Recursive Raman filter ------------------------------------------------------
# For h = c_osc exp(-t/τ2) sin(t/τ1) + c_b (2τb - t)/τb² exp(-t/τb) (the Agarwal
# and anisotropic silica responses, summed for one polarization) the sum
# Σ_j dt h(j dt) x[n - j] obeys a four-state linear recursion exactly.

struct _RamanRecursion{T}
    fraction::T
    rho_re::T
    rho_im::T
    c_osc::T      # multiplies Im(s)
    r::T
    c_u::T        # multiplies u = Σ_j r^j x[n - j]
    c_v::T        # multiplies v = Σ_j j r^j x[n - j]
    warmup::Int   # samples after which the state has forgotten its start
end

_raman_recursion_supported(raman) = raman isa Union{NoRaman,AgarwalRaman,AnisotropicRaman}

function _RamanRecursion(::Type{T}, raman, dt::Real) where {T}
    raman isa NoRaman && return _RamanRecursion{T}(0, 0, 0, 0, 0, 0, 0, 0)
    tau1, tau2 = Float64(raman.tau1), Float64(raman.tau2)
    prefactor = (tau1^2 + tau2^2) / (tau1 * tau2^2)
    rho = exp(dt * complex(-1 / tau2, 1 / tau1))
    if raman isa AgarwalRaman
        osc, fb, taub = 1.0, 0.0, tau2
    else
        osc, fb, taub = Float64(raman.fa + raman.fc), Float64(raman.fb), Float64(raman.taub)
    end
    r = exp(-dt / taub)
    slowest = max(tau2, fb == 0 ? tau2 : taub)
    digits = T === Float32 ? 22.0 : 42.0      # e^-22 ≈ 3e-10, e^-42 ≈ 6e-19
    return _RamanRecursion{T}(raman.fraction, real(rho), imag(rho), dt * osc * prefactor,
                              r, dt * fb * 2 / taub, dt * fb * dt / taub^2,
                              ceil(Int, digits * slowest / dt))
end

# -- Streaming evaluator ---------------------------------------------------------

struct _StreamChunk{T}
    modal::Array{T,3}    # 2B × g1 × g1   [time (re, im), ny, nx]
    stage::Array{T,3}    # 2B × q × g1    [time, iy, nx]
    nodal::Array{T,3}    # 2B × q × q     [time, iy, ix]
    back::Array{T,3}     # 2B × g1 × g1
    xt::Matrix{T}        # q² × B node-major intensity and response
    sr::Vector{T}
    si::Vector{T}
    u::Vector{T}
    v::Vector{T}
end

function _StreamChunk(::Type{T}, g1::Int, q::Int, block::Int) where {T}
    return _StreamChunk{T}(zeros(T, 2block, g1, g1), zeros(T, 2block, q, g1),
                           zeros(T, 2block, q, q), zeros(T, 2block, g1, g1),
                           zeros(T, q * q, block), zeros(T, q * q), zeros(T, q * q),
                           zeros(T, q * q), zeros(T, q * q))
end

mutable struct _StreamingNodalEvaluator{T,O,PF,PI} <: _AbstractNonlinearEvaluator
    overlap::O
    hermite::Matrix{T}
    nx::Vector{Int}
    ny::Vector{Int}
    sign::Vector{T}
    block::Int
    raman::_RamanRecursion{T}
    field_t::Matrix{Complex{T}}    # nt × nm (user basis)
    out_t::Matrix{Complex{T}}
    hg_field::Matrix{Complex{T}}   # nt × nhg (aliases field_t without a rotation)
    hg_out::Matrix{Complex{T}}
    fft!::PF
    ifft!::PI
    chunks::Vector{_StreamChunk{T}}
    adjoint::Any                   # streamed-VJP workspace, built on demand
    reference::Any                 # full-array evaluator (reference VJP), built on demand
end

_evaluator_kind(::_StreamingNodalEvaluator) = :nodal_streaming

function _StreamingNodalEvaluator(overlap::NodalOverlap{T,<:HGNodalTransform}, cache,
                                  parameters, nt::Int; block::Int=32,
                                  nchunks::Int=_stream_default_chunks(nt, block)) where {T}
    X = overlap.transform
    g1, q = size(X.hermite)
    nm = overlap.nmodes
    field_t = zeros(Complex{T}, nt, nm)
    out_t = similar(field_t)
    hg_field = _hg_rotated(X) ? zeros(Complex{T}, nt, length(X.nx)) : field_t
    hg_out = _hg_rotated(X) ? similar(hg_field) : out_t
    dt = parameters.domain.time_grid.dt
    return _StreamingNodalEvaluator(
        overlap, X.hermite, X.nx, X.ny, X.sign, block,
        _RamanRecursion(T, parameters.raman, dt), field_t, out_t, hg_field, hg_out,
        plan_fft!(field_t, 1), plan_ifft!(out_t, 1),
        [_StreamChunk(T, g1, q, block) for _ in 1:nchunks], nothing, nothing)
end

_stream_default_chunks(nt::Int, block::Int) =
    max(1, min(Threads.nthreads(), nt ÷ (8block)))

# The recursion assumes the response has decayed within the time window.
function _stream_eligible(overlap, parameters, np::Int)
    overlap isa NodalOverlap{<:Any,<:HGNodalTransform} || return false
    np == 1 || return false
    raman = parameters.raman
    _raman_recursion_supported(raman) || return false
    raman isa NoRaman && return true
    window = parameters.domain.time_grid.nt * parameters.domain.time_grid.dt
    slowest = raman isa AgarwalRaman ? raman.tau2 : max(raman.tau2, raman.taub)
    return window > 40 * slowest
end

# modes -> nodes for `len` samples starting at row `first` (rows wrap around Nt).
function _stream_project!(evaluator::_StreamingNodalEvaluator{T}, chunk::_StreamChunk{T},
                          first::Int, len::Int, source=evaluator.hg_field) where {T}
    at, modal, stage = source, chunk.modal, chunk.stage
    nt = size(at, 1)
    rows = 2len
    @inbounds for mode in eachindex(evaluator.nx)
        i, j, s = evaluator.nx[mode], evaluator.ny[mode], evaluator.sign[mode]
        if first >= 1 && first + len - 1 <= nt
            @simd for tau in 1:len
                value = at[first + tau - 1, mode]
                modal[2tau - 1, j, i] = s * real(value)
                modal[2tau, j, i] = s * imag(value)
            end
        else
            for tau in 1:len
                value = at[mod1(first + tau - 1, nt), mode]
                modal[2tau - 1, j, i] = s * real(value)
                modal[2tau, j, i] = s * imag(value)
            end
        end
    end
    hermite = evaluator.hermite
    g1, q = size(hermite)
    @inbounds for i in 1:g1
        orders = g1 - i + 1
        BLAS.gemm!('N', 'N', one(T), view(modal, 1:rows, 1:orders, i),
                   view(hermite, 1:orders, :), zero(T), view(stage, 1:rows, :, i))
    end
    if rows == size(stage, 1)
        BLAS.gemm!('N', 'N', one(T), reshape(stage, rows * q, g1), hermite,
                   zero(T), reshape(chunk.nodal, rows * q, q))
    else   # partial block: contract slice by slice to keep strides valid
        @inbounds for iy in 1:q
            BLAS.gemm!('N', 'N', one(T), view(stage, 1:rows, iy, :), hermite,
                       zero(T), view(chunk.nodal, 1:rows, iy, :))
        end
    end
    return chunk.nodal
end

function _stream_backproject!(evaluator::_StreamingNodalEvaluator{T},
                              chunk::_StreamChunk{T}, first::Int, len::Int) where {T}
    stage, back, out = chunk.stage, chunk.back, evaluator.hg_out
    hermite = evaluator.hermite
    g1, q = size(hermite)
    rows = 2len
    if rows == size(stage, 1)
        BLAS.gemm!('N', 'T', one(T), reshape(chunk.nodal, rows * q, q), hermite,
                   zero(T), reshape(stage, rows * q, g1))
    else
        @inbounds for iy in 1:q
            BLAS.gemm!('N', 'T', one(T), view(chunk.nodal, 1:rows, iy, :), hermite,
                       zero(T), view(stage, 1:rows, iy, :))
        end
    end
    @inbounds for i in 1:g1
        orders = g1 - i + 1
        BLAS.gemm!('N', 'T', one(T), view(stage, 1:rows, :, i),
                   view(hermite, 1:orders, :), zero(T), view(back, 1:rows, 1:orders, i))
    end
    @inbounds for mode in eachindex(evaluator.nx)
        i, j, s = evaluator.nx[mode], evaluator.ny[mode], evaluator.sign[mode]
        @simd for tau in 1:len
            out[first + tau - 1, mode] = s * complex(back[2tau - 1, j, i], back[2tau, j, i])
        end
    end
    return out
end

# Local response (1 - f)|E|²E + f (h ⊛ |E|²) E at the nodes. The intensity is
# copied node-major so the recursion runs over time in the outer loop and
# vectorizes across nodes. `write=false` only advances the Raman state.
function _stream_response!(evaluator::_StreamingNodalEvaluator{T}, chunk::_StreamChunk{T},
                           len::Int, write::Bool) where {T}
    q2 = size(chunk.xt, 1)
    nodal = reshape(chunk.nodal, size(chunk.nodal, 1), q2)
    rec = evaluator.raman
    f = rec.fraction
    if iszero(f)
        write || return nodal
        @inbounds for c in 1:q2
            @simd for tau in 1:len
                re = nodal[2tau - 1, c]; im = nodal[2tau, c]
                s = re * re + im * im
                nodal[2tau - 1, c] = s * re; nodal[2tau, c] = s * im
            end
        end
        return nodal
    end
    xt, sr, si, u, v = chunk.xt, chunk.sr, chunk.si, chunk.u, chunk.v
    @inbounds for c in 1:q2
        @simd for tau in 1:len
            re = nodal[2tau - 1, c]; im = nodal[2tau, c]
            xt[c, tau] = re * re + im * im
        end
    end
    inst = one(T) - f
    rr, ri, r = rec.rho_re, rec.rho_im, rec.r
    co, cu, cv = f * rec.c_osc, f * rec.c_u, f * rec.c_v
    @inbounds for tau in 1:len
        @simd ivdep for c in 1:q2
            x = xt[c, tau]
            s_re = rr * sr[c] - ri * si[c] + x
            s_im = ri * sr[c] + rr * si[c]
            v_new = r * (v[c] + u[c])
            u_new = r * u[c] + x
            sr[c] = s_re; si[c] = s_im; v[c] = v_new; u[c] = u_new
            xt[c, tau] = inst * x + co * s_im + cu * u_new - cv * v_new
        end
    end
    write || return nodal
    @inbounds for c in 1:q2
        @simd for tau in 1:len
            s = xt[c, tau]
            nodal[2tau - 1, c] *= s; nodal[2tau, c] *= s
        end
    end
    return nodal
end

function _stream_chunk!(evaluator::_StreamingNodalEvaluator, chunk::_StreamChunk,
                        lo::Int, hi::Int)
    fill!(chunk.sr, 0); fill!(chunk.si, 0); fill!(chunk.u, 0); fill!(chunk.v, 0)
    block = evaluator.block
    if !iszero(evaluator.raman.fraction)    # warm the Raman state before `lo`
        first = lo - evaluator.raman.warmup
        while first < lo
            len = min(block, lo - first)
            _stream_project!(evaluator, chunk, first, len)
            _stream_response!(evaluator, chunk, len, false)
            first += len
        end
    end
    first = lo
    while first <= hi
        len = min(block, hi - first + 1)
        _stream_project!(evaluator, chunk, first, len)
        _stream_response!(evaluator, chunk, len, true)
        _stream_backproject!(evaluator, chunk, first, len)
        first += len
    end
    return nothing
end

# A_hg = A_user * rotation and out_user = out_hg * rotationᵀ, block by block.
function _hg_rotate_in!(evaluator::_StreamingNodalEvaluator{T}) where {T}
    X = evaluator.overlap.transform
    for (users, hgs) in X.blocks
        mul!(reinterpret(T, view(evaluator.hg_field, :, hgs)),
             reinterpret(T, view(evaluator.field_t, :, users)),
             view(X.rotation, users, hgs))
    end
    return evaluator.hg_field
end

function _hg_rotate_out!(evaluator::_StreamingNodalEvaluator{T}) where {T}
    X = evaluator.overlap.transform
    for (users, hgs) in X.blocks
        mul!(reinterpret(T, view(evaluator.out_t, :, users)),
             reinterpret(T, view(evaluator.hg_out, :, hgs)),
             transpose(view(X.rotation, users, hgs)))
    end
    return evaluator.out_t
end

# Time-domain cubic term of evaluator.field_t into evaluator.out_t.
function _stream_cubic!(evaluator::_StreamingNodalEvaluator)
    rotated = _hg_rotated(evaluator.overlap.transform)
    rotated && _hg_rotate_in!(evaluator)
    nt = size(evaluator.field_t, 1)
    nchunks = length(evaluator.chunks)
    if nchunks == 1
        _stream_chunk!(evaluator, evaluator.chunks[1], 1, nt)
    else
        # Small gemms inside threaded chunks: keep BLAS single-threaded.
        blas_threads = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            bounds = round.(Int, range(0, nt; length=nchunks + 1))
            Threads.@threads :static for n in 1:nchunks
                _stream_chunk!(evaluator, evaluator.chunks[n], bounds[n] + 1, bounds[n + 1])
            end
        finally
            BLAS.set_num_threads(blas_threads)
        end
    end
    rotated && _hg_rotate_out!(evaluator)
    return evaluator.out_t
end

function _evaluate_nonlinear!(out, field_w, evaluator::_StreamingNodalEvaluator,
                              parameters, cache)
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    nt, nm = size(evaluator.field_t)
    evaluator.field_t .= reshape(field_w, nt, nm)
    evaluator.fft! * evaluator.field_t
    _stream_cubic!(evaluator)
    evaluator.ifft! * evaluator.out_t
    out .= cache.nonlinear_prefactor .* reshape(evaluator.out_t, nt, nm, 1)
    return out
end

# Full-array reference VJP (the dense nodal evaluator); used by tests.
function _stream_reference_vjp!(out, field_w, cotangent_w,
                                evaluator::_StreamingNodalEvaluator, parameters, cache)
    if evaluator.reference === nothing
        evaluator.reference = _NodalEvaluator(
            NodalOverlap(nodal_values(evaluator.overlap), evaluator.overlap.weights;
                         exact=evaluator.overlap.exact),
            cache, size(evaluator.field_t, 1), 1)
    end
    return _evaluate_nonlinear_vjp!(out, field_w, cotangent_w, evaluator.reference,
                                    parameters, cache)
end

# -- Streamed VJP ------------------------------------------------------------------
# For the local response P = G E, G = (1 - f)|E|² + f h ⊛ |E|², the cotangent is
# Ē = G Λ + b E with a = 2Re(conj(Λ) E) and b = (1 - f) a + f hᵀ ⊛ a. Pass 1
# streams E and Λ through the sum-factorized projections and the causal Raman
# recursion, storing G and a node-major; pass 2 runs the same recursion backward
# in time over a (the transpose of a causal filter is the causal filter of the
# time-reversed sequence), forms Ē and back-projects it. Chunks warm their
# recursion state from before (pass 1) or after (pass 2) their range.

mutable struct _StreamAdjoint{T}
    a::Matrix{T}                  # q² × nt
    G::Matrix{T}
    b::Matrix{T}
    lam_user::Matrix{Complex{T}}  # nt × nm
    lam_hg::Matrix{Complex{T}}    # nt × nhg (aliases lam_user without a rotation)
    chunks::Vector{_StreamChunk{T}}
end

function _stream_adjoint_workspace!(evaluator::_StreamingNodalEvaluator{T}) where {T}
    evaluator.adjoint === nothing || return evaluator.adjoint
    nt = size(evaluator.field_t, 1)
    g1, q = size(evaluator.hermite)
    lam_user = similar(evaluator.field_t)
    lam_hg = _hg_rotated(evaluator.overlap.transform) ? similar(evaluator.hg_field) : lam_user
    workspace = _StreamAdjoint{T}(zeros(T, q * q, nt), zeros(T, q * q, nt), zeros(T, q * q, nt),
        lam_user, lam_hg, [_StreamChunk(T, g1, q, evaluator.block) for _ in evaluator.chunks])
    evaluator.adjoint = workspace
    return workspace
end

# One recursion step for every node with inputs x(c); returns nothing, writes
# the filtered value Σ_j dt h_j x[n - j] into y(c).
@inline function _stream_recursion_step!(y, x, chunk::_StreamChunk{T}, rec) where {T}
    sr, si, u, v = chunk.sr, chunk.si, chunk.u, chunk.v
    rr, ri, r = rec.rho_re, rec.rho_im, rec.r
    co, cu, cv = rec.c_osc, rec.c_u, rec.c_v
    @inbounds @simd ivdep for c in eachindex(sr)
        xc = x[c]
        s_re = rr * sr[c] - ri * si[c] + xc
        s_im = ri * sr[c] + rr * si[c]
        v_new = r * (v[c] + u[c])
        u_new = r * u[c] + xc
        sr[c] = s_re; si[c] = s_im; v[c] = v_new; u[c] = u_new
        y[c] = co * s_im + cu * u_new - cv * v_new
    end
    return y
end

_stream_reset!(chunk) = (fill!(chunk.sr, 0); fill!(chunk.si, 0); fill!(chunk.u, 0);
                         fill!(chunk.v, 0); chunk)

function _stream_adjoint_pass1!(evaluator::_StreamingNodalEvaluator{T}, ad, chunk, lchunk,
                                lo, hi) where {T}
    rec = evaluator.raman
    f = rec.fraction
    q2 = size(chunk.xt, 1)
    block = evaluator.block
    _stream_reset!(chunk)
    if !iszero(f)                      # warm the causal state before `lo`
        first = lo - rec.warmup
        while first < lo
            len = min(block, lo - first)
            _stream_project!(evaluator, chunk, first, len)
            _stream_response!(evaluator, chunk, len, false)
            first += len
        end
    end
    s = view(chunk.xt, :, 1)
    h = view(chunk.xt, :, 2)
    first = lo
    while first <= hi
        len = min(block, hi - first + 1)
        _stream_project!(evaluator, chunk, first, len)
        _stream_project!(evaluator, lchunk, first, len, ad.lam_hg)
        E = reshape(chunk.nodal, size(chunk.nodal, 1), q2)
        L = reshape(lchunk.nodal, size(lchunk.nodal, 1), q2)
        for tau in 1:len
            t = first + tau - 1
            @inbounds @simd for c in 1:q2
                re, im = E[2tau - 1, c], E[2tau, c]
                s[c] = re * re + im * im
                ad.a[c, t] = 2 * (L[2tau - 1, c] * re + L[2tau, c] * im)
            end
            if iszero(f)
                @inbounds @simd for c in 1:q2
                    ad.G[c, t] = s[c]
                end
            else
                _stream_recursion_step!(h, s, chunk, rec)
                @inbounds @simd for c in 1:q2
                    ad.G[c, t] = (1 - f) * s[c] + f * h[c]
                end
            end
        end
        first += len
    end
    return nothing
end

function _stream_adjoint_pass2!(evaluator::_StreamingNodalEvaluator{T}, ad, chunk, lchunk,
                                lo, hi) where {T}
    rec = evaluator.raman
    f = rec.fraction
    nt = size(ad.a, 2)
    q2 = size(chunk.xt, 1)
    h = view(chunk.xt, :, 2)
    if iszero(f)
        @views ad.b[:, lo:hi] .= ad.a[:, lo:hi]
    else
        _stream_reset!(chunk)
        for t in (hi + rec.warmup):-1:(hi + 1)     # warm the anti-causal state after `hi`
            _stream_recursion_step!(h, view(ad.a, :, mod1(t, nt)), chunk, rec)
        end
        for t in hi:-1:lo
            _stream_recursion_step!(h, view(ad.a, :, t), chunk, rec)
            @inbounds @simd for c in 1:q2
                ad.b[c, t] = (1 - f) * ad.a[c, t] + f * h[c]
            end
        end
    end
    block = evaluator.block
    first = lo
    while first <= hi
        len = min(block, hi - first + 1)
        _stream_project!(evaluator, chunk, first, len)
        _stream_project!(evaluator, lchunk, first, len, ad.lam_hg)
        E = reshape(chunk.nodal, size(chunk.nodal, 1), q2)
        L = reshape(lchunk.nodal, size(lchunk.nodal, 1), q2)
        for tau in 1:len
            t = first + tau - 1
            @inbounds @simd for c in 1:q2
                G, b = ad.G[c, t], ad.b[c, t]
                E[2tau - 1, c] = G * L[2tau - 1, c] + b * E[2tau - 1, c]
                E[2tau, c] = G * L[2tau, c] + b * E[2tau, c]
            end
        end
        _stream_backproject!(evaluator, chunk, first, len)
        first += len
    end
    return nothing
end

function _stream_threaded(f, evaluator, nt)
    nchunks = length(evaluator.chunks)
    bounds = round.(Int, range(0, nt; length=nchunks + 1))
    if nchunks == 1
        f(1, 1, nt)
        return nothing
    end
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        Threads.@threads :static for n in 1:nchunks
            f(n, bounds[n] + 1, bounds[n + 1])
        end
    finally
        BLAS.set_num_threads(blas_threads)
    end
    return nothing
end

function _evaluate_nonlinear_vjp!(out, field_w, cotangent_w,
                                  evaluator::_StreamingNodalEvaluator{T}, parameters,
                                  cache) where {T}
    if !cache.nonlinear_active
        fill!(out, zero(eltype(out)))
        return out
    end
    ad = _stream_adjoint_workspace!(evaluator)
    nt, nm = size(evaluator.field_t)
    X = evaluator.overlap.transform
    rotated = _hg_rotated(X)
    evaluator.field_t .= reshape(field_w, nt, nm)
    evaluator.fft! * evaluator.field_t
    rotated && _hg_rotate_in!(evaluator)
    # Cotangent of the time-domain cubic term, in the HG basis (Λ_hg = Λ R).
    ad.lam_user .= conj.(reshape(cache.nonlinear_prefactor, nt, 1)) .*
                   reshape(cotangent_w, nt, nm)
    evaluator.fft! * ad.lam_user
    if rotated
        for (users, hgs) in X.blocks
            mul!(reinterpret(T, view(ad.lam_hg, :, hgs)),
                 reinterpret(T, view(ad.lam_user, :, users)), view(X.rotation, users, hgs))
        end
    end
    _stream_threaded(evaluator, nt) do n, lo, hi
        _stream_adjoint_pass1!(evaluator, ad, evaluator.chunks[n], ad.chunks[n], lo, hi)
    end
    _stream_threaded(evaluator, nt) do n, lo, hi
        _stream_adjoint_pass2!(evaluator, ad, evaluator.chunks[n], ad.chunks[n], lo, hi)
    end
    rotated && _hg_rotate_out!(evaluator)
    evaluator.ifft! * evaluator.out_t
    out .= reshape(evaluator.out_t, nt, nm, 1)
    return out
end
