# CPU kernels for the scalar CP nonlinear term
#
#     N(A)_m = sum_r λ_r U1[m,r] B2[r] B3[r] conj(B4[r])   (plus the Raman term)
#
# used by the RK4IP fast path (`_mmgnlse_scalar_cp_nonlinear!`) and the CPU
# macrobend path. One polarization and a spatial-layout CP are assumed.
#
# :general    `CPFastRHSCache`: three complex projections and a complex
#             back-projection (one more for Raman). Valid for every CP. This is
#             the original path, unchanged.
# :symmetric  exactly tied real CP (`cp_is_symmetric`): one projection
#             b = A_t U done as a real gemm on the (2Nt x nm) reinterpreted
#             field, Kerr and Raman combined at the nodes,
#                 p = b .* ((1 - f)|b|^2 + f (h_R ⊛ |b|^2)),
#             with the Raman convolution of the real |b|^2 done by rfft/brfft,
#             and one real-gemm back-projection with (λ .* U)'.
# :separable  the :symmetric algebra for the analytic GRIN Hermite-Gauss
#             quadrature CP (`grin_hg_overlap_quadrature_cp`, possibly with
#             per-mode signs). Its columns are H[nx, x_i] H[ny, y_j] / n_c on a
#             tensor Gauss-Hermite grid, so the projection is two small gemms
#             (contract ny, then nx) and the back-projection is the transpose.
#             The column norms cancel exactly: with V = n U and w = λ / n^4,
#             λ U b |b|^2 = w V β |β|^2 for β = A V.
#
# `:auto` (the default) picks the most specific kernel the CP admits. Every
# kernel evaluates the same tensor contraction; the fast kernels agree with
# :general to rounding.

const _MMGNLSE_SCALAR_CP_KERNEL_CHOICES = (:auto, :general, :symmetric, :separable)
const _MMGNLSE_SCALAR_CP_KERNEL = Base.ScopedValues.ScopedValue(:auto)

function _mmgnlse_validate_scalar_cp_kernel(kernel::Symbol)
    kernel in _MMGNLSE_SCALAR_CP_KERNEL_CHOICES || throw(ArgumentError(
        "The scalar CP kernel must be one of " *
        "$(_MMGNLSE_SCALAR_CP_KERNEL_CHOICES); got $(repr(kernel))."))
    return kernel
end

"""
    _mmgnlse_with_scalar_cp_kernel(f, kernel)

Internal test and timing hook. Evaluate `f()` with every CPU scalar CP
workspace built inside it (RK4IP fast path and CPU macrobend path) using
`kernel`: `:general` forces the original three-projection path, `:symmetric`
the one-projection path for a tied real CP, `:separable` the sum-factorized
path for the analytic GRIN Hermite-Gauss CP, and `:auto` restores the default
selection. Forcing a kernel the CP does not admit throws an `ArgumentError`.
"""
function _mmgnlse_with_scalar_cp_kernel(f, kernel::Symbol)
    _mmgnlse_validate_scalar_cp_kernel(kernel)
    return Base.ScopedValues.with(f, _MMGNLSE_SCALAR_CP_KERNEL => kernel)
end

_mmgnlse_requested_scalar_cp_kernel() = _MMGNLSE_SCALAR_CP_KERNEL[]

"""
Internal. Return `(kind, structure)` for the CPU scalar CP kernel that
`requested` selects for `cp`; `structure` is the Hermite-Gauss factorization
for `kind == :separable` and `nothing` otherwise.
"""
function _mmgnlse_select_scalar_cp_kernel(
    cp::MMGNLSECPDecomposition,
    requested::Symbol=_mmgnlse_requested_scalar_cp_kernel(),
)
    _mmgnlse_validate_scalar_cp_kernel(requested)
    requested === :general && return :general, nothing
    eligible = cp.metadata.layout === :spatial && !cp_iszero(cp) &&
               cp_is_symmetric(cp)
    if !eligible
        requested === :auto && return :general, nothing
        throw(ArgumentError(
            "The $(repr(requested)) scalar CP kernel requires a nonzero " *
            "spatial CP with real weights and four identical real factors."))
    end
    requested === :symmetric && return :symmetric, nothing
    structure = _grin_hg_quadrature_structure(cp)
    if structure === nothing
        requested === :separable && throw(ArgumentError(
            "The :separable scalar CP kernel requires the analytic GRIN " *
            "Hermite-Gauss quadrature CP (grin_hg_overlap_quadrature_cp or " *
            "overlap_representation=:analytic_quadrature_cp)."))
        return :symmetric, nothing
    end
    return :separable, structure
end

"""Internal. Kernel kind (`:general`, `:symmetric`, `:separable`) of a CP or workspace."""
_mmgnlse_scalar_cp_kernel_kind(cp::MMGNLSECPDecomposition;
                               kernel::Symbol=_mmgnlse_requested_scalar_cp_kernel()) =
    first(_mmgnlse_select_scalar_cp_kernel(cp, kernel))

# ---------------------------------------------------------------------------
# Shared pieces

@inline _mmgnlse_apply_plan!(::Nothing, x) = x
@inline function _mmgnlse_apply_plan!(plan, x)
    plan * x
    return x
end

function _mmgnlse_mode_fft_plans(at::Matrix{ComplexF64})
    size(at, 1) == 1 && return nothing, nothing
    return plan_fft!(at, 1; flags=FFTW.MEASURE),
           plan_ifft!(at, 1; flags=FFTW.MEASURE)
end

# C = A * B for complex A and real B, as one real gemm on the reinterpreted
# (2m x k) array, so the real factor is never converted to complex.
function _mmgnlse_complex_real_gemm!(
    C::Matrix{ComplexF64}, A::Matrix{ComplexF64}, B::Matrix{Float64},
)
    BLAS.gemm!('N', 'N', 1.0, reinterpret(Float64, A), B,
               0.0, reinterpret(Float64, C))
    return C
end

# The elementwise passes below are serial: threading them (Julia threads
# beside BLAS/FFTW threads) measured neutral to slower on a 4+6-core Mac.
function _mmgnlse_apply_prefactor!(out, nonlinear::Matrix{ComplexF64}, prefactor)
    nt, nm = size(nonlinear)
    @inbounds for mode in 1:nm
        @simd for time in 1:nt
            out[time, mode] = prefactor[time] * nonlinear[time, mode]
        end
    end
    return out
end

"""
Real-input Raman filter `I -> h_R ⊛ I` down each column (time series) of the
`Nt x K` matrix `intensity`, equal to the general path's `fft(h .* ifft(I))`
for a real `I` and a Hermitian `h = ha + hb`. `half = conj(h[1:Nt÷2+1]) / Nt`
absorbs the normalization of the unnormalized inverse transform. It is built
on first use and rebuilt if the solver cache's Raman kernels change.
"""
struct _MMGNLSERealRamanFilter{PF,PB}
    ha::Vector{ComplexF64}
    hb::Vector{ComplexF64}
    half::Vector{ComplexF64}
    intensity::Matrix{Float64}
    spectrum::Matrix{ComplexF64}
    forward::PF
    backward::PB
end

function _MMGNLSERealRamanFilter(raman, nt::Int, columns::Int)
    combined = raman.ha .+ raman.hb
    length(combined) == nt || throw(DimensionMismatch(
        "The Raman kernel has $(length(combined)) samples; the time grid has $nt."))
    half = conj.(combined[1:nt÷2+1]) ./ nt
    intensity = zeros(Float64, nt, columns)
    spectrum = zeros(ComplexF64, nt ÷ 2 + 1, columns)
    forward = plan_rfft(intensity, 1; flags=FFTW.MEASURE)
    backward = plan_brfft(spectrum, nt, 1; flags=FFTW.MEASURE)
    return _MMGNLSERealRamanFilter(raman.ha, raman.hb, half, intensity,
                                   spectrum, forward, backward)
end

function _mmgnlse_cached_raman_filter!(slot::Base.RefValue{Any}, raman,
                                       nt::Int, columns::Int)
    filter = slot[]
    if filter === nothing || filter.ha !== raman.ha || filter.hb !== raman.hb
        filter = _MMGNLSERealRamanFilter(raman, nt, columns)
        slot[] = filter
    end
    return filter
end

function _mmgnlse_apply_raman_filter!(filter::_MMGNLSERealRamanFilter)
    spectrum, half = filter.spectrum, filter.half
    mul!(spectrum, filter.forward, filter.intensity)
    @inbounds for column in axes(spectrum, 2)
        @simd for k in axes(spectrum, 1)
            spectrum[k, column] *= half[k]
        end
    end
    mul!(filter.intensity, filter.backward, spectrum)
    return filter.intensity
end

# ---------------------------------------------------------------------------
# :symmetric — dense tied real CP

struct MMGNLSESymmetricCPKernel{PF,PI}
    factor::Matrix{Float64}      # nm x K, the common real factor U
    weighted::Matrix{Float64}    # K x nm, λ_c U[m, c]
    at::Matrix{ComplexF64}       # nt x nm, time-domain field / nonlinear term
    nodal::Matrix{ComplexF64}    # nt x K, b = A_t U, then the node values
    cw_field::Matrix{Float64}    # nm x 2 [re im] (CW only)
    cw_nodal::Matrix{Float64}    # K x 2 [re im] (CW only)
    fft_modes!::PF
    ifft_modes!::PI
    raman::Base.RefValue{Any}    # lazily built _MMGNLSERealRamanFilter
end

function MMGNLSESymmetricCPKernel(cp::MMGNLSECPDecomposition, nt::Int, nm::Int)
    cp.metadata.nmodes == nm || throw(DimensionMismatch(
        "The field has $nm modes; the CP has $(cp.metadata.nmodes)."))
    factor = Matrix{Float64}(real.(cp.U[1]))
    weights = Vector{Float64}(real.(cp.λ))
    rank = length(weights)
    weighted = Matrix(transpose(factor .* reshape(weights, 1, :)))
    at = zeros(ComplexF64, nt, nm)
    nodal = zeros(ComplexF64, nt, rank)
    cw = nt == 1
    fft_modes!, ifft_modes! = _mmgnlse_mode_fft_plans(at)
    return MMGNLSESymmetricCPKernel(
        factor, weighted, at, nodal,
        zeros(Float64, cw ? nm : 0, 2), zeros(Float64, cw ? rank : 0, 2),
        fft_modes!, ifft_modes!, Ref{Any}(nothing))
end

function _mmgnlse_symmetric_kerr!(nodal::Matrix{ComplexF64})
    @inbounds @simd for index in eachindex(nodal)
        value = nodal[index]
        nodal[index] = abs2(value) * value
    end
    return nodal
end

function _mmgnlse_symmetric_kerr_raman!(nodal::Matrix{ComplexF64},
                                        filter::_MMGNLSERealRamanFilter,
                                        fraction::Float64)
    intensity = filter.intensity
    @inbounds @simd for index in eachindex(nodal)
        intensity[index] = abs2(nodal[index])
    end
    _mmgnlse_apply_raman_filter!(filter)
    instantaneous = 1 - fraction
    @inbounds @simd for index in eachindex(nodal)
        value = nodal[index]
        nodal[index] = value * (instantaneous * abs2(value) +
                                fraction * intensity[index])
    end
    return nodal
end

# One time sample (CW, no Raman): a gemm with two rows is inefficient, so the
# real and imaginary parts are split and both contractions are contiguous dot
# products, b[c] = Σ_m a[m] U[m, c] and out[m] = Σ_c p[c] (λ_c U[m, c]).
function _mmgnlse_symmetric_cw!(out, field_w, prefactor,
                                kernel::MMGNLSESymmetricCPKernel)
    factor, weighted = kernel.factor, kernel.weighted
    field, nodal = kernel.cw_field, kernel.cw_nodal
    nm, rank = size(factor)
    @inbounds for mode in 1:nm
        value = field_w[1, mode]
        field[mode, 1] = real(value)
        field[mode, 2] = imag(value)
    end
    @inbounds for column in 1:rank
        re = 0.0
        im = 0.0
        @simd for mode in 1:nm
            u = factor[mode, column]
            re = muladd(field[mode, 1], u, re)
            im = muladd(field[mode, 2], u, im)
        end
        scale = re * re + im * im
        nodal[column, 1] = scale * re
        nodal[column, 2] = scale * im
    end
    @inbounds for mode in 1:nm
        re = 0.0
        im = 0.0
        @simd for column in 1:rank
            w = weighted[column, mode]
            re = muladd(nodal[column, 1], w, re)
            im = muladd(nodal[column, 2], w, im)
        end
        out[1, mode] = prefactor * complex(re, im)
    end
    return out
end

function _mmgnlse_scalar_cp_kernel!(out, field_w, solver_cache,
                                    kernel::MMGNLSESymmetricCPKernel)
    fraction = Float64(solver_cache.raman.fraction)
    if size(kernel.at, 1) == 1 && iszero(fraction)
        return _mmgnlse_symmetric_cw!(
            out, field_w, solver_cache.nonlinear_prefactor[1], kernel)
    end
    at = kernel.at
    copyto!(at, field_w)
    _mmgnlse_apply_plan!(kernel.fft_modes!, at)
    _mmgnlse_complex_real_gemm!(kernel.nodal, at, kernel.factor)
    if iszero(fraction)
        _mmgnlse_symmetric_kerr!(kernel.nodal)
    else
        filter = _mmgnlse_cached_raman_filter!(
            kernel.raman, solver_cache.raman, size(kernel.nodal)...)
        _mmgnlse_symmetric_kerr_raman!(kernel.nodal, filter, fraction)
    end
    _mmgnlse_complex_real_gemm!(at, kernel.nodal, kernel.weighted)
    _mmgnlse_apply_plan!(kernel.ifft_modes!, at)
    return _mmgnlse_apply_prefactor!(out, at, solver_cache.nonlinear_prefactor)
end

# ---------------------------------------------------------------------------
# :separable — analytic GRIN Hermite-Gauss quadrature CP
#
# The field at node (x_ix, y_iy) is b = Σ_{nx,ny} s A[nx,ny] H[nx,ix] H[ny,iy]
# with H the one-dimensional table (rows: orders 0..g, columns: the Q nodes).
# Every array below is real: r = 1:2Nt interleaves the real and imaginary part
# of each time sample, which is exactly a complex array reinterpreted.
#
# Pulsed (Nt > 1), time-major layouts:
#   modal  (2Nt, G1, G1)  [r, ny, nx]  mode amplitudes, zero outside the basis
#   stage  (2Nt, Q, G1)   [r, iy, nx]  after contracting ny (one gemm per nx,
#                                       over the triangle ny <= g - nx)
#   nodal  (2Nt, Q, Q)    [r, iy, ix]  after contracting nx (one gemm); as a
#                                       complex (Nt, Q^2) array its columns are
#                                       time series, so the Raman rfft is
#                                       contiguous
#   back   (2Nt, G1, G1)  [r, ny, nx]  back-projected modal values
# CW (Nt = 1), node-major layouts that make all four contractions one gemm:
#   modal (G1, 2, G1) [nx, r, ny], stage (G1, 2, Q) [nx, r, iy],
#   nodal (Q, 2, Q) [ix, r, iy], back (G1, 2, G1) [nx, r, ny].

struct MMGNLSESeparableCPKernel{PF,PI}
    hermite::Matrix{Float64}       # G1 x Q
    nx::Vector{Int}                # 1-based x order of each mode
    ny::Vector{Int}                # 1-based y order of each mode
    sign::Vector{Float64}          # per-mode sign of the factor rows
    weight::Vector{Float64}        # λ_c / n_c^4 per nodal column (iy fastest)
    at::Matrix{ComplexF64}         # nt x nm
    modal::Array{Float64,3}
    stage::Array{Float64,3}
    nodal::Array{Float64,3}
    back::Array{Float64,3}
    stage_rows::Matrix{Float64}    # stage as (2Nt Q) x G1
    nodal_rows::Matrix{Float64}    # nodal as (2Nt Q) x Q
    nodal_columns::Matrix{Float64} # nodal as 2Nt x Q^2
    fft_modes!::PF
    ifft_modes!::PI
    raman::Base.RefValue{Any}
end

struct MMGNLSESeparableCWCPKernel
    hermite::Matrix{Float64}
    nx::Vector{Int}
    ny::Vector{Int}
    sign::Vector{Float64}
    weight::Matrix{Float64}        # Q x Q [ix, iy]
    modal::Array{Float64,3}
    stage::Array{Float64,3}
    nodal::Array{Float64,3}
    back::Array{Float64,3}
    modal_rows::Matrix{Float64}    # modal as (2 G1) x G1
    stage_rows::Matrix{Float64}    # stage as (2 G1) x Q
    stage_columns::Matrix{Float64} # stage as G1 x 2Q
    nodal_columns::Matrix{Float64} # nodal as Q x 2Q
    back_rows::Matrix{Float64}     # back as (2 G1) x G1
end

const _MMGNLSESeparableKernels =
    Union{MMGNLSESeparableCPKernel,MMGNLSESeparableCWCPKernel}

# Node weights w_c = λ_c / n_c^4 as a Q x Q matrix [ix, iy]
# (CP column c = (iy - 1) Q + ix).
function _mmgnlse_separable_weights(cp::MMGNLSECPDecomposition, structure)
    q = size(structure.hermite, 2)
    q^2 == cp_rank(cp) || throw(DimensionMismatch(
        "The Hermite-Gauss structure does not match the CP rank."))
    return reshape(Float64.(real.(cp.λ)) ./ structure.column_norm .^ 4, q, q)
end

function MMGNLSESeparableCPKernel(cp::MMGNLSECPDecomposition, structure,
                                  nt::Int, nm::Int)
    cp.metadata.nmodes == nm || throw(DimensionMismatch(
        "The field has $nm modes; the CP has $(cp.metadata.nmodes)."))
    nt > 1 || throw(ArgumentError("Use MMGNLSESeparableCWCPKernel for Nt = 1."))
    weight = _mmgnlse_separable_weights(cp, structure)
    hermite = Matrix{Float64}(structure.hermite)
    g1, q = size(hermite)
    at = zeros(ComplexF64, nt, nm)
    modal = zeros(Float64, 2nt, g1, g1)
    stage = zeros(Float64, 2nt, q, g1)
    nodal = zeros(Float64, 2nt, q, q)
    back = zeros(Float64, 2nt, g1, g1)
    fft_modes!, ifft_modes! = _mmgnlse_mode_fft_plans(at)
    return MMGNLSESeparableCPKernel(
        hermite, copy(structure.nx), copy(structure.ny), copy(structure.sign),
        vec(permutedims(weight, (2, 1))), at, modal, stage, nodal, back,
        reshape(stage, 2nt * q, g1), reshape(nodal, 2nt * q, q),
        reshape(nodal, 2nt, q * q), fft_modes!, ifft_modes!,
        Ref{Any}(nothing))
end

function MMGNLSESeparableCWCPKernel(cp::MMGNLSECPDecomposition, structure,
                                    nm::Int)
    cp.metadata.nmodes == nm || throw(DimensionMismatch(
        "The field has $nm modes; the CP has $(cp.metadata.nmodes)."))
    weight = _mmgnlse_separable_weights(cp, structure)
    hermite = Matrix{Float64}(structure.hermite)
    g1, q = size(hermite)
    modal = zeros(Float64, g1, 2, g1)
    stage = zeros(Float64, g1, 2, q)
    nodal = zeros(Float64, q, 2, q)
    back = zeros(Float64, g1, 2, g1)
    return MMGNLSESeparableCWCPKernel(
        hermite, copy(structure.nx), copy(structure.ny), copy(structure.sign),
        weight, modal, stage, nodal, back,
        reshape(modal, 2g1, g1), reshape(stage, 2g1, q),
        reshape(stage, g1, 2q), reshape(nodal, q, 2q), reshape(back, 2g1, g1))
end

# Pulsed: contiguous copies between the time-domain modes and the padded grid.
function _mmgnlse_separable_scatter!(kernel::MMGNLSESeparableCPKernel)
    at, modal = kernel.at, kernel.modal
    nx, ny, signs = kernel.nx, kernel.ny, kernel.sign
    nt, nm = size(at)
    @inbounds for mode in 1:nm
        i, j, s = nx[mode], ny[mode], signs[mode]
        @simd for time in 1:nt
            value = at[time, mode]
            modal[2time - 1, j, i] = s * real(value)
            modal[2time, j, i] = s * imag(value)
        end
    end
    return modal
end

function _mmgnlse_separable_gather!(kernel::MMGNLSESeparableCPKernel)
    at, back = kernel.at, kernel.back
    nx, ny, signs = kernel.nx, kernel.ny, kernel.sign
    nt, nm = size(at)
    @inbounds for mode in 1:nm
        i, j, s = nx[mode], ny[mode], signs[mode]
        @simd for time in 1:nt
            at[time, mode] = s * complex(back[2time - 1, j, i],
                                         back[2time, j, i])
        end
    end
    return at
end

function _mmgnlse_separable_project!(kernel::MMGNLSESeparableCPKernel)
    hermite, modal, stage = kernel.hermite, kernel.modal, kernel.stage
    g1 = size(hermite, 1)
    # Contract ny for each nx over the triangle nx + ny <= g.
    @inbounds for i in 1:g1
        orders = g1 - i + 1
        BLAS.gemm!('N', 'N', 1.0, view(modal, :, 1:orders, i),
                   view(hermite, 1:orders, :), 0.0, view(stage, :, :, i))
    end
    # Contract nx.
    BLAS.gemm!('N', 'N', 1.0, kernel.stage_rows, hermite,
               0.0, kernel.nodal_rows)
    return kernel.nodal
end

function _mmgnlse_separable_backproject!(kernel::MMGNLSESeparableCPKernel)
    hermite, stage, back = kernel.hermite, kernel.stage, kernel.back
    g1 = size(hermite, 1)
    BLAS.gemm!('N', 'T', 1.0, kernel.nodal_rows, hermite,
               0.0, kernel.stage_rows)
    @inbounds for i in 1:g1
        orders = g1 - i + 1
        BLAS.gemm!('N', 'T', 1.0, view(stage, :, :, i),
                   view(hermite, 1:orders, :), 0.0, view(back, :, 1:orders, i))
    end
    return back
end

function _mmgnlse_separable_kerr!(nodal::Matrix{Float64},
                                  weight::Vector{Float64})
    nt = size(nodal, 1) ÷ 2
    @inbounds for column in axes(nodal, 2)
        w = weight[column]
        @simd for time in 1:nt
            re = nodal[2time - 1, column]
            im = nodal[2time, column]
            scale = w * (re * re + im * im)
            nodal[2time - 1, column] = scale * re
            nodal[2time, column] = scale * im
        end
    end
    return nodal
end

function _mmgnlse_separable_kerr_raman!(nodal::Matrix{Float64},
                                        weight::Vector{Float64},
                                        filter::_MMGNLSERealRamanFilter,
                                        fraction::Float64)
    intensity = filter.intensity
    nt = size(nodal, 1) ÷ 2
    @inbounds for column in axes(nodal, 2)
        @simd for time in 1:nt
            re = nodal[2time - 1, column]
            im = nodal[2time, column]
            intensity[time, column] = re * re + im * im
        end
    end
    _mmgnlse_apply_raman_filter!(filter)
    instantaneous = 1 - fraction
    @inbounds for column in axes(nodal, 2)
        w = weight[column]
        @simd for time in 1:nt
            re = nodal[2time - 1, column]
            im = nodal[2time, column]
            scale = w * (instantaneous * (re * re + im * im) +
                         fraction * intensity[time, column])
            nodal[2time - 1, column] = scale * re
            nodal[2time, column] = scale * im
        end
    end
    return nodal
end

function _mmgnlse_scalar_cp_kernel!(out, field_w, solver_cache,
                                    kernel::MMGNLSESeparableCPKernel)
    at = kernel.at
    copyto!(at, field_w)
    _mmgnlse_apply_plan!(kernel.fft_modes!, at)
    _mmgnlse_separable_scatter!(kernel)
    _mmgnlse_separable_project!(kernel)
    fraction = Float64(solver_cache.raman.fraction)
    nodal = kernel.nodal_columns
    if iszero(fraction)
        _mmgnlse_separable_kerr!(nodal, kernel.weight)
    else
        filter = _mmgnlse_cached_raman_filter!(
            kernel.raman, solver_cache.raman, size(at, 1), size(nodal, 2))
        _mmgnlse_separable_kerr_raman!(nodal, kernel.weight, filter, fraction)
    end
    _mmgnlse_separable_backproject!(kernel)
    _mmgnlse_separable_gather!(kernel)
    _mmgnlse_apply_plan!(kernel.ifft_modes!, at)
    return _mmgnlse_apply_prefactor!(out, at, solver_cache.nonlinear_prefactor)
end

# CW: four single gemms on the node-major layouts; no FFT and no Raman.
function _mmgnlse_scalar_cp_kernel!(out, field_w, solver_cache,
                                    kernel::MMGNLSESeparableCWCPKernel)
    iszero(solver_cache.raman.fraction) || throw(ArgumentError(
        "Raman response requires a temporal grid."))
    modal, nodal, back, weight = kernel.modal, kernel.nodal, kernel.back,
                                 kernel.weight
    nx, ny, signs = kernel.nx, kernel.ny, kernel.sign
    nm = length(nx)
    @inbounds for mode in 1:nm
        value = field_w[1, mode]
        s = signs[mode]
        modal[nx[mode], 1, ny[mode]] = s * real(value)
        modal[nx[mode], 2, ny[mode]] = s * imag(value)
    end
    hermite = kernel.hermite
    BLAS.gemm!('N', 'N', 1.0, kernel.modal_rows, hermite,
               0.0, kernel.stage_rows)
    BLAS.gemm!('T', 'N', 1.0, hermite, kernel.stage_columns,
               0.0, kernel.nodal_columns)
    q = size(nodal, 1)
    @inbounds for iy in 1:q
        @simd for ix in 1:q
            re = nodal[ix, 1, iy]
            im = nodal[ix, 2, iy]
            scale = weight[ix, iy] * (re * re + im * im)
            nodal[ix, 1, iy] = scale * re
            nodal[ix, 2, iy] = scale * im
        end
    end
    BLAS.gemm!('N', 'N', 1.0, hermite, kernel.nodal_columns,
               0.0, kernel.stage_columns)
    BLAS.gemm!('N', 'T', 1.0, kernel.stage_rows, hermite,
               0.0, kernel.back_rows)
    prefactor = solver_cache.nonlinear_prefactor[1]
    @inbounds for mode in 1:nm
        value = complex(back[nx[mode], 1, ny[mode]], back[nx[mode], 2, ny[mode]])
        out[1, mode] = prefactor * (signs[mode] * value)
    end
    return out
end

# ---------------------------------------------------------------------------
# Construction

function _mmgnlse_general_scalar_cp_cache(cp::MMGNLSECPDecomposition, nt::Int)
    legacy_cp = CPDecomposition(
        λ=ComplexF64.(cp.λ),
        U=ntuple(index -> ComplexF64.(cp.U[index]), 4))
    return CPFastRHSCache(legacy_cp, nt; T=Float64, flags=FFTW.MEASURE)
end

function _mmgnlse_scalar_cp_engine(cp::MMGNLSECPDecomposition, nt::Int,
                                   nm::Int, requested::Symbol)
    kind, structure = _mmgnlse_select_scalar_cp_kernel(cp, requested)
    kind === :general && return _mmgnlse_general_scalar_cp_cache(cp, nt)
    kind === :symmetric && return MMGNLSESymmetricCPKernel(cp, nt, nm)
    nt == 1 && return MMGNLSESeparableCWCPKernel(cp, structure, nm)
    return MMGNLSESeparableCPKernel(cp, structure, nt, nm)
end

_mmgnlse_scalar_cp_engine_kind(::CPFastRHSCache) = :general
_mmgnlse_scalar_cp_engine_kind(::MMGNLSESymmetricCPKernel) = :symmetric
_mmgnlse_scalar_cp_engine_kind(::_MMGNLSESeparableKernels) = :separable
