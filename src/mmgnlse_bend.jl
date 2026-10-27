# Macrobend coupling for the modal MMGNLSE.
#
# A bend tilts the index of the equivalent straight fiber,
# n -> n (1 + rho kappa . r), where rho = R / R_eff is the elasto-optic
# reduction and kappa is the curvature vector, which points to the outside of
# the bend. In the straight-fiber basis F_p, ∫ F_p^2 dA = 1, this adds a
# Hermitian generator to the linear operator,
#
#     dA_p/dz = i sum_q [beta_p(omega) delta_pq + Q_pq(z, omega)] A_q + N_p[A],
#     Q_pq(z, omega) = f(omega) P_pq [kappa_x(z) X_pq + kappa_y(z) Y_pq],
#
# with X_pq = ∫ x F_p F_q dA, Y_pq = ∫ y F_p F_q dA, and the carrier prefactor
# P_pq = rho k0^2 n_c^2 / beta_bar_pq. The RK4IP linear half step
# diagonalizes diag(beta) + Q at every frequency. For curvature that is
# constant over a step this is exact in the N-mode subspace.

const _BEND_C_M_PER_PS = 2.99792458e-4

"""
    elasto_optic_bend_factor(n; p11=0.121, p12=0.270, poisson=0.17)

Return `rho = R / R_eff = 1 - (n^2 / 2) (p12 - poisson (p11 + p12))`, the
elasto-optic reduction of the geometric index tilt of a bent fiber. For silica
at `n = 1.447`, `rho ≈ 0.787`, so `R_eff ≈ 1.27 R`.
"""
function elasto_optic_bend_factor(n::Real; p11=0.121, p12=0.270, poisson=0.17)
    factor = 1 - n^2 / 2 * (p12 - poisson * (p11 + p12))
    0 < factor <= 1 || throw(DomainError(factor,
        "The elasto-optic bend factor must lie in (0, 1]."))
    return factor
end

"""
    bend_dipole_matrices(fields, x, y; weight=nothing)

Return `(X, Y)` with `X[p, q] = ∫ conj(F_p) x F_q dA` and
`Y[p, q] = ∫ conj(F_p) y F_q dA`, in metres. `fields` has shape
`(length(y), length(x), nmodes)` and is normalized so that
`sum(abs2, F) dx dy = 1`. An optional `weight(y, x)` multiplies the integrand.
"""
function bend_dipole_matrices(fields::AbstractArray{<:Number,3},
                              x::AbstractVector, y::AbstractVector;
                              weight=nothing)
    dx = _uniform_grid_step(x; name=:x)
    dy = _uniform_grid_step(y; name=:y)
    ny, nx, nmodes = size(fields)
    (ny, nx) == (length(y), length(x)) || throw(DimensionMismatch(
        "Mode fields must have shape (length(y), length(x), nmodes)."))
    flat = reshape(fields, :, nmodes)
    xs = vec(repeat(reshape(collect(x), 1, nx), ny, 1))
    ys = vec(repeat(reshape(collect(y), ny, 1), 1, nx))
    if weight !== nothing
        size(weight) == (ny, nx) || throw(DimensionMismatch(
            "weight must have shape (length(y), length(x))."))
        xs = xs .* vec(weight)
        ys = ys .* vec(weight)
    end
    X = adjoint(flat) * (xs .* flat) .* (dx * dy)
    Y = adjoint(flat) * (ys .* flat) .* (dx * dy)
    X = (X .+ adjoint(X)) ./ 2
    Y = (Y .+ adjoint(Y)) ./ 2
    if eltype(fields) <: Real
        return real.(X), real.(Y)
    end
    return X, Y
end

"""
    compute_fiber_modes(fiber, material, num_modes; mode_basis=nothing,
                        grid_size=129, grid_half_width=nothing,
                        arpack_tol=1e-10, arpack_maxiter=5000, arpack_ncv=nothing)

Carrier-wavelength modes and propagation constants of `fiber`, without the
dispersion fit or the nonlinear overlap tensor of `compute_fiber_properties`.
This is the inexpensive path for linear bend analysis with many modes.
"""
function compute_fiber_modes(fiber::AbstractMMGNLSEFiber, material,
                             num_modes::Integer;
                             mode_basis=nothing,
                             grid_size::Integer=129,
                             grid_half_width=nothing,
                             arpack_tol::Real=1e-10,
                             arpack_maxiter::Integer=5000,
                             arpack_ncv=nothing)
    num_modes > 0 || throw(ArgumentError("num_modes must be positive."))
    basis = _normalize_mode_basis(fiber, mode_basis)
    if fiber isa GRIN
        labels = basis == :HG ? _grin_hg_labels(num_modes) :
                               _grin_lp_labels(num_modes)
        beta0 = [_grin_beta(fiber, material, label, fiber.lambda0)
                 for label in labels]
        x, y = _analytic_grid(fiber, labels; grid_size=grid_size,
                              grid_half_width=grid_half_width)
        fields = _grin_fields(fiber, material, labels, basis, x, y)
    elseif fiber isa StepIndex
        labels = _step_labels(fiber, num_modes)
        beta0 = [_step_beta(fiber, material, label, fiber.lambda0)
                 for label in labels]
        x, y = _analytic_grid(fiber, labels; grid_size=grid_size,
                              grid_half_width=grid_half_width)
        fields = _step_fields(fiber, labels, x, y)
    else
        grid_half_width === nothing || throw(ArgumentError(
            "A custom IndexProfile already carries its grid; do not pass grid_half_width."))
        x, y = fiber.x, fiber.y
        fields, beta0 = _solve_fd_modes(fiber, material, fiber.lambda0,
            num_modes; arpack_tol=arpack_tol, arpack_maxiter=arpack_maxiter,
            arpack_ncv=arpack_ncv, tracking_padding=0)
        labels = [(family=:FD, index=mode, parity=:numerical)
                  for mode in 1:num_modes]
    end
    return FiberModeData(x, y, fields, beta0, labels, fiber.lambda0)
end

"""
    BendCoupling(fiber, modes; material=Silica(), elasto_optic=true,
                 p11=0.121, p12=0.270, poisson=0.17,
                 frequency_scaling=:linear, sample_wavelengths=nothing,
                 index_weighted=false)

Bend generator of `fiber` in the straight-fiber basis `modes` (a
`FiberModeData` or `FiberProperties`). At absolute angular frequency `omega`
(rad/ps) and curvature vector `(kappa_x, kappa_y)` (1/m, pointing to the
outside of the bend),

``Q_pq = f(omega) rho k0^2 n_c^2 / beta_bar_pq [kappa_x X_pq + kappa_y Y_pq]``,

where `n_c` is the core index at the carrier, `beta_bar_pq` is the mean
carrier propagation constant of modes `p` and `q`, and `rho` is the
elasto-optic factor (`1` when `elasto_optic=false`). `frequency_scaling=:linear`
sets `f = omega / omega0`, the leading `k0(omega)` dependence;
`:constant` sets `f = 1`. `sample_wavelengths` (metres) recomputes `X` and `Y`
from GRIN or step-index modes at those wavelengths and interpolates them
linearly in frequency, including mode-shape dispersion. `index_weighted=true`
weights the dipole integrand by `n(x, y)^2 / n_c^2`, the exact first-order
tilt of a non-uniform profile.
"""
struct BendCoupling{T<:Real,L}
    X::Array{T,3}
    Y::Array{T,3}
    sample_omega::Vector{T}
    prefactor::Matrix{T}
    omega0::T
    beta0::Vector{T}
    elasto_optic::T
    core_index::T
    cladding_index::T
    core_radius::T
    frequency_scaling::Symbol
    labels::L
end

function BendCoupling(fiber::AbstractMMGNLSEFiber, properties::FiberProperties;
                      kwargs...)
    return BendCoupling(fiber, properties.modes; kwargs...)
end

function BendCoupling(fiber::AbstractMMGNLSEFiber, modes::FiberModeData;
                      material=Silica(),
                      elasto_optic::Bool=true,
                      p11=0.121, p12=0.270, poisson=0.17,
                      frequency_scaling::Symbol=:linear,
                      sample_wavelengths=nothing,
                      index_weighted::Bool=false)
    frequency_scaling in (:linear, :constant) || throw(ArgumentError(
        "frequency_scaling must be :linear or :constant."))
    eltype(modes.fields) <: Real || throw(ArgumentError(
        "BendCoupling requires real mode fields."))
    lambda0 = modes.wavelength
    core, cladding, radius = _bend_fiber_indices(fiber, material, lambda0)
    rho = elasto_optic ? elasto_optic_bend_factor(core; p11, p12, poisson) : 1.0
    weight = index_weighted ?
        _bend_index_weight(fiber, material, lambda0, modes.x, modes.y, core) :
        nothing

    wavelengths = sample_wavelengths === nothing ? [lambda0] :
        sort(unique(vcat(Float64.(collect(sample_wavelengths)), lambda0)); rev=true)
    nmodes = length(modes.beta0)
    X = zeros(Float64, nmodes, nmodes, length(wavelengths))
    Y = zeros(Float64, nmodes, nmodes, length(wavelengths))
    for (index, wavelength) in enumerate(wavelengths)
        fields = wavelength == lambda0 ? modes.fields :
            _bend_sample_fields(fiber, material, modes, wavelength)
        X[:, :, index], Y[:, :, index] =
            bend_dipole_matrices(fields, modes.x, modes.y; weight=weight)
    end
    sample_omega = 2pi * _BEND_C_M_PER_PS ./ wavelengths

    k0 = 2pi / lambda0
    beta0 = Float64.(modes.beta0)
    beta_bar = (beta0 .+ transpose(beta0)) ./ 2
    prefactor = rho * k0^2 * core^2 ./ beta_bar
    omega0 = 2pi * _BEND_C_M_PER_PS / lambda0
    return BendCoupling{Float64,typeof(modes.labels)}(
        X, Y, Float64.(sample_omega), prefactor, omega0, beta0, Float64(rho),
        Float64(core), Float64(cladding), Float64(radius), frequency_scaling,
        modes.labels)
end

function _bend_fiber_indices(fiber::Union{GRIN,StepIndex}, material, lambda0)
    core = _material_index_checked(material, lambda0)
    return core, _cladding_index(material, lambda0, fiber.NA), fiber.core_radius
end

function _bend_fiber_indices(fiber::IndexProfile, material, lambda0)
    index = evaluate_index_profile(fiber, material, lambda0)
    return maximum(index), minimum(index), NaN
end

function _bend_index_weight(fiber, material, lambda0, x, y, core)
    index = fiber isa IndexProfile ?
        evaluate_index_profile(fiber, material, lambda0) :
        evaluate_index_profile(fiber, material, lambda0; x=x, y=y)
    return index .^ 2 ./ core^2
end

function _bend_sample_fields(fiber::GRIN, material, modes, wavelength)
    sampled = GRIN(; lambda0=wavelength, core_radius=fiber.core_radius,
                   NA=fiber.NA)
    basis = first(modes.labels).family
    fields = _grin_fields(sampled, material, modes.labels, basis,
                          modes.x, modes.y)
    return _bend_align_signs!(fields, modes.fields)
end

function _bend_sample_fields(fiber::StepIndex, material, modes, wavelength)
    sampled = StepIndex(; lambda0=wavelength, core_radius=fiber.core_radius,
                        NA=fiber.NA)
    V = 2pi * fiber.core_radius * fiber.NA / wavelength
    labels = [merge(label, (u=_tracked_step_root(label, V),))
              for label in modes.labels]
    fields = _step_fields(sampled, labels, modes.x, modes.y)
    return _bend_align_signs!(fields, modes.fields)
end

function _bend_sample_fields(fiber::IndexProfile, material, modes, wavelength)
    throw(ArgumentError(
        "sample_wavelengths is supported only for GRIN and StepIndex fibers."))
end

# Mode normalization fixes signs by the largest sample, which can flip between
# wavelengths for modes with equal lobes. Align each sample with the carrier.
function _bend_align_signs!(fields, reference)
    for mode in axes(fields, 3)
        overlap = sum(@views fields[:, :, mode] .* reference[:, :, mode])
        overlap < 0 && (@views fields[:, :, mode] .*= -1)
    end
    return fields
end

num_bend_modes(coupling::BendCoupling) = size(coupling.X, 1)

function _bend_frequency_scale(coupling::BendCoupling, omega::Real)
    omega > 0 || return zero(float(omega))
    coupling.frequency_scaling === :constant && return one(float(omega))
    return omega / coupling.omega0
end

# Linear interpolation weights of absolute frequency `omega` between the
# ascending dipole samples, clamped at the ends.
function _bend_sample_weights(coupling::BendCoupling, omega::Real)
    samples = coupling.sample_omega
    count = length(samples)
    count == 1 && return 1, 1, zero(float(omega))
    omega <= first(samples) && return 1, 1, zero(float(omega))
    omega >= last(samples) && return count, count, zero(float(omega))
    right = searchsortedfirst(samples, omega)
    left = right - 1
    weight = (omega - samples[left]) / (samples[right] - samples[left])
    return left, right, weight
end

"""
    bend_coupling_matrix(coupling, kappa_x, kappa_y; omega=coupling.omega0)

Bend generator `Q` (1/m) at absolute angular frequency `omega` (rad/ps) for
the curvature vector `(kappa_x, kappa_y)` in 1/m.
"""
function bend_coupling_matrix(coupling::BendCoupling, kappa_x::Real,
                              kappa_y::Real; omega::Real=coupling.omega0)
    left, right, weight = _bend_sample_weights(coupling, omega)
    dipole = (1 - weight) .* (kappa_x .* @view(coupling.X[:, :, left]) .+
                              kappa_y .* @view(coupling.Y[:, :, left])) .+
             weight .* (kappa_x .* @view(coupling.X[:, :, right]) .+
                        kappa_y .* @view(coupling.Y[:, :, right]))
    return _bend_frequency_scale(coupling, omega) .* coupling.prefactor .* dipole
end

"""
    bend_local_modes(coupling, kappa_x, kappa_y; beta=coupling.beta0,
                     omega=coupling.omega0)

Diagonalize `H = diag(beta) + Q` for a constant curvature vector. `beta` holds
the absolute propagation constants (1/m) at `omega` (rad/ps). Returns
`(beta, neff, coefficients)` sorted by decreasing local propagation constant;
column `j` of `coefficients` expands local mode `j` in the straight basis.
"""
function bend_local_modes(coupling::BendCoupling, kappa_x::Real, kappa_y::Real;
                          beta=coupling.beta0, omega::Real=coupling.omega0)
    length(beta) == num_bend_modes(coupling) || throw(DimensionMismatch(
        "beta must have one entry per bend-coupling mode."))
    H = Matrix(Diagonal(Float64.(beta))) .+
        bend_coupling_matrix(coupling, kappa_x, kappa_y; omega=omega)
    decomposition = eigen(Symmetric((H .+ transpose(H)) ./ 2))
    order = sortperm(decomposition.values; rev=true)
    local_beta = decomposition.values[order]
    vectors = decomposition.vectors[:, order]
    k0 = omega / _BEND_C_M_PER_PS
    return (beta=local_beta, neff=local_beta ./ k0, coefficients=vectors)
end

"""
    bend_local_fields(modes, coefficients)

Local-mode fields `sum_q F_q coefficients[q, j]` on the grid of `modes`.
"""
function bend_local_fields(modes::FiberModeData, coefficients::AbstractMatrix)
    ny, nx, nmodes = size(modes.fields)
    size(coefficients, 1) == nmodes || throw(DimensionMismatch(
        "coefficients must have one row per straight-fiber mode."))
    flat = reshape(modes.fields, :, nmodes) * coefficients
    return reshape(flat, ny, nx, size(coefficients, 2))
end

# ---------------------------------------------------------------------------
# Curvature profiles. Every profile maps arc length s (m) along the fiber to
# the curvature vector (kappa_x, kappa_y) in 1/m, pointing to the outside of
# the bend. All profiles are written in generic arithmetic so that ForwardDiff
# can differentiate them with respect to their parameters.

abstract type AbstractCurvatureProfile end

"""
    PiecewiseCurvature(edges, kappa_x, kappa_y)

Curvature vector `(kappa_x[k], kappa_y[k])` on `[edges[k], edges[k+1])`,
and zero outside `[edges[1], edges[end])`.
"""
struct PiecewiseCurvature{T<:Real} <: AbstractCurvatureProfile
    edges::Vector{T}
    kappa_x::Vector{T}
    kappa_y::Vector{T}
end

function PiecewiseCurvature(edges::AbstractVector, kappa_x::AbstractVector,
                            kappa_y::AbstractVector)
    T = promote_type(float(eltype(edges)), float(eltype(kappa_x)),
                     float(eltype(kappa_y)))
    length(edges) == length(kappa_x) + 1 == length(kappa_y) + 1 ||
        throw(DimensionMismatch(
            "PiecewiseCurvature needs one more edge than curvature values."))
    issorted(edges) && all(>(0), diff(edges)) || throw(ArgumentError(
        "PiecewiseCurvature edges must be strictly increasing."))
    return PiecewiseCurvature{T}(T.(edges), T.(kappa_x), T.(kappa_y))
end

"""
    UniformBend(radius; angle=0, start=0, stop)

Constant bend of physical radius `radius` (m) on `[start, stop)`. The outside
of the bend points along `(cos(angle), sin(angle))`.
"""
function UniformBend(radius::Real; angle::Real=0.0, start::Real=0.0, stop::Real)
    radius > 0 || throw(ArgumentError("radius must be positive."))
    return PiecewiseCurvature([start, stop], [cos(angle) / radius],
                              [sin(angle) / radius])
end

function curvature_vector(profile::PiecewiseCurvature, s::Real)
    edges = profile.edges
    T = promote_type(eltype(edges), typeof(float(s)))
    (s < first(edges) || s >= last(edges)) && return zero(T), zero(T)
    index = searchsortedlast(edges, s)
    return T(profile.kappa_x[index]), T(profile.kappa_y[index])
end

curvature_breakpoints(profile::PiecewiseCurvature) = profile.edges

"""
    BumpCurvature(; curvature, center, half_width, angle=0, min_radius=0.01)

Raised-cosine bump basis (parameterization P1). Bump `k` contributes

``kappa_k w((s - center_k) / half_width_k) (cos angle_k, sin angle_k)``,

with ``w(u) = (1 + cos(pi u)) / 2`` for ``|u| < 1`` and zero otherwise.
`curvature` holds signed curvatures (1/m); each must satisfy
`abs(curvature[k]) <= 1 / min_radius`. Overlapping bumps add as vectors.
"""
struct BumpCurvature{T<:Real} <: AbstractCurvatureProfile
    curvature::Vector{T}
    center::Vector{T}
    half_width::Vector{T}
    angle::Vector{T}
    min_radius::T
end

function BumpCurvature(; curvature, center, half_width, angle=0.0,
                       min_radius=0.01)
    count = length(curvature)
    angles = angle isa Real ? fill(angle, count) : collect(angle)
    widths = half_width isa Real ? fill(half_width, count) : collect(half_width)
    length(center) == count == length(angles) == length(widths) ||
        throw(DimensionMismatch("Bump parameters must have equal lengths."))
    T = promote_type(float(eltype(curvature)), float(eltype(center)),
                     float(eltype(widths)), float(eltype(angles)),
                     typeof(float(min_radius)))
    min_radius > 0 || throw(ArgumentError("min_radius must be positive."))
    all(>(0), widths) || throw(ArgumentError("half_width must be positive."))
    limit = 1 / min_radius
    all(value -> abs(value) <= limit * (1 + 1e-12), curvature) ||
        throw(ArgumentError(
            "Bump curvature exceeds 1 / min_radius = $(limit) 1/m."))
    return BumpCurvature{T}(T.(collect(curvature)), T.(collect(center)),
                            T.(widths), T.(angles), T(min_radius))
end

_raised_cosine(u) = abs(u) < 1 ? (1 + cospi(u)) / 2 : zero(u)

function curvature_vector(profile::BumpCurvature, s::Real)
    T = promote_type(eltype(profile.curvature), typeof(float(s)))
    kappa_x, kappa_y = zero(T), zero(T)
    for k in eachindex(profile.curvature)
        amplitude = profile.curvature[k] *
            _raised_cosine((s - profile.center[k]) / profile.half_width[k])
        kappa_x += amplitude * cos(profile.angle[k])
        kappa_y += amplitude * sin(profile.angle[k])
    end
    return kappa_x, kappa_y
end

curvature_breakpoints(profile::BumpCurvature) = eltype(profile.center)[]

"""
    ShaperSpline(; actuator_z, displacement, entry_z, exit_z, start=0,
                 angle=0, end_condition=:natural, min_radius=0.01,
                 curvature_limit=:none)

Hardware-faithful fiber shaper (parameterization P2). In the actuator plane,
the fiber centre line `y(zeta)` is the cubic spline through `(entry_z, 0)`,
`(actuator_z[i], displacement[i])`, and `(exit_z, 0)`, where `zeta` is the lab
coordinate along the shaper axis (m). `end_condition=:natural` sets
`y'' = 0` at the entry and exit disks; `:clamped` sets `y' = 0` there.

The curvature is ``kappa = y'' / (1 + y'^2)^{3/2}``. It is mapped to fiber arc
length `s`, with the entry disk at `s = start`; the fiber is straight outside
the shaper. Lateral displacement is along `(cos(angle), sin(angle))` in the
fiber cross-section, so the outside of a bend with `y'' > 0` points along
`-(cos(angle), sin(angle))`. `curvature_limit` is `:none`, `:clip` (hard
saturation at `1 / min_radius`, as when the fiber wraps a disk), `:soft`
(`tanh` saturation, smooth in the displacements), or `:error`.
"""
struct ShaperSpline{T<:Real} <: AbstractCurvatureProfile
    knots::Vector{T}
    values::Vector{T}
    second::Vector{T}
    arc::Vector{T}
    angle::T
    min_radius::T
    curvature_limit::Symbol
end

const _SHAPER_GL_NODES, _SHAPER_GL_WEIGHTS = let
    # 16-point Gauss--Legendre rule on [-1, 1] via Newton on P_16.
    order = 16
    nodes = zeros(Float64, order)
    weights = zeros(Float64, order)
    for i in 1:order
        x = cos(pi * (i - 0.25) / (order + 0.5))
        derivative = 0.0
        for _ in 1:100
            p0, p1 = 1.0, x
            for n in 2:order
                p0, p1 = p1, ((2n - 1) * x * p1 - (n - 1) * p0) / n
            end
            derivative = order * (x * p1 - p0) / (x^2 - 1)
            step = p1 / derivative
            x -= step
            abs(step) < 1e-15 && break
        end
        nodes[i] = x
        weights[i] = 2 / ((1 - x^2) * derivative^2)
    end
    nodes, weights
end

function ShaperSpline(; actuator_z, displacement, entry_z, exit_z,
                      start=0.0, angle=0.0, end_condition::Symbol=:natural,
                      min_radius=0.01, curvature_limit::Symbol=:none)
    length(actuator_z) == length(displacement) || throw(DimensionMismatch(
        "actuator_z and displacement must have equal lengths."))
    end_condition in (:natural, :clamped) || throw(ArgumentError(
        "end_condition must be :natural or :clamped."))
    curvature_limit in (:none, :clip, :soft, :error) || throw(ArgumentError(
        "curvature_limit must be :none, :clip, :soft, or :error."))
    min_radius > 0 || throw(ArgumentError("min_radius must be positive."))
    T = promote_type(float(eltype(actuator_z)), float(eltype(displacement)),
                     typeof(float(entry_z)), typeof(float(exit_z)),
                     typeof(float(start)), typeof(float(angle)),
                     typeof(float(min_radius)))
    knots = T[T(entry_z); T.(collect(actuator_z)); T(exit_z)]
    values = T[zero(T); T.(collect(displacement)); zero(T)]
    all(>(0), diff(knots)) || throw(ArgumentError(
        "entry_z < actuator_z[1] < ... < exit_z is required."))
    second = _cubic_spline_second_derivatives(knots, values, end_condition)
    arc = similar(knots)
    arc[1] = T(start)
    for index in 1:length(knots)-1
        arc[index + 1] = arc[index] +
            _shaper_arc_integral(knots, values, second, index,
                                 knots[index], knots[index + 1])
    end
    return ShaperSpline{T}(knots, values, second, arc, T(angle), T(min_radius),
                           curvature_limit)
end

function _cubic_spline_second_derivatives(knots, values, end_condition)
    n = length(knots)
    T = eltype(values)
    h = diff(knots)
    A = zeros(T, n, n)
    rhs = zeros(T, n)
    for i in 2:n-1
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 6 * ((values[i + 1] - values[i]) / h[i] -
                      (values[i] - values[i - 1]) / h[i - 1])
    end
    if end_condition === :natural
        A[1, 1] = one(T)
        A[n, n] = one(T)
    else
        A[1, 1] = 2 * h[1]
        A[1, 2] = h[1]
        rhs[1] = 6 * (values[2] - values[1]) / h[1]
        A[n, n - 1] = h[n - 1]
        A[n, n] = 2 * h[n - 1]
        rhs[n] = -6 * (values[n] - values[n - 1]) / h[n - 1]
    end
    return A \ rhs
end

# Value, slope, and second derivative of the spline on interval `i`.
function _shaper_spline_derivatives(knots, values, second, i, zeta)
    h = knots[i + 1] - knots[i]
    left = knots[i + 1] - zeta
    right = zeta - knots[i]
    a = values[i] / h - second[i] * h / 6
    b = values[i + 1] / h - second[i + 1] * h / 6
    y = second[i] * left^3 / (6h) + second[i + 1] * right^3 / (6h) +
        a * left + b * right
    slope = -second[i] * left^2 / (2h) + second[i + 1] * right^2 / (2h) - a + b
    curvature = second[i] * left / h + second[i + 1] * right / h
    return y, slope, curvature
end

function _shaper_arc_integral(knots, values, second, i, lower, upper)
    half = (upper - lower) / 2
    middle = (upper + lower) / 2
    total = zero(promote_type(eltype(values), typeof(lower), typeof(upper)))
    for (node, weight) in zip(_SHAPER_GL_NODES, _SHAPER_GL_WEIGHTS)
        _, slope, _ = _shaper_spline_derivatives(
            knots, values, second, i, middle + half * node)
        total += weight * sqrt(1 + slope^2)
    end
    return half * total
end

"""
    shaper_arc_length(profile::ShaperSpline)

Fiber arc length between the entry and exit disks of the shaper (m).
"""
shaper_arc_length(profile::ShaperSpline) = profile.arc[end] - profile.arc[1]

# Lab coordinate zeta on interval `i` whose arc length equals `s`.
function _shaper_lab_coordinate(profile::ShaperSpline, i, s)
    knots, arc = profile.knots, profile.arc
    fraction = (s - arc[i]) / (arc[i + 1] - arc[i])
    zeta = knots[i] + fraction * (knots[i + 1] - knots[i])
    scale = knots[i + 1] - knots[i]
    converged = 0
    for _ in 1:60
        residual = arc[i] + _shaper_arc_integral(
            knots, profile.values, profile.second, i, knots[i], zeta) - s
        _, slope, _ = _shaper_spline_derivatives(
            knots, profile.values, profile.second, i, zeta)
        zeta -= residual / sqrt(1 + slope^2)
        zeta = min(max(zeta, knots[i]), knots[i + 1])
        if abs(residual) <= 1e-14 * scale
            converged += 1
            # Two further Newton steps converge the dual parts as well.
            converged >= 3 && break
        end
    end
    return zeta
end

"""
    shaper_curvature(profile::ShaperSpline, s)

Signed curvature `y'' / (1 + y'^2)^{3/2}` (1/m) at arc length `s`, after the
profile's `curvature_limit`. Positive values bend toward `+displacement`.
"""
function shaper_curvature(profile::ShaperSpline, s::Real)
    T = promote_type(eltype(profile.values), typeof(float(s)))
    arc = profile.arc
    (s <= first(arc) || s >= last(arc)) && return zero(T)
    i = min(searchsortedlast(arc, s), length(arc) - 1)
    zeta = _shaper_lab_coordinate(profile, i, s)
    _, slope, second = _shaper_spline_derivatives(
        profile.knots, profile.values, profile.second, i, zeta)
    kappa = second / (1 + slope^2)^(3 / 2)
    limit = 1 / profile.min_radius
    if profile.curvature_limit === :clip
        kappa = clamp(kappa, -limit, limit)
    elseif profile.curvature_limit === :soft
        kappa = limit * tanh(kappa / limit)
    elseif profile.curvature_limit === :error
        abs(kappa) <= limit * (1 + 1e-9) || throw(ArgumentError(
            "Shaper curvature $(kappa) 1/m exceeds 1 / min_radius = $(limit) 1/m " *
            "at s = $(s) m."))
    end
    return T(kappa)
end

function curvature_vector(profile::ShaperSpline, s::Real)
    kappa = shaper_curvature(profile, s)
    # y'' > 0 bends toward +displacement, so the outside points the other way.
    return -kappa * cos(profile.angle), -kappa * sin(profile.angle)
end

curvature_breakpoints(profile::ShaperSpline) = [first(profile.arc), last(profile.arc)]

"""
    discretize_curvature(profile, edges)

Piecewise-constant curvature on the cells `[edges[k], edges[k+1])`, sampled
at cell midpoints. The staircase is second-order accurate in the cell size.
"""
function discretize_curvature(profile::AbstractCurvatureProfile,
                              edges::AbstractVector)
    midpoints = (edges[1:end-1] .+ edges[2:end]) ./ 2
    values = [curvature_vector(profile, s) for s in midpoints]
    return PiecewiseCurvature(edges, first.(values), last.(values))
end

"""
    Macrobend(coupling, profile; segment_length=nothing, force_dense=false,
              cache_bytes=2^30)

Bend specification for `solve_mmgnlse(...; bend=Macrobend(...))`. The
curvature is constant on each integration step, taken at the step midpoint.
With `segment_length`, the profile is first discretized on uniform cells of
that length, whose edges become step boundaries, so steps within a cell share
one propagator. Steps with zero curvature use the straight-fiber step;
`force_dense=true` sends them through the dense path as a check. Half-step
propagators are cached per distinct `(kappa_x, kappa_y, step)` up to
`cache_bytes`.
"""
struct Macrobend{C<:BendCoupling,P<:AbstractCurvatureProfile}
    coupling::C
    profile::P
    segment_length::Union{Nothing,Float64}
    force_dense::Bool
    cache_bytes::Int
end

function Macrobend(coupling::BendCoupling, profile::AbstractCurvatureProfile;
                   segment_length=nothing, force_dense::Bool=false,
                   cache_bytes::Integer=2^30)
    segment_length === nothing || segment_length > 0 || throw(ArgumentError(
        "segment_length must be positive."))
    cache_bytes >= 0 || throw(ArgumentError("cache_bytes must be nonnegative."))
    return Macrobend(coupling, profile,
                     segment_length === nothing ? nothing : Float64(segment_length),
                     force_dense, Int(cache_bytes))
end

# ---------------------------------------------------------------------------
# Solver integration.

function _bend_validate(parameters, bend::Macrobend, cache)
    nt, nm, _ = _mmgnlse_public_shape(parameters)
    num_bend_modes(bend.coupling) == nm || throw(DimensionMismatch(
        "The bend coupling has $(num_bend_modes(bend.coupling)) modes; " *
        "the parameters have $nm."))
    (all(iszero, parameters.alpha) && all(iszero, parameters.gain)) ||
        throw(ArgumentError(
            "Macrobend coupling does not yet support alpha or gain profiles."))
    all(iszero, real.(cache.beta_operator)) || throw(ArgumentError(
        "Macrobend coupling requires real propagation constants."))
    return nothing
end

function _bend_profile(parameters, bend::Macrobend)
    bend.segment_length === nothing && return bend.profile
    length_m = Float64(parameters.length)
    count = max(1, ceil(Int, length_m / bend.segment_length - 1e-9))
    edges = collect(range(0.0, length_m; length=count + 1))
    return discretize_curvature(bend.profile, edges)
end

# Step grid that lands on save targets and curvature breakpoints. Saved planes
# remain the save targets only.
function _bend_step_grid(length_m::Float64, dz::Float64, saveat, breakpoints)
    targets, save_every_step = _mmgnlse_save_targets(length_m, saveat)
    tolerance = 32eps(Float64) * max(1.0, length_m)
    interior = Float64[value for value in breakpoints
                       if tolerance < value < length_m - tolerance]
    merged = sort(unique(vcat(targets, interior)))
    deduplicated = Float64[]
    for value in merged
        (isempty(deduplicated) || value - deduplicated[end] > tolerance) &&
            push!(deduplicated, value)
    end
    steps, stops = _mmgnlse_step_grid(length_m, dz, deduplicated, save_every_step)
    save_every_step && return steps, stops
    saved = Float64[value for value in stops
                    if any(target -> abs(value - target) <= tolerance, targets)]
    return steps, saved
end

function _bend_step_curvatures(profile, steps)
    return [curvature_vector(profile, (steps[k] + steps[k + 1]) / 2)
            for k in 1:length(steps)-1]
end

struct _BendPropagatorCache
    entries::Dict{NTuple{3,Float64},Array{ComplexF64,4}}
    order::Vector{NTuple{3,Float64}}
    capacity::Int
    stats::Base.RefValue{NTuple{2,Int}}
end

_BendPropagatorCache(capacity::Integer) = _BendPropagatorCache(
    Dict{NTuple{3,Float64},Array{ComplexF64,4}}(), NTuple{3,Float64}[],
    Int(capacity), Ref((0, 0)))

function _bend_cached_propagator!(store::_BendPropagatorCache, key, build)
    hits, misses = store.stats[]
    if haskey(store.entries, key)
        store.stats[] = (hits + 1, misses)
        return store.entries[key]
    end
    store.stats[] = (hits, misses + 1)
    value = build()
    bytes = sizeof(value)
    while !isempty(store.order) &&
          sum(sizeof, values(store.entries)) + bytes > store.capacity
        delete!(store.entries, popfirst!(store.order))
    end
    if bytes <= store.capacity
        store.entries[key] = value
        push!(store.order, key)
    end
    return value
end

# Real generator diag(beta_rel) per frequency and polarization slice. Slices
# with identical dispersion share one propagator.
function _bend_beta_slices(cache)
    beta_rel = imag.(cache.beta_operator)
    np = size(beta_rel, 3)
    np == 1 && return beta_rel
    all(@views beta_rel[:, :, 1] .== beta_rel[:, :, p] for p in 2:np) &&
        return beta_rel[:, :, 1:1]
    return beta_rel
end

"""
Half-step propagators `V exp(i Lambda h) V^T` of `H = diag(beta_rel) + Q` at
every frequency, shaped `(nm, nm, nt, nslices)`.
"""
function _bend_half_propagator(coupling::BendCoupling, beta_slices, omega_raw,
                               omega0, kappa_x, kappa_y, half_step)
    nt, nm, nslices = size(beta_slices)
    samples = size(coupling.X, 3)
    dipoles = [coupling.prefactor .*
               (kappa_x .* @view(coupling.X[:, :, s]) .+
                kappa_y .* @view(coupling.Y[:, :, s])) for s in 1:samples]
    propagator = Array{ComplexF64,4}(undef, nm, nm, nt, nslices)
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        chunks = collect(Iterators.partition(1:nt, cld(nt, Threads.nthreads())))
        tasks = map(chunks) do range
            Threads.@spawn begin
                H = Matrix{Float64}(undef, nm, nm)
                scaled_cos = similar(H)
                scaled_sin = similar(H)
                real_part = similar(H)
                imag_part = similar(H)
                for i in range, slice in 1:nslices
                    omega = omega0 + omega_raw[i]
                    left, right, weight = _bend_sample_weights(coupling, omega)
                    scale = _bend_frequency_scale(coupling, omega)
                    @inbounds for q in 1:nm, p in 1:nm
                        H[p, q] = scale * ((1 - weight) * dipoles[left][p, q] +
                                           weight * dipoles[right][p, q])
                    end
                    @inbounds for p in 1:nm
                        H[p, p] += beta_slices[i, p, slice]
                    end
                    decomposition = eigen!(Symmetric(H))
                    V = decomposition.vectors
                    phase = decomposition.values .* half_step
                    scaled_cos .= V .* transpose(cos.(phase))
                    scaled_sin .= V .* transpose(sin.(phase))
                    mul!(real_part, scaled_cos, transpose(V))
                    mul!(imag_part, scaled_sin, transpose(V))
                    @inbounds for q in 1:nm, p in 1:nm
                        propagator[p, q, i, slice] =
                            complex(real_part[p, q], imag_part[p, q])
                    end
                end
            end
        end
        foreach(wait, tasks)
    finally
        BLAS.set_num_threads(blas_threads)
    end
    return propagator
end

# dest[i, :, p] = P[:, :, i, slice(p)] * src[i, :, p] at every frequency.
function _bend_apply!(dest, propagator, src)
    nt, nm, np = size(src)
    dest === src && throw(ArgumentError("_bend_apply! cannot work in place."))
    nslices = size(propagator, 4)
    chunks = collect(Iterators.partition(1:nt, cld(nt, Threads.nthreads())))
    @sync for range in chunks
        Threads.@spawn @inbounds for p in 1:np
            slice = min(p, nslices)
            for i in range, a in 1:nm
                accumulator = zero(ComplexF64)
                for b in 1:nm
                    accumulator += propagator[a, b, i, slice] * src[i, b, p]
                end
                dest[i, a, p] = accumulator
            end
        end
    end
    return dest
end

mutable struct _BendWorkspace{A}
    base::A
    k1::A
    k2::A
    k3::A
    k4::A
    stage::A
    scratch::A
end

_BendWorkspace(prototype) = _BendWorkspace(
    (similar(prototype) for _ in 1:7)...)

# RK4IP step with a dense linear half-step propagator. The stage order matches
# `_mmgnlse_rk4ip_step`.
function _bend_rk4ip_step!(out, field, step, propagator, nonlinear!, ws)
    _bend_apply!(ws.base, propagator, field)
    nonlinear!(ws.scratch, field)
    _bend_apply!(ws.k1, propagator, ws.scratch)
    @. ws.stage = ws.base + (step / 2) * ws.k1
    nonlinear!(ws.k2, ws.stage)
    @. ws.stage = ws.base + (step / 2) * ws.k2
    nonlinear!(ws.k3, ws.stage)
    @. ws.stage = ws.base + step * ws.k3
    _bend_apply!(ws.scratch, propagator, ws.stage)
    nonlinear!(ws.k4, ws.scratch)
    @. ws.stage = ws.base + (step / 6) * (ws.k1 + 2 * ws.k2 + 2 * ws.k3)
    _bend_apply!(out, propagator, ws.stage)
    @. out += (step / 6) * ws.k4
    return out
end

# Local-mode n_eff margin against the bend-raised cladding index at the core
# edge, n_clad (1 + rho |kappa| a), at the carrier. Negative values flag local
# modes that a guided-mode basis cannot represent (bend loss is ignored).
function _bend_neff_margin(coupling::BendCoupling, kappa_x, kappa_y)
    isfinite(coupling.cladding_index) || return NaN
    local_modes = bend_local_modes(coupling, kappa_x, kappa_y)
    kappa = hypot(kappa_x, kappa_y)
    radius = isfinite(coupling.core_radius) ? coupling.core_radius : 0.0
    threshold = coupling.cladding_index *
                (1 + coupling.elasto_optic * kappa * radius)
    return minimum(local_modes.neff) - threshold
end

function _mmgnlse_solve_bend(initial_field, parameters, dz, saveat, method,
                             bend::Macrobend)
    cache = _mmgnlse_solver_cache(parameters)
    _bend_validate(parameters, bend, cache)
    profile = _bend_profile(parameters, bend)
    length_m = Float64(parameters.length)
    steps, saved = _bend_step_grid(length_m, Float64(dz), saveat,
                                   curvature_breakpoints(profile))
    curvatures = _bend_step_curvatures(profile, steps)
    margins = Dict{NTuple{2,Float64},Float64}()
    for kappa in unique(curvatures)
        all(iszero, kappa) && continue
        margins[kappa] = _bend_neff_margin(bend.coupling, kappa...)
    end
    worst = isempty(margins) ? NaN : minimum(values(margins))
    if isfinite(worst) && worst < 0
        @warn "A bent local mode falls below the bend-raised cladding index; " *
              "the guided-mode basis ignores this bend loss." worst
    end
    diagnostics = (; neff_margin=worst, profile, step_curvature=curvatures)
    if method isa RK4IP
        return _mmgnlse_solve_bend_rk4ip(
            initial_field, parameters, Float64(dz), steps, saved, curvatures,
            cache, bend, diagnostics)
    end
    return _mmgnlse_solve_bend_ode(
        initial_field, parameters, Float64(dz), steps, saved, profile,
        cache, bend, method, diagnostics)
end

function _mmgnlse_solve_bend_rk4ip(initial_field, parameters, dz, steps, saved,
                                   curvatures, cache, bend, diagnostics)
    nt, nm, np = size(initial_field)
    use_cp = _mmgnlse_use_scalar_cp_fast_path(parameters, initial_field)
    fields = Array{ComplexF64}(undef, nt, nm, np, length(saved))
    fields[:, :, :, 1] .= initial_field
    beta_slices = _bend_beta_slices(cache)
    omega_raw = cache.omega
    store = _BendPropagatorCache(bend.cache_bytes)
    tolerance = 32eps(Float64) * max(1.0, Float64(parameters.length))
    save_index = 2

    if use_cp
        workspace = _mmgnlse_scalar_cp_workspace(parameters.S, nt, nm)
        field_w = reshape(ifft(initial_field, 1), nt, nm)
        next_field = workspace.next_field
        nonlinear! = (out, x) -> _mmgnlse_scalar_cp_nonlinear!(
            reshape(out, nt, nm), reshape(x, nt, nm), cache, workspace)
    else
        workspace = nothing
        field_w = ifft(initial_field, 1)
        next_field = similar(field_w)
        nonlinear! = (out, x) -> (out .= _mmgnlse_nonlinear_spectral(
            x, parameters, cache))
    end
    dense_ws = _BendWorkspace(zeros(ComplexF64, nt, nm, np))
    dense_steps = 0

    for index in 1:length(steps)-1
        z0, z1 = steps[index], steps[index + 1]
        kappa_x, kappa_y = curvatures[index]
        straight = iszero(kappa_x) && iszero(kappa_y) && !bend.force_dense
        if straight && use_cp
            _mmgnlse_scalar_cp_step!(next_field, field_w, parameters, cache,
                                     workspace, z0, z1)
            field_w, next_field = next_field, field_w
        elseif straight
            field_w = _mmgnlse_rk4ip_step(field_w, parameters, z0, z1, cache)
        else
            step = z1 - z0
            # Accumulated step grids differ in the last bits; a 13-digit key
            # lets equal steps share one propagator (phase error ~1e-13).
            key = (Float64(kappa_x), Float64(kappa_y), round(step / 2; sigdigits=13))
            propagator = _bend_cached_propagator!(store, key, () ->
                _bend_half_propagator(bend.coupling, beta_slices, omega_raw,
                                      Float64(parameters.omega0),
                                      key[1], key[2], step / 2))
            out = reshape(next_field, nt, nm, np)
            _bend_rk4ip_step!(out, reshape(field_w, nt, nm, np), step,
                              propagator, nonlinear!, dense_ws)
            field_w, next_field = next_field, field_w
            dense_steps += 1
        end
        if save_index <= length(saved) && abs(z1 - saved[save_index]) <= tolerance
            fields[:, :, :, save_index] .= reshape(fft(field_w, 1), nt, nm, np)
            save_index += 1
        end
    end
    save_index == length(saved) + 1 ||
        error("Not every requested plane was saved.")
    hits, misses = store.stats[]
    bend_record = (; bend.coupling, bend.profile,
                   discretized_profile=diagnostics.profile,
                   diagnostics.step_curvature, diagnostics.neff_margin,
                   dense_steps, propagator_builds=misses,
                   propagator_cache_hits=hits)
    core = use_cp ? (integration_z=collect(steps), core=cache,
                     workspace=workspace, bend=bend_record) :
                    (integration_z=collect(steps), core=cache, bend=bend_record)
    return MMGNLSESolution(; z=Float64.(saved), fields, parameters,
        initial_field=copy(initial_field), dz=Float64(dz), method=RK4IP(),
        cache=core)
end

# Precomputed Q_x(omega) and Q_y(omega), shaped (nm, nm, nt), so that
# Q(z, omega) = kappa_x(z) Q_x + kappa_y(z) Q_y.
function _bend_frequency_generators(coupling::BendCoupling, omega_raw, omega0)
    nm = num_bend_modes(coupling)
    nt = length(omega_raw)
    QX = zeros(Float64, nm, nm, nt)
    QY = zeros(Float64, nm, nm, nt)
    for i in 1:nt
        omega = omega0 + omega_raw[i]
        QX[:, :, i] = bend_coupling_matrix(coupling, 1.0, 0.0; omega=omega)
        QY[:, :, i] = bend_coupling_matrix(coupling, 0.0, 1.0; omega=omega)
    end
    return QX, QY
end

# Reference integrator for validation: an ordinary ODE method applied to the
# full right-hand side i [diag(beta) + Q(z)] A + N[A], restarted at every
# curvature breakpoint so that no stage straddles a discontinuity.
function _mmgnlse_solve_bend_ode(initial_field, parameters, dz, steps, saved,
                                 profile, cache, bend, method, diagnostics)
    nt, nm, np = size(initial_field)
    QX, QY = _bend_frequency_generators(
        bend.coupling, cache.omega, Float64(parameters.omega0))
    # A piecewise profile is constant between restarts; using the interval's
    # value keeps end-of-interval stages out of the next segment.
    piecewise = profile isa PiecewiseCurvature
    interval_curvature = Ref((0.0, 0.0))
    function rhs!(derivative, field_w, _, z)
        kappa_x, kappa_y = piecewise ? interval_curvature[] :
                                       curvature_vector(profile, z)
        derivative .= cache.beta_operator .* field_w .+
                      _mmgnlse_nonlinear_spectral(field_w, parameters, cache)
        if !(iszero(kappa_x) && iszero(kappa_y))
            @inbounds for p in 1:np, i in 1:nt, a in 1:nm
                accumulator = zero(ComplexF64)
                for b in 1:nm
                    accumulator += (kappa_x * QX[a, b, i] + kappa_y * QY[a, b, i]) *
                                   field_w[i, b, p]
                end
                derivative[i, a, p] += 1im * accumulator
            end
        end
        return nothing
    end
    breakpoints = curvature_breakpoints(profile)
    tolerance = 32eps(Float64) * max(1.0, Float64(parameters.length))
    interval_edges = Float64[0.0]
    for z in steps[2:end]
        if any(b -> abs(z - b) <= tolerance, breakpoints) ||
           any(s -> abs(z - s) <= tolerance, saved) || z == last(steps)
            push!(interval_edges, z)
        end
    end
    fields = Array{ComplexF64}(undef, nt, nm, np, length(saved))
    fields[:, :, :, 1] .= initial_field
    field_w = ifft(initial_field, 1)
    save_index = 2
    for index in 1:length(interval_edges)-1
        z0, z1 = interval_edges[index], interval_edges[index + 1]
        interval_curvature[] = curvature_vector(profile, (z0 + z1) / 2)
        problem = ODEProblem(rhs!, field_w, (z0, z1))
        substeps = max(1, ceil(Int, (z1 - z0) / dz - 1e-9))
        solution = DifferentialEquations.solve(problem, method;
            adaptive=false, dt=(z1 - z0) / substeps, save_everystep=false,
            save_start=false, save_end=true)
        field_w = copy(solution.u[end])
        if save_index <= length(saved) && abs(z1 - saved[save_index]) <= tolerance
            fields[:, :, :, save_index] .= fft(field_w, 1)
            save_index += 1
        end
    end
    save_index == length(saved) + 1 ||
        error("Not every requested plane was saved.")
    bend_record = (; bend.coupling, bend.profile,
                   discretized_profile=diagnostics.profile,
                   diagnostics.step_curvature, diagnostics.neff_margin)
    return MMGNLSESolution(; z=Float64.(saved), fields, parameters,
        initial_field=copy(initial_field), dz=Float64(dz), method,
        cache=(integration_z=collect(steps), core=cache, bend=bend_record))
end
