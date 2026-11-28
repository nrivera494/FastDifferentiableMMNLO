# Full-vector finite-difference fiber modes in the transverse-H formulation of
# Fallahkhair, Li and Murphy, J. Lightwave Technol. 26, 1423 (2008) ("FLM").
#
# The stencil coefficients follow the FLM appendix as implemented in EMpy
# (MIT) and its Julia port VectorModesolver.jl (MIT, I. M. Hammond); they were
# cross-checked against that port. Field reconstruction, units, normalization,
# subpixel smoothing and derivatives are specific to this package.
#
# Conventions
#   * SI metres for x, y, wavelength and radii; beta in 1/m. Internally all
#     lengths are scaled by the fixed unit 1 µm, so the operator is O(1-100)
#     µm⁻²; the scale never depends on the geometry.
#   * Phasor convention E_phys = Re{E(x, y) exp(i beta z - i omega t)}.
#   * The returned grid `x`, `y` holds the centres of the uniform cells. Hx and
#     Hy live at the cell corners (the FLM nodes); the outermost corners carry
#     the zero-field truncation boundary. The (possibly anisotropic, subpixel
#     averaged) permittivity is constant in each cell.
#   * Fields are reconstructed at the cell centres and stored as
#     `[iy, ix, component, mode]` with components (x, y, z). Each mode carries
#     unit power, (1/2) Re ∫ (E × H*)·ẑ dA = 1 W, with the midpoint rule on the
#     same cells, so modal amplitudes are in sqrt(W).

const _VFD_C = 2.99792458e8           # m/s
const _VFD_EPS0 = 8.8541878128e-12    # F/m
const _VFD_UNIT = 1e-6                # internal length unit (m)

# Relative eigenvalue separation below which two modes are treated as one
# exactly degenerate group (symmetry pairs such as HE11 x/y agree to ~1e-14).
const _VFD_DEGENERACY_TOL = 1e-10

"""
    VectorFDGrid

Uniform cell-centred grid of the vector solver: `x`, `y` are the cell centres
(metres, increasing) and `hx`, `hy` the cell sizes. The FLM unknowns live on
the `(length(x) - 1) × (length(y) - 1)` interior cell corners.
"""
struct VectorFDGrid
    x::Vector{Float64}
    y::Vector{Float64}
    hx::Float64
    hy::Float64
end

"""
    VectorFDModes

Result of [`solve_vector_modes`](@ref).

Fields
- `x`, `y`: cell-centre coordinates (m) of the uniform field grid.
- `beta`: propagation constants (1/m), descending; `neff = beta / k0`.
- `E`, `H`: complex fields `[iy, ix, component, mode]` with components
  (x, y, z), in V/m and A/m per sqrt(W) (unit power). For a lossless guide the
  transverse components are real and the longitudinal ones imaginary.
- `eps`: relative permittivity tensor of each cell, `[iy, ix, k]` with
  `k = 1:4` for (xx, xy, yy, zz); `n = sqrt(eps_zz)`.
- `wavelength` (m), `n_core`, `n_clad`: wavelength and the core/cladding
  indices used for the eigenvalue window.
- `gram`: power Gram matrix
  `G[m, n] = (1/4) ∫ (e_m* × h_n + e_n × h_m*)·ẑ dA` (≈ identity).
- `groups`: indices of exactly degenerate groups (e.g. the HE11 x/y pair).
- `diagnostics`: residuals, Arpack counts, grid data, timings and per-mode
  longitudinal fractions (`ez_fraction`, `hz_fraction`).
"""
struct VectorFDModes{D}
    x::Vector{Float64}
    y::Vector{Float64}
    beta::Vector{Float64}
    neff::Vector{Float64}
    E::Array{ComplexF64,4}
    H::Array{ComplexF64,4}
    eps::Array{Float64,3}
    n::Matrix{Float64}
    wavelength::Float64
    n_core::Float64
    n_clad::Float64
    gram::Matrix{ComplexF64}
    groups::Vector{Vector{Int}}
    diagnostics::D
end

function Base.show(io::IO, modes::VectorFDModes)
    print(io, "VectorFDModes(", length(modes.beta), " modes, ",
          length(modes.x), "×", length(modes.y), " cells, λ = ",
          modes.wavelength, " m)")
end

# -----------------------------------------------------------------------------
# Grid

function _vfd_square_grid(half_width::Real, grid_size::Integer)
    grid_size >= 8 || throw(ArgumentError("grid_size must be at least 8 cells."))
    L = float(half_width)
    isfinite(L) && L > 0 || throw(ArgumentError("half_width must be finite and positive (metres)."))
    h = 2L / grid_size
    x = [-L + (k - 0.5) * h for k in 1:grid_size]
    return VectorFDGrid(x, copy(x), h, h)
end

_vfd_is_symmetric_square(grid::VectorFDGrid) =
    length(grid.x) == length(grid.y) && grid.hx == grid.hy &&
    isapprox(grid.x[1], -grid.x[end]; atol=1e-12 * grid.hx) &&
    isapprox(grid.y[1], -grid.y[end]; atol=1e-12 * grid.hy) &&
    isapprox(grid.x[1], grid.y[1]; atol=1e-12 * grid.hx)

# Default truncation: the least-confined requested mode decays as exp(-γ r)
# outside the core; e^{-2γ(L - a)} ≈ 6e-6 at L = a + 6/γ.
function _vfd_default_half_width(fiber::StepIndex, material, wavelength, nmodes)
    a = float(fiber.core_radius)
    V = 2pi * a * fiber.NA / wavelength
    candidates = Tuple{Float64,Int}[]
    for l in 0:max(1, ceil(Int, V) + 1)
        for u in _step_lp_roots(l, V)
            push!(candidates, (u, l == 0 ? 2 : 4))
        end
    end
    sort!(candidates; by=first)
    isempty(candidates) && return 3a
    count = 0
    u_last = candidates[end][1]
    for (u, multiplicity) in candidates
        count += multiplicity
        u_last = u
        count >= nmodes && break
    end
    w = sqrt(max(V^2 - u_last^2, 0.0))
    w = max(w, 0.3)
    return clamp(a * (1 + 6 / w), 2a, 20a)
end

function _vfd_default_half_width(fiber::GRIN, material, wavelength, nmodes)
    a = float(fiber.core_radius)
    k0 = 2pi / wavelength
    q = k0 * fiber.NA / a
    w0 = 1 / sqrt(q)
    g = 0
    while (g + 1) * (g + 2) < nmodes
        g += 1
    end
    turning = w0 * sqrt(2 * (g + 1))
    L = turning + 6 * w0
    if L > a
        gamma2 = (k0 * fiber.NA)^2 - 2 * (g + 1) * q
        gamma2 > 0 && (L = max(L, a + 6 / sqrt(gamma2)))
    end
    return clamp(L, 0.5a, 20a)
end

function _vfd_grid(fiber::Union{StepIndex,GRIN}, material, wavelength;
                   nmodes, grid_size, half_width)
    L = half_width === nothing ?
        _vfd_default_half_width(fiber, material, wavelength, nmodes) : half_width
    return _vfd_square_grid(L, grid_size)
end

function _vfd_grid(profile::IndexProfile, material, wavelength; kwargs...)
    hx = _uniform_grid_step(profile.x; name=:x)
    hy = _uniform_grid_step(profile.y; name=:y)
    return VectorFDGrid(Float64.(profile.x), Float64.(profile.y), Float64(hx), Float64(hy))
end

function _vfd_grid(model, material, wavelength; nmodes, grid_size, half_width)
    half_width === nothing && throw(ArgumentError(
        "half_width (metres) is required for a callable index profile."))
    return _vfd_square_grid(half_width, grid_size)
end

# -----------------------------------------------------------------------------
# Permittivity on the cells

"""Cell permittivity tensors `[iy, ix]` (symmetric, transverse block + zz)."""
struct _VFDPermittivity
    exx::Matrix{Float64}
    exy::Matrix{Float64}
    eyy::Matrix{Float64}
    ezz::Matrix{Float64}
    n_core::Float64
    n_clad::Float64
end

# Area of the disk of radius R (centred at the origin) inside [0, a] × [0, b],
# for a, b ≥ 0. Smooth (C¹) in R, a and b.
_vfd_circle_primitive(s, R) =
    (s * sqrt(max(R^2 - s^2, zero(s))) + R^2 * asin(clamp(s / R, -one(s), one(s)))) / 2

function _vfd_disk_quadrant(a, b, R)
    a1 = min(a, R)
    b1 = min(b, R)
    a1^2 + b1^2 <= R^2 && return a1 * b1
    s = sqrt(max(R^2 - b1^2, zero(R)))
    return b1 * s + _vfd_circle_primitive(a1, R) - _vfd_circle_primitive(s, R)
end

_vfd_disk_signed(x, y, R) = sign(x) * sign(y) * _vfd_disk_quadrant(abs(x), abs(y), R)

"""Exact area of the disk `x² + y² ≤ R²` inside the rectangle `[x0,x1]×[y0,y1]`."""
_vfd_disk_rect_area(x0, x1, y0, y1, R) =
    _vfd_disk_signed(x1, y1, R) - _vfd_disk_signed(x0, y1, R) -
    _vfd_disk_signed(x1, y0, R) + _vfd_disk_signed(x0, y0, R)

"""
Fraction of the cell centred at `(xc, yc)` with sides `hx`, `hy` that lies in
the disk of radius `R`: exactly 0 or 1 for cells entirely outside or inside,
otherwise the exact intersection area over the cell area (C¹ in R).
"""
function _vfd_disk_cell_fraction(xc, yc, hx, hy, R)
    x0, x1, y0, y1 = xc - hx / 2, xc + hx / 2, yc - hy / 2, yc + hy / 2
    nearest = hypot(clamp(zero(xc), x0, x1), clamp(zero(yc), y0, y1))
    nearest >= R && return zero(R)
    farthest = hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    farthest <= R && return one(R)
    return clamp(_vfd_disk_rect_area(x0, x1, y0, y1, R) / (hx * hy), zero(R), one(R))
end

# Kottke-Farjadpour-Johnson anisotropic average of a two-material cell with
# fill fraction f of eps1 and interface normal (nx, ny).
@inline function _vfd_kfj_tensor(f, eps1, eps2, nx, ny)
    epar = f * eps1 + (1 - f) * eps2
    eperp = 1 / (f / eps1 + (1 - f) / eps2)
    d = eperp - epar
    return epar + d * nx^2, d * nx * ny, epar + d * ny^2, epar
end

function _vfd_permittivity(fiber::StepIndex, material, wavelength, grid::VectorFDGrid;
                           smoothing::Symbol=:tensor)
    smoothing in (:tensor, :isotropic, :staircase) || throw(ArgumentError(
        "smoothing must be :tensor, :isotropic or :staircase."))
    n_core = _material_index_checked(material, wavelength)
    n_clad = _cladding_index(material, wavelength, fiber.NA)
    eps1, eps2 = n_core^2, n_clad^2
    R = float(fiber.core_radius)
    nx, ny = length(grid.x), length(grid.y)
    exx = fill(eps2, ny, nx)
    exy = zeros(ny, nx)
    eyy = fill(eps2, ny, nx)
    ezz = fill(eps2, ny, nx)
    hx, hy = grid.hx, grid.hy
    @inbounds for ix in 1:nx, iy in 1:ny
        xc, yc = grid.x[ix], grid.y[iy]
        if smoothing === :staircase
            if xc^2 + yc^2 <= R^2
                exx[iy, ix] = eyy[iy, ix] = ezz[iy, ix] = eps1
            end
            continue
        end
        f = _vfd_disk_cell_fraction(xc, yc, hx, hy, R)
        f == 0 && continue
        if f == 1
            exx[iy, ix] = eyy[iy, ix] = ezz[iy, ix] = eps1
            continue
        end
        if smoothing === :tensor
            # interface normal: radial direction at the cell centre (independent
            # of R, so the averaged tensor is as smooth in R as f)
            r = hypot(xc, yc)
            nxn, nyn = r > 0 ? (xc / r, yc / r) : (1.0, 0.0)
            exx[iy, ix], exy[iy, ix], eyy[iy, ix], ezz[iy, ix] =
                _vfd_kfj_tensor(f, eps1, eps2, nxn, nyn)
        else
            value = f * eps1 + (1 - f) * eps2
            exx[iy, ix] = eyy[iy, ix] = ezz[iy, ix] = value
        end
    end
    return _VFDPermittivity(exx, exy, eyy, ezz, n_core, n_clad)
end

function _vfd_permittivity(fiber::GRIN, material, wavelength, grid::VectorFDGrid;
                           smoothing::Symbol=:tensor)
    n_core = _material_index_checked(material, wavelength)
    n_clad = _cladding_index(material, wavelength, fiber.NA)
    a2 = float(fiber.core_radius)^2
    nx, ny = length(grid.x), length(grid.y)
    values = Matrix{Float64}(undef, ny, nx)
    @inbounds for ix in 1:nx, iy in 1:ny
        rho2 = (grid.x[ix]^2 + grid.y[iy]^2) / a2
        values[iy, ix] = n_core^2 - fiber.NA^2 * min(rho2, 1.0)
    end
    return _VFDPermittivity(values, zeros(ny, nx), copy(values), copy(values), n_core, n_clad)
end

function _vfd_isotropic_permittivity(index::AbstractMatrix)
    all(value -> isfinite(value) && value > 0, index) || throw(ArgumentError(
        "The refractive index must be finite and positive."))
    values = Float64.(index) .^ 2
    ny, nx = size(values)
    boundary = max(maximum(@view index[1, :]), maximum(@view index[end, :]),
                   maximum(@view index[:, 1]), maximum(@view index[:, end]))
    return _VFDPermittivity(values, zeros(ny, nx), copy(values), copy(values),
                            Float64(maximum(index)), Float64(boundary))
end

function _vfd_permittivity(profile::IndexProfile, material, wavelength,
                           grid::VectorFDGrid; smoothing::Symbol=:tensor)
    return _vfd_isotropic_permittivity(evaluate_index_profile(profile, material, wavelength))
end

function _vfd_permittivity(model, material, wavelength, grid::VectorFDGrid;
                           smoothing::Symbol=:tensor)
    index = [model(grid.x[ix], grid.y[iy], wavelength)
             for iy in eachindex(grid.y), ix in eachindex(grid.x)]
    eltype(index) <: Real || throw(ArgumentError(
        "The callable index profile n(x, y, λ) must return real values."))
    return _vfd_isotropic_permittivity(index)
end

# -----------------------------------------------------------------------------
# FLM stencil

# Neighbour order of the nine-point stencil: P, N, S, E, W, NE, SE, NW, SW with
# N = +y and E = +x. Cells around a node: 1 = NW, 2 = SW, 3 = SE, 4 = NE.
const _VFD_OFFSETS = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0),
                      (1, 1), (1, -1), (-1, 1), (-1, -1))

"""
    _flm_coefficients(c1, c2, c3, c4, n, s, e, w, k2)

Local FLM coefficients at one node. `cK = (exx, exy, eyx, eyy, ezz)` of cell K
(1 = NW, 2 = SW, 3 = SE, 4 = NE); `n, s, e, w` are the distances to the
neighbouring nodes and `k2 = k0²`. Returns `(axx, axy, ayx, ayy)`, each a
9-tuple in the order of `_VFD_OFFSETS`.
"""
@inline function _flm_coefficients(c1, c2, c3, c4, n, s, e, w, k2)
    exx1, exy1, eyx1, eyy1, ezz1 = c1
    exx2, exy2, eyx2, eyy2, ezz2 = c2
    exx3, exy3, eyx3, eyy3, ezz3 = c3
    exx4, exy4, eyx4, eyy4, ezz4 = c4

    ns21 = n * eyy2 + s * eyy1
    ns34 = n * eyy3 + s * eyy4
    ew14 = e * exx1 + w * exx4
    ew23 = e * exx2 + w * exx3

    axxn = ((2 * eyy4 * e - eyx4 * n) * (eyy3 / ezz4) / ns34 +
            (2 * eyy1 * w + eyx1 * n) * (eyy2 / ezz1) / ns21) / (n * (e + w))
    axxs = ((2 * eyy3 * e + eyx3 * s) * (eyy4 / ezz3) / ns34 +
            (2 * eyy2 * w - eyx2 * s) * (eyy1 / ezz2) / ns21) / (s * (e + w))
    ayye = (2 * n * exx4 - e * exy4) * exx1 / ezz4 / e / ew14 / (n + s) +
           (2 * s * exx3 + e * exy3) * exx2 / ezz3 / e / ew23 / (n + s)
    ayyw = (2 * exx1 * n + exy1 * w) * exx4 / ezz1 / w / ew14 / (n + s) +
           (2 * exx2 * s - exy2 * w) * exx3 / ezz2 / w / ew23 / (n + s)
    axxe = 2 / (e * (e + w)) +
           (eyy4 * eyx3 / ezz3 - eyy3 * eyx4 / ezz4) / (e + w) / ns34
    axxw = 2 / (w * (e + w)) +
           (eyy2 * eyx1 / ezz1 - eyy1 * eyx2 / ezz2) / (e + w) / ns21
    ayyn = 2 / (n * (n + s)) +
           (exx4 * exy1 / ezz1 - exx1 * exy4 / ezz4) / (n + s) / ew14
    ayys = 2 / (s * (n + s)) +
           (exx2 * exy3 / ezz3 - exx3 * exy2 / ezz2) / (n + s) / ew23

    axxne = +eyx4 * eyy3 / ezz4 / (e + w) / ns34
    axxse = -eyx3 * eyy4 / ezz3 / (e + w) / ns34
    axxnw = -eyx1 * eyy2 / ezz1 / (e + w) / ns21
    axxsw = +eyx2 * eyy1 / ezz2 / (e + w) / ns21

    ayyne = +exy4 * exx1 / ezz4 / (n + s) / ew14
    ayyse = -exy3 * exx2 / ezz3 / (n + s) / ew23
    ayynw = -exy1 * exx4 / ezz1 / (n + s) / ew14
    ayysw = +exy2 * exx3 / ezz2 / (n + s) / ew23

    axxp = -axxn - axxs - axxe - axxw - axxne - axxse - axxnw - axxsw +
           k2 * (n + s) * (eyy4 * eyy3 * e / ns34 + eyy1 * eyy2 * w / ns21) / (e + w)
    ayyp = -ayyn - ayys - ayye - ayyw - ayyne - ayyse - ayynw - ayysw +
           k2 * (e + w) * (exx1 * exx4 * n / ew14 + exx2 * exx3 * s / ew23) / (n + s)

    axyn = (eyy3 * eyy4 / ezz4 / ns34 - eyy2 * eyy1 / ezz1 / ns21 +
            s * (eyy2 * eyy4 - eyy1 * eyy3) / ns21 / ns34) / (e + w)
    axys = (eyy1 * eyy2 / ezz2 / ns21 - eyy4 * eyy3 / ezz3 / ns34 +
            n * (eyy2 * eyy4 - eyy1 * eyy3) / ns21 / ns34) / (e + w)
    ayxe = (exx1 * exx4 / ezz4 / ew14 - exx2 * exx3 / ezz3 / ew23 +
            w * (exx2 * exx4 - exx1 * exx3) / ew23 / ew14) / (n + s)
    ayxw = (exx3 * exx2 / ezz2 / ew23 - exx4 * exx1 / ezz1 / ew14 +
            e * (exx4 * exx2 - exx1 * exx3) / ew23 / ew14) / (n + s)

    axye = (eyy4 * (1 + eyy3 / ezz4) - eyy3 * (1 + eyy4 / ezz4)) / ns34 / (e + w) -
           (2 * eyx1 * eyy2 / ezz1 * n * w / ns21 +
            2 * eyx2 * eyy1 / ezz2 * s * w / ns21 +
            2 * eyx4 * eyy3 / ezz4 * n * e / ns34 +
            2 * eyx3 * eyy4 / ezz3 * s * e / ns34 +
            2 * eyy1 * eyy2 * (1 / ezz1 - 1 / ezz2) * w^2 / ns21) / e / (e + w)^2
    axyw = (eyy2 * (1 + eyy1 / ezz2) - eyy1 * (1 + eyy2 / ezz2)) / ns21 / (e + w) -
           (2 * eyx1 * eyy2 / ezz1 * n * e / ns21 +
            2 * eyx2 * eyy1 / ezz2 * s * e / ns21 +
            2 * eyx4 * eyy3 / ezz4 * n * w / ns34 +
            2 * eyx3 * eyy4 / ezz3 * s * w / ns34 +
            2 * eyy3 * eyy4 * (1 / ezz3 - 1 / ezz4) * e^2 / ns34) / w / (e + w)^2
    # ayxn and ayxs are the x <-> y mirror images of axye and axyw (the
    # spacing factors only matter on nonuniform grids).
    ayxn = (exx4 * (1 + exx1 / ezz4) - exx1 * (1 + exx4 / ezz4)) / ew14 / (n + s) -
           (2 * exy3 * exx2 / ezz3 * e * s / ew23 +
            2 * exy2 * exx3 / ezz2 * w * s / ew23 +
            2 * exy4 * exx1 / ezz4 * e * n / ew14 +
            2 * exy1 * exx4 / ezz1 * w * n / ew14 +
            2 * exx3 * exx2 * (1 / ezz3 - 1 / ezz2) * s^2 / ew23) / n / (n + s)^2
    ayxs = (exx2 * (1 + exx3 / ezz2) - exx3 * (1 + exx2 / ezz2)) / ew23 / (n + s) -
           (2 * exy3 * exx2 / ezz3 * e * n / ew23 +
            2 * exy2 * exx3 / ezz2 * w * n / ew23 +
            2 * exy4 * exx1 / ezz4 * e * s / ew14 +
            2 * exy1 * exx4 / ezz1 * w * s / ew14 +
            2 * exx4 * exx1 * (1 / ezz1 - 1 / ezz4) * n^2 / ew14) / s / (n + s)^2

    axyne = +eyy3 * (1 - eyy4 / ezz4) / (e + w) / ns34
    axyse = -eyy4 * (1 - eyy3 / ezz3) / (e + w) / ns34
    axynw = -eyy2 * (1 - eyy1 / ezz1) / (e + w) / ns21
    axysw = +eyy1 * (1 - eyy2 / ezz2) / (e + w) / ns21

    ayxne = +exx1 * (1 - exx4 / ezz4) / (n + s) / ew14
    ayxse = -exx2 * (1 - exx3 / ezz3) / (n + s) / ew23
    ayxnw = -exx4 * (1 - exx1 / ezz1) / (n + s) / ew14
    ayxsw = +exx3 * (1 - exx2 / ezz2) / (n + s) / ew23

    axyp = -(axyn + axys + axye + axyw + axyne + axyse + axynw + axysw) -
           k2 * (w * (n * eyx1 * eyy2 + s * eyx2 * eyy1) / ns21 +
                 e * (s * eyx3 * eyy4 + n * eyx4 * eyy3) / ns34) / (e + w)
    ayxp = -(ayxn + ayxs + ayxe + ayxw + ayxne + ayxse + ayxnw + ayxsw) -
           k2 * (n * (w * exy1 * exx4 + e * exy4 * exx1) / ew14 +
                 s * (w * exy2 * exx3 + e * exy3 * exx2) / ew23) / (n + s)

    axx = (axxp, axxn, axxs, axxe, axxw, axxne, axxse, axxnw, axxsw)
    axy = (axyp, axyn, axys, axye, axyw, axyne, axyse, axynw, axysw)
    ayx = (ayxp, ayxn, ayxs, ayxe, ayxw, ayxne, ayxse, ayxnw, ayxsw)
    ayy = (ayyp, ayyn, ayys, ayye, ayyw, ayyne, ayyse, ayynw, ayysw)
    return axx, axy, ayx, ayy
end

@inline _vfd_cell(perm::_VFDPermittivity, iy, ix) =
    (perm.exx[iy, ix], perm.exy[iy, ix], perm.exy[iy, ix], perm.eyy[iy, ix], perm.ezz[iy, ix])

"""
Assemble the FLM operator `A` (A [Hx; Hy] = β² [Hx; Hy], internal units µm⁻²)
as COO triplets in a grid-determined order. Node `(i, j)` (x index `i`, y
index `j`, both `1:n-1`) has unknown index `j + (i - 1) * (ny - 1)`; the Hy
block follows the Hx block.
"""
function _vfd_assemble(grid::VectorFDGrid, perm::_VFDPermittivity, k0;
                       pattern::Bool=true)
    nx, ny = length(grid.x), length(grid.y)
    mx, my = nx - 1, ny - 1
    M = mx * my
    hx = grid.hx / _VFD_UNIT
    hy = grid.hy / _VFD_UNIT
    k2 = k0^2
    capacity = 36 * M
    rows = pattern ? Vector{Int}(undef, capacity) : Int[]
    cols = pattern ? Vector{Int}(undef, capacity) : Int[]
    vals = Vector{Float64}(undef, capacity)
    count = 0
    @inbounds for i in 1:mx, j in 1:my
        p = j + (i - 1) * my
        c1 = _vfd_cell(perm, j + 1, i)
        c2 = _vfd_cell(perm, j, i)
        c3 = _vfd_cell(perm, j, i + 1)
        c4 = _vfd_cell(perm, j + 1, i + 1)
        axx, axy, ayx, ayy = _flm_coefficients(c1, c2, c3, c4, hy, hy, hx, hx, k2)
        for k in 1:9
            di, dj = _VFD_OFFSETS[k]
            ii, jj = i + di, j + dj
            (1 <= ii <= mx && 1 <= jj <= my) || continue
            q = jj + (ii - 1) * my
            if pattern
                rows[count + 1] = p;     cols[count + 1] = q
                rows[count + 2] = p;     cols[count + 2] = M + q
                rows[count + 3] = M + p; cols[count + 3] = q
                rows[count + 4] = M + p; cols[count + 4] = M + q
            end
            vals[count + 1] = axx[k]
            vals[count + 2] = axy[k]
            vals[count + 3] = ayx[k]
            vals[count + 4] = ayy[k]
            count += 4
        end
    end
    if pattern
        resize!(rows, count)
        resize!(cols, count)
    end
    resize!(vals, count)
    return rows, cols, vals, 2M
end

# -----------------------------------------------------------------------------
# Shift-invert eigen solve

# (A - σ I)^{-1} (or its transpose) as an Arpack operator.
struct _VFDShiftInvert{F} <: AbstractMatrix{Float64}
    factor::F
    n::Int
    transposed::Bool
end

Base.size(op::_VFDShiftInvert) = (op.n, op.n)
Base.getindex(::_VFDShiftInvert, ::Int, ::Int) =
    throw(ArgumentError("_VFDShiftInvert is a linear operator without entries."))
Base.show(io::IO, op::_VFDShiftInvert) = print(io, "_VFDShiftInvert(", op.n, ")")
Base.show(io::IO, ::MIME"text/plain", op::_VFDShiftInvert) = show(io, op)
LinearAlgebra.issymmetric(::_VFDShiftInvert) = false
LinearAlgebra.ishermitian(::_VFDShiftInvert) = false
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_VFDShiftInvert,
                            x::AbstractVector{Float64})
    op.transposed ? ldiv!(y, transpose(op.factor), x) : ldiv!(y, op.factor, x)
    return y
end

function _vfd_start_vector(n, seed)
    rng = Random.Xoshiro(seed)
    return rand(rng, n) .- 0.5
end

# Real representative of an eigenvector of a real matrix with a real
# eigenvalue (the Arpack vector is real up to a global phase).
function _vfd_realify(v::AbstractVector)
    s = sum(z -> z^2, v)
    phase = abs(s) > 0 ? cis(-angle(s) / 2) : one(ComplexF64)
    w = v .* phase
    real_part = real.(w)
    scale = norm(real_part)
    scale > 0 || throw(ErrorException("Degenerate (zero) Arpack eigenvector."))
    return real_part ./ scale, norm(imag.(w)) / norm(w)
end

function _vfd_arpack(F, n, nev; transposed, tol, maxiter, ncv, seed)
    op = _VFDShiftInvert(F, n, transposed)
    ncv_used = min(n, max(ncv === nothing ? 2nev + 2 : Int(ncv), nev + 2, 24))
    mu, vectors, nconv, niter, _, _ = Arpack.eigs(
        op; nev=nev, ncv=ncv_used, which=:LM, tol=tol, maxiter=maxiter,
        v0=_vfd_start_vector(n, seed))
    return mu, vectors, nconv, niter
end

# Clusters of (relative) eigenvalue distance ≤ tol among descending values.
function _vfd_groups(eta::AbstractVector{<:Real}, tol)
    groups = Vector{Int}[]
    for k in eachindex(eta)
        if !isempty(groups) &&
           abs(eta[k] - eta[groups[end][end]]) <= tol * max(abs(eta[k]), abs(eta[groups[end][end]]))
            push!(groups[end], k)
        else
            push!(groups, [k])
        end
    end
    return groups
end

# 90° rotation of a node vector on a symmetric square grid:
# H'(r) = R H(R⁻¹ r), H'_x(i, j) = -H_y(j, N - i), H'_y(i, j) = H_x(j, N - i).
function _vfd_rotate_nodes(r::AbstractVector, m::Int)
    M = m * m
    out = similar(r)
    N = m + 1
    @inbounds for i in 1:m, j in 1:m
        p = j + (i - 1) * m
        src = (N - i) + (j - 1) * m      # node (j, N - i)
        out[p] = -r[M + src]
        out[M + p] = r[src]
    end
    return out
end

# Add missing partners of symmetry-degenerate pairs (E irreps of C4v) that a
# single-vector Krylov run may miss, using the exact 90° rotation of the grid.
function _vfd_complete_partners(eta, R, A, grid, tol)
    _vfd_is_symmetric_square(grid) || return 0, eta, R
    m = length(grid.x) - 1
    added = 0
    groups = _vfd_groups(eta, tol)
    for group in groups
        length(group) == 1 || continue
        k = group[1]
        rotated = _vfd_rotate_nodes(@view(R[:, k]), m)
        residual = norm(A * rotated .- eta[k] .* rotated) / (abs(eta[k]) * norm(rotated))
        residual < 1e-8 || continue
        parallel = abs(dot(rotated, @view R[:, k])) / (norm(rotated) * norm(@view R[:, k]))
        parallel < 1 - 1e-6 || continue
        # Orthogonalize against the found vector and append.
        partner = rotated .- dot(@view(R[:, k]), rotated) .* @view(R[:, k]) ./ dot(@view(R[:, k]), @view(R[:, k]))
        partner ./= norm(partner)
        push!(eta, eta[k])
        R = hcat(R, partner)
        added += 1
    end
    if added > 0
        order = sortperm(eta; rev=true)
        return added, eta[order], R[:, order]
    end
    return 0, eta, R
end

# Mirror x -> -x of a node vector on a grid symmetric about x = 0. H is axial:
# H'_x(x, y) = H_x(-x, y), H'_y(x, y) = -H_y(-x, y).
function _vfd_mirror_x_nodes(r::AbstractVector, mx::Int, my::Int)
    M = mx * my
    out = similar(r)
    @inbounds for i in 1:mx, j in 1:my
        p = j + (i - 1) * my
        src = j + (mx - i) * my
        out[p] = r[src]
        out[M + p] = -r[M + src]
    end
    return out
end

# Basis of an exactly degenerate group (columns of V mix the group members).
# On mirror-symmetric grids the members are made x-mirror eigenvectors
# (parity -1, the x-like HE11 partner, first); otherwise the basis
# diagonalizes ∫(|e_x|² - |e_y|²). The result is power-orthonormal.
function _vfd_group_gauge(Rg, Eg, Hg, grid, area, mirror_symmetric)
    k = size(Rg, 2)
    V = nothing
    if mirror_symmetric
        mx, my = length(grid.x) - 1, length(grid.y) - 1
        PR = similar(Rg)
        for c in 1:k
            PR[:, c] = _vfd_mirror_x_nodes(@view(Rg[:, c]), mx, my)
        end
        S = transpose(Rg) * Rg
        T = transpose(Rg) * PR
        decomposition = eigen(Symmetric((T .+ T') ./ 2), Symmetric((S .+ S') ./ 2))
        parities = decomposition.values
        if maximum(abs.(abs.(parities) .- 1)) < 1e-6 && minimum(parities) < 0 < maximum(parities)
            V = decomposition.vectors[:, sortperm(parities)]
        end
    end
    if V === nothing
        G = real.(_vfd_gram(Eg, Hg, area))
        Ex = reshape(Eg[:, :, 1, :], :, k)
        Ey = reshape(Eg[:, :, 2, :], :, k)
        Q = real.(adjoint(Ex) * Ex .- adjoint(Ey) * Ey) .* area
        decomposition = eigen(Symmetric((Q .+ Q') ./ 2), Symmetric((G .+ G') ./ 2))
        V = decomposition.vectors[:, sortperm(decomposition.values; rev=true)]
    end
    # Power-orthonormalize within the (exact) eigenspace.
    Emixed = reshape(reshape(Eg, :, k) * V, size(Eg))
    Hmixed = reshape(reshape(Hg, :, k) * V, size(Hg))
    G = real.(_vfd_gram(Emixed, Hmixed, area))
    return V * inv(sqrt(Symmetric((G .+ G') ./ 2)))
end

# Left eigenvectors of the kept groups by inverse iteration with a shift next
# to the group (used when the transposed Arpack run misses part of a group).
function _vfd_left_inverse_iteration(A, eta_group, start)
    shift = eta_group * (1 + 1e-9) + 1e-12
    F = lu(A - shift * I)
    X = Matrix(qr(start).Q)[:, 1:size(start, 2)]
    for _ in 1:4
        Y = similar(X)
        for c in axes(X, 2)
            Y[:, c] = transpose(F) \ X[:, c]
        end
        X = Matrix(qr(Y).Q)[:, 1:size(Y, 2)]
    end
    return X
end

# -----------------------------------------------------------------------------
# Field reconstruction at the cell centres

"""
Reconstruct (E, H) at the cell centres from a real node vector `r`
(`[Hx; Hy]` at interior nodes), `beta` in µm⁻¹ and the wavelength in metres.
Returns `(ny, nx, 3)` arrays; H keeps the (arbitrary) scale of `r` and E is in
the matching SI units (V/m for H in A/m).
"""
function _vfd_fields(grid::VectorFDGrid, perm::_VFDPermittivity, r::AbstractVector{<:Real},
                     beta, wavelength; hz_correction::Bool=true)
    nx, ny = length(grid.x), length(grid.y)
    mx, my = nx - 1, ny - 1
    M = mx * my
    hx = grid.hx / _VFD_UNIT
    hy = grid.hy / _VFD_UNIT
    k2 = (2pi / (wavelength / _VFD_UNIT))^2
    Hxn = zeros(ny + 1, nx + 1)
    Hyn = zeros(ny + 1, nx + 1)
    @inbounds for i in 1:mx, j in 1:my
        p = j + (i - 1) * my
        Hxn[j + 1, i + 1] = r[p]
        Hyn[j + 1, i + 1] = r[M + p]
    end
    # Transverse divergence at the nodes; Hz = (i/β) div. ∂x Hx is continuous
    # across an x-normal interface but ∂²x Hx jumps by -k0² [ε] Hx there, which
    # biases the central difference by (h/4)[∂²x Hx]; remove that bias with the
    # east/west (north/south) cell averages around the node.
    divn = zeros(ny + 1, nx + 1)
    @inbounds for i in 1:mx, j in 1:my
        value = (Hxn[j + 1, i + 2] - Hxn[j + 1, i]) / (2hx) +
                (Hyn[j + 2, i + 1] - Hyn[j, i + 1]) / (2hy)
        if hz_correction
            east = (perm.eyy[j, i + 1] + perm.eyy[j + 1, i + 1]) / 2
            west = (perm.eyy[j, i] + perm.eyy[j + 1, i]) / 2
            north = (perm.exx[j + 1, i] + perm.exx[j + 1, i + 1]) / 2
            south = (perm.exx[j, i] + perm.exx[j, i + 1]) / 2
            value += (hx / 4) * k2 * (east - west) * Hxn[j + 1, i + 1] +
                     (hy / 4) * k2 * (north - south) * Hyn[j + 1, i + 1]
        end
        divn[j + 1, i + 1] = value
    end
    omega = 2pi * _VFD_C / wavelength
    pref = 1 / (omega * _VFD_EPS0 * _VFD_UNIT)
    E = zeros(ComplexF64, ny, nx, 3)
    H = zeros(ComplexF64, ny, nx, 3)
    @inbounds for kx in 1:nx, ky in 1:ny
        # corners (i0, j0) = (kx-1, ky-1) ... stored at [j + 1, i + 1]
        h00x, h10x, h01x, h11x = Hxn[ky, kx], Hxn[ky, kx + 1], Hxn[ky + 1, kx], Hxn[ky + 1, kx + 1]
        h00y, h10y, h01y, h11y = Hyn[ky, kx], Hyn[ky, kx + 1], Hyn[ky + 1, kx], Hyn[ky + 1, kx + 1]
        d00, d10, d01, d11 = divn[ky, kx], divn[ky, kx + 1], divn[ky + 1, kx], divn[ky + 1, kx + 1]
        hxc = (h00x + h10x + h01x + h11x) / 4
        hyc = (h00y + h10y + h01y + h11y) / 4
        dxHx = (h10x + h11x - h00x - h01x) / (2hx)
        dyHx = (h01x + h11x - h00x - h10x) / (2hy)
        dxHy = (h10y + h11y - h00y - h01y) / (2hx)
        dyHy = (h01y + h11y - h00y - h10y) / (2hy)
        dxDiv = (d10 + d11 - d00 - d01) / (2hx)
        dyDiv = (d01 + d11 - d00 - d10) / (2hy)
        # ∇_β × H = (i cx, i cy, cz) with Hz = (i/β) div
        cx = dyDiv / beta - beta * hyc
        cy = beta * hxc - dxDiv / beta
        cz = dxHy - dyHx
        exx, exy, eyy, ezz = perm.exx[ky, kx], perm.exy[ky, kx], perm.eyy[ky, kx], perm.ezz[ky, kx]
        det = exx * eyy - exy^2
        # E = (i/(ω ε0)) ε⁻¹ (∇_β × H)
        E[ky, kx, 1] = -pref * (eyy * cx - exy * cy) / det
        E[ky, kx, 2] = -pref * (exx * cy - exy * cx) / det
        E[ky, kx, 3] = im * pref * cz / ezz
        H[ky, kx, 1] = hxc
        H[ky, kx, 2] = hyc
        H[ky, kx, 3] = im * (dxHx + dyHy) / beta
    end
    return E, H
end

_vfd_cell_area(grid::VectorFDGrid) = grid.hx * grid.hy

function _vfd_power(E, H, area)
    total = zero(ComplexF64)
    @inbounds for idx in CartesianIndices(axes(E)[1:2])
        total += E[idx, 1] * conj(H[idx, 2]) - E[idx, 2] * conj(H[idx, 1])
    end
    return real(total) * area / 2
end

"""
    vector_mode_gram(modes)

Power Gram matrix `G[m, n] = (1/4) ∫ (e_m* × h_n + e_n × h_m*)·ẑ dA` of the
returned modes (midpoint rule on the cells). It equals the identity for
power-normalized, mutually orthogonal modes.
"""
vector_mode_gram(modes::VectorFDModes) =
    _vfd_gram(modes.E, modes.H, (modes.x[2] - modes.x[1]) * (modes.y[2] - modes.y[1]))

function _vfd_gram(E::AbstractArray{<:Number,4}, H::AbstractArray{<:Number,4}, area)
    ny, nx, _, nm = size(E)
    Ex = reshape(E[:, :, 1, :], :, nm)
    Ey = reshape(E[:, :, 2, :], :, nm)
    Hx = reshape(H[:, :, 1, :], :, nm)
    Hy = reshape(H[:, :, 2, :], :, nm)
    # P[m, n] = Σ (e_m* × h_n)·ẑ = Σ conj(Ex_m) Hy_n - conj(Ey_m) Hx_n
    P = adjoint(Ex) * Hy .- adjoint(Ey) * Hx
    # S[m, n] = Σ (e_n × h_m*)·ẑ = Σ Ex_n conj(Hy_m) - Ey_n conj(Hx_m)
    S = adjoint(Hy) * Ex .- adjoint(Hx) * Ey
    return (P .+ S) .* (area / 4)
end

# -----------------------------------------------------------------------------
# Main solve

function _vfd_check_wavelength(wavelength)
    isfinite(wavelength) && wavelength > 0 || throw(ArgumentError(
        "wavelength must be finite and positive (metres)."))
    return Float64(wavelength)
end

"""Solver state kept for implicit derivatives."""
struct _VFDState{FB,MT}
    fiber::FB
    material::MT
    wavelength::Float64
    grid::VectorFDGrid
    smoothing::Symbol
    rows::Vector{Int}
    cols::Vector{Int}
    n::Int
    A::SparseMatrixCSC{Float64,Int}
    eta::Vector{Float64}          # kept eigenvalues (µm⁻²), descending
    R::Matrix{Float64}            # right eigenvectors
    L::Matrix{Float64}            # left eigenvectors (empty if not computed)
    groups::Vector{Vector{Int}}   # exact-degeneracy groups over 1:length(eta)
    nmodes::Int
end

function _vfd_solve(fiber, material, wavelength;
                    nmodes::Integer=6, grid_size::Integer=160, half_width=nothing,
                    padding=nothing, tol::Real=1e-13, maxiter::Integer=1000,
                    ncv=nothing, smoothing::Symbol=:tensor, left::Bool=false,
                    seed::Integer=20081423, degeneracy_tol::Real=_VFD_DEGENERACY_TOL,
                    symmetry_completion::Bool=true, hz_correction::Bool=true,
                    orthogonalize::Bool=false)
    t_start = time()
    nmodes >= 1 || throw(ArgumentError("nmodes must be positive."))
    wavelength = _vfd_check_wavelength(wavelength)
    grid = _vfd_grid(fiber, material, wavelength; nmodes, grid_size, half_width)
    perm = _vfd_permittivity(fiber, material, wavelength, grid; smoothing)
    k0 = 2pi / (wavelength / _VFD_UNIT)
    rows, cols, vals, n = _vfd_assemble(grid, perm, k0)
    A = sparse(rows, cols, vals, n, n)
    sigma = (k0 * perm.n_core)^2
    eta_cut = (k0 * perm.n_clad)^2
    t_assembled = time()
    F = lu(A - sigma * I)
    t_factor = time()

    pad = padding === nothing ? max(4, cld(nmodes, 4)) : Int(padding)
    nev = min(nmodes + pad, n - 2)
    eta_kept = Float64[]
    R = zeros(n, 0)
    nconv = niter = 0
    imag_right = 0.0
    added = 0
    guided_total = 0
    nkeep = 0
    attempts = 4
    for attempt in 1:attempts
        mu, vectors, nconv, niter = _vfd_arpack(F, n, nev; transposed=false, tol, maxiter,
                                                 ncv, seed)
        nconv >= nev || throw(ErrorException(
            "Arpack converged $nconv of $nev eigenpairs; raise maxiter or ncv."))
        eta_all = sigma .+ 1 ./ mu
        order = sortperm(real.(eta_all); rev=true)
        guided = [k for k in order if real(eta_all[k]) > eta_cut &&
                  abs(imag(eta_all[k])) <= 1e-8 * abs(eta_all[k])]
        eta_g = real.(eta_all[guided])
        Rg = zeros(n, length(guided))
        imag_right = 0.0
        for (c, k) in enumerate(guided)
            Rg[:, c], leak = _vfd_realify(@view vectors[:, k])
            imag_right = max(imag_right, leak)
        end
        added = 0
        if symmetry_completion && fiber isa Union{StepIndex,GRIN}
            added, eta_g, Rg = _vfd_complete_partners(eta_g, Rg, A, grid, degeneracy_tol)
        end
        guided_total = length(eta_g)
        all_guided = length(guided) == length(mu)
        groups_g = _vfd_groups(eta_g, degeneracy_tol)
        # Keep the requested modes and complete the group of the last one.
        nkeep = 0
        for group in groups_g
            nkeep >= nmodes && break
            nkeep = group[end]
        end
        if guided_total < nmodes || (all_guided && nkeep >= length(eta_g))
            # All returned eigenvalues are guided: more guided modes (or the
            # rest of the last group) may lie beyond the Arpack window.
            if all_guided && nev < n - 2 && attempt < attempts
                nev = min(n - 2, nev + max(pad, 4))
                continue
            end
            guided_total < nmodes && throw(ArgumentError(
                "Only $guided_total guided vector modes were found " *
                "(beta > k0 n_clad); requested $nmodes."))
        end
        eta_kept = eta_g[1:nkeep]
        R = Rg[:, 1:nkeep]
        break
    end
    isempty(eta_kept) && throw(ErrorException("The vector mode solve did not converge."))
    groups = _vfd_groups(eta_kept, degeneracy_tol)
    t_eigs = time()

    # Left eigenvectors for implicit derivatives.
    L = zeros(n, 0)
    left_fallback = 0
    left_residual = NaN
    if left
        mu_l, vectors_l, _, _ = _vfd_arpack(F, n, nev; transposed=true, tol, maxiter, ncv, seed)
        eta_l = real.(sigma .+ 1 ./ mu_l)
        L = zeros(n, length(eta_kept))
        used = falses(length(eta_l))
        for group in groups
            lo = minimum(eta_kept[group])
            hi = maximum(eta_kept[group])
            window = 1e-9 * abs(hi) + (hi - lo)
            matches = [k for k in eachindex(eta_l) if !used[k] &&
                       lo - window <= eta_l[k] <= hi + window]
            if length(matches) == length(group)
                for (c, k) in zip(group, matches)
                    L[:, c], _ = _vfd_realify(@view vectors_l[:, k])
                    used[k] = true
                end
            else
                L[:, group] = _vfd_left_inverse_iteration(A, sum(eta_kept[group]) / length(group),
                                                          R[:, group])
                left_fallback += 1
            end
        end
        left_residual = maximum(
            norm(transpose(A) * L[:, k] .- eta_kept[k] .* L[:, k]) / (abs(eta_kept[k]) * norm(L[:, k]))
            for k in eachindex(eta_kept))
    end
    t_left = time()

    # Fields, power normalization and the gauge of degenerate groups.
    area = _vfd_cell_area(grid)
    nx, ny = length(grid.x), length(grid.y)
    K = length(eta_kept)
    beta_um = sqrt.(eta_kept)
    Eall = zeros(ComplexF64, ny, nx, 3, K)
    Hall = zeros(ComplexF64, ny, nx, 3, K)
    for k in 1:K
        Ek, Hk = _vfd_fields(grid, perm, @view(R[:, k]), beta_um[k], wavelength; hz_correction)
        P = _vfd_power(Ek, Hk, area)
        P > 0 || throw(ErrorException("Mode $k carries non-positive power ($P W)."))
        scale = 1 / sqrt(P)
        Eall[:, :, :, k] .= Ek .* scale
        Hall[:, :, :, k] .= Hk .* scale
        R[:, k] .*= scale
    end
    mirror_symmetric = fiber isa Union{StepIndex,GRIN} && _vfd_is_symmetric_square(grid)
    for group in groups
        length(group) > 1 || continue
        V = _vfd_group_gauge(R[:, group], Eall[:, :, :, group], Hall[:, :, :, group],
                             grid, area, mirror_symmetric)
        Eg = Eall[:, :, :, group]
        Hg = Hall[:, :, :, group]
        Rg = R[:, group]
        for (c, k) in enumerate(group)
            Eall[:, :, :, k] .= sum(Eg[:, :, :, m] .* V[m, c] for m in eachindex(group))
            Hall[:, :, :, k] .= sum(Hg[:, :, :, m] .* V[m, c] for m in eachindex(group))
            R[:, k] = Rg * V[:, c]
        end
    end
    # Sign: the largest transverse electric component is positive.
    for k in 1:K
        transverse = @view Eall[:, :, 1:2, k]
        peak = transverse[argmax(abs.(transverse))]
        if real(peak) < 0
            Eall[:, :, :, k] .*= -1
            Hall[:, :, :, k] .*= -1
            R[:, k] .*= -1
        end
    end

    E = Eall[:, :, :, 1:nmodes]
    H = Hall[:, :, :, 1:nmodes]
    gram = _vfd_gram(E, H, area)
    gram_eigenvectors = copy(gram)
    if orthogonalize
        # Symmetric (Löwdin) orthonormalization in the power pairing. The
        # returned fields are then no longer exact discrete eigenvectors; the
        # mixing is of the size of the reported eigenvector Gram error.
        T = inv(sqrt(Hermitian((gram .+ gram') ./ 2)))
        E = reshape(reshape(E, :, nmodes) * T, size(E))
        H = reshape(reshape(H, :, nmodes) * T, size(H))
        gram = _vfd_gram(E, H, area)
    end
    beta = beta_um[1:nmodes] ./ _VFD_UNIT
    neff = beta_um[1:nmodes] ./ k0
    residual_right = [norm(A * R[:, k] .- eta_kept[k] .* R[:, k]) /
                      (abs(eta_kept[k]) * norm(R[:, k])) for k in 1:nmodes]
    ez_fraction = [sum(abs2, @view E[:, :, 3, k]) / sum(abs2, @view E[:, :, :, k]) for k in 1:nmodes]
    hz_fraction = [sum(abs2, @view H[:, :, 3, k]) / sum(abs2, @view H[:, :, :, k]) for k in 1:nmodes]
    eps = cat(perm.exx, perm.exy, perm.eyy, perm.ezz; dims=3)
    out_groups = [filter(<=(nmodes), group) for group in groups if group[1] <= nmodes]
    group_cut = any(group -> group[1] <= nmodes < group[end], groups)
    t_end = time()
    diagnostics = (
        grid_size=(nx, ny), half_width=(grid.x[end] + grid.hx / 2, grid.y[end] + grid.hy / 2),
        cell_size=(grid.hx, grid.hy), unknowns=n, nonzeros=nnz(A), sigma=sigma,
        smoothing=smoothing, nev=nev, arpack_nconv=nconv, arpack_niter=niter,
        guided_found=guided_total, symmetry_partners_added=added,
        residual_right=residual_right, residual_left=left_residual,
        left_fallback_groups=left_fallback, eigvec_imag_fraction=imag_right,
        gram_error=maximum(abs.(gram - I)),
        eigenvector_gram_error=maximum(abs.(gram_eigenvectors - I)),
        orthogonalized=orthogonalize, group_cut=group_cut,
        guidance_margin=(neff .- perm.n_clad),
        ez_fraction=ez_fraction, hz_fraction=hz_fraction,
        time_assemble=t_assembled - t_start, time_factor=t_factor - t_assembled,
        time_eigs=t_eigs - t_factor, time_left=t_left - t_eigs,
        time_fields=t_end - t_left, time_total=t_end - t_start)
    modes = VectorFDModes(copy(grid.x), copy(grid.y), beta, neff, E, H, eps,
                          sqrt.(perm.ezz), wavelength, perm.n_core, perm.n_clad,
                          gram, out_groups, diagnostics)
    state = _VFDState(fiber, material, wavelength, grid, smoothing, rows, cols, n, A,
                      eta_kept, R, L, groups, Int(nmodes))
    return modes, state
end

"""
    solve_vector_modes(fiber, material, wavelength; nmodes=6, grid_size=160,
                       half_width=nothing, smoothing=:tensor, padding=nothing,
                       tol=1e-13, maxiter=1000, ncv=nothing,
                       orthogonalize=false, hz_correction=true) -> VectorFDModes

Full-vector guided modes of a `StepIndex`, `GRIN` or `IndexProfile` fiber, or
of a callable `n(x, y, λ)` (metres; pass `material=nothing` and `half_width`),
at one wavelength (metres), with the transverse-H finite-difference method of
Fallahkhair, Li and Murphy (2008).

- The square domain `[-half_width, half_width]²` is divided into
  `grid_size × grid_size` uniform cells; fields are returned at the cell
  centres. Hx = Hy = 0 on the outer boundary (distant truncation, not a
  physical wall). By default `half_width` follows the slowest cladding decay
  of the requested modes (scalar estimate). An `IndexProfile` supplies its own
  grid (its samples are taken as cell values).
- Step-index cells cut by the core boundary use the anisotropic
  Kottke-Farjadpour-Johnson average with exact circle/cell intersection
  fractions (`smoothing=:tensor`, smooth in the core radius); `:isotropic`
  (volume average) and `:staircase` are available for comparison.
- Modes satisfy `A [Hx; Hy] = β² [Hx; Hy]`; the `nmodes` largest guided
  eigenvalues (β > k0 n_clad) are found with Arpack shift-invert around
  `(k0 n_core)²` and sorted by β (descending). Exactly degenerate groups are
  completed (using the 90° grid symmetry for circular fibers if a Krylov run
  missed a partner) and made x-mirror eigenvectors (parity -1 first, i.e. the
  x-polarized HE11 before the y-polarized one) on symmetric grids, otherwise
  diagonalized by `∫(|e_x|² - |e_y|²)`, and power-orthonormalized.
- Each mode is normalized to unit power, `(1/2) Re ∫ (E × H*)·ẑ dA = 1`.
  `Hz = (i/β)(∂x Hx + ∂y Hy)` is formed at the nodes (central differences,
  with the interface jump of `∂²Hx/∂x²` removed when `hz_correction=true`),
  and `E = (i/(ω ε0)) ε⁻¹ ∇_β × H` at the cell centres.
- The discrete operator is not self-adjoint, so distinct modes are power
  orthogonal only to discretization accuracy; nearly degenerate modes of the
  same symmetry class (e.g. EH11/HE31) can overlap at the 1e-3 to 1e-2 level
  (`diagnostics.eigenvector_gram_error`). `orthogonalize=true` applies a
  symmetric (Löwdin) orthonormalization to the returned fields.

The grid is fixed by `grid_size` and `half_width`; derivatives
([`vector_mode_derivatives`](@ref), [`vector_mode_betas`](@ref)) hold it fixed,
so pass `half_width` explicitly when comparing with finite differences.
"""
function solve_vector_modes(fiber, material, wavelength; kwargs...)
    modes, _ = _vfd_solve(fiber, material, wavelength; kwargs...)
    return modes
end

# -----------------------------------------------------------------------------
# Implicit derivatives

_vfd_with(fiber::StepIndex; core_radius=fiber.core_radius, NA=fiber.NA) =
    StepIndex{Float64}(Float64(fiber.lambda0), Float64(core_radius), Float64(NA))
_vfd_with(fiber::GRIN; core_radius=fiber.core_radius, NA=fiber.NA) =
    GRIN{Float64}(Float64(fiber.lambda0), Float64(core_radius), Float64(NA))

function _vfd_values(fiber, material, wavelength, grid, smoothing)
    perm = _vfd_permittivity(fiber, material, wavelength, grid; smoothing)
    k0 = 2pi / (wavelength / _VFD_UNIT)
    _, _, vals, _ = _vfd_assemble(grid, perm, k0; pattern=false)
    return vals
end

# Central difference of the assembled operator with respect to one parameter
# at a fixed grid and sparsity pattern (units: µm⁻² per SI parameter unit).
function _vfd_operator_derivative(state::_VFDState, parameter::Symbol; step=1e-6)
    fiber, material, wavelength = state.fiber, state.material, state.wavelength
    if parameter === :wavelength
        h = step * wavelength
        plus = _vfd_values(fiber, material, wavelength + h, state.grid, state.smoothing)
        minus = _vfd_values(fiber, material, wavelength - h, state.grid, state.smoothing)
    elseif parameter === :core_radius
        fiber isa Union{StepIndex,GRIN} || throw(ArgumentError(
            "core_radius derivatives require a StepIndex or GRIN fiber."))
        h = step * fiber.core_radius
        plus = _vfd_values(_vfd_with(fiber; core_radius=fiber.core_radius + h), material,
                           wavelength, state.grid, state.smoothing)
        minus = _vfd_values(_vfd_with(fiber; core_radius=fiber.core_radius - h), material,
                            wavelength, state.grid, state.smoothing)
    elseif parameter === :NA
        fiber isa Union{StepIndex,GRIN} || throw(ArgumentError(
            "NA derivatives require a StepIndex or GRIN fiber."))
        h = step * fiber.NA
        plus = _vfd_values(_vfd_with(fiber; NA=fiber.NA + h), material, wavelength,
                           state.grid, state.smoothing)
        minus = _vfd_values(_vfd_with(fiber; NA=fiber.NA - h), material, wavelength,
                            state.grid, state.smoothing)
    else
        throw(ArgumentError("Unknown parameter $parameter (use :core_radius, :NA or :wavelength)."))
    end
    return sparse(state.rows, state.cols, (plus .- minus) ./ (2h), state.n, state.n)
end

"""
dη for every kept mode given dA. Exactly degenerate groups use the eigenvalues
of `(Lᵀ dA R)(Lᵀ R)⁻¹` (sorted descending, the right derivative of the sorted
eigenvalues); simple modes use `ℓᵀ dA r / ℓᵀ r`. Also returns, per group, the
spread of the group eigenvalues.
"""
function _vfd_eta_derivative(state::_VFDState, dA)
    isempty(state.L) && throw(ArgumentError("Left eigenvectors were not computed."))
    deta = zeros(length(state.eta))
    spread = zeros(length(state.groups))
    dAR = dA * state.R
    for (g, group) in enumerate(state.groups)
        Lg = state.L[:, group]
        Mg = (transpose(Lg) * dAR[:, group]) / (transpose(Lg) * state.R[:, group])
        if length(group) == 1
            deta[group[1]] = Mg[1, 1]
        else
            values = eigvals(Mg)
            values = sort(real.(values); rev=true)
            deta[group] = values
            spread[g] = (values[1] - values[end])
        end
    end
    return deta, spread
end

function _vfd_beta_derivatives(state::_VFDState, parameters; step=1e-6)
    beta_um = sqrt.(state.eta)
    out = Dict{Symbol,Vector{Float64}}()
    spreads = Dict{Symbol,Vector{Float64}}()
    for parameter in parameters
        dA = _vfd_operator_derivative(state, parameter; step)
        deta, spread = _vfd_eta_derivative(state, dA)
        # β [1/m] = sqrt(η [µm⁻²]) / 1 µm
        out[parameter] = (deta ./ (2 .* beta_um))[1:state.nmodes] ./ _VFD_UNIT
        spreads[parameter] = spread
    end
    return out, spreads
end

"""
    vector_mode_derivatives(fiber, material, wavelength; kwargs...)

Propagation constants and their implicit derivatives with respect to
`core_radius` (1/m per m), `NA` (1/m) and `wavelength` (1/m per m) at a fixed
grid, with the same keywords as [`solve_vector_modes`](@ref). For `A r = η r`
with left eigenvector `ℓ` (`Aᵀ ℓ = η ℓ`), `dη = ℓᵀ (dA) r / (ℓᵀ r)` and
`dβ = dη / (2β)`; `dA` is a central difference of the assembled sparse matrix
(relative step `derivative_step`, default `1e-6`). Exactly degenerate groups
(HE11 x/y, ...) use degenerate perturbation theory, the eigenvalues of
`(Lᵀ dA R)(Lᵀ R)⁻¹`; for the symmetry-preserving parameters here the group
moves together and `group_spread` (≈ 0) reports the splitting rate.

Returns `(; beta, dbeta_dcore_radius, dbeta_dNA, dbeta_dwavelength, modes,
group_spread)`; the radius and NA entries are `nothing` for profiles without
those parameters.
"""
function vector_mode_derivatives(fiber, material, wavelength; derivative_step=1e-6, kwargs...)
    modes, state = _vfd_solve(fiber, material, wavelength; left=true, kwargs...)
    parameters = fiber isa Union{StepIndex,GRIN} ? (:core_radius, :NA, :wavelength) : (:wavelength,)
    derivatives, spreads = _vfd_beta_derivatives(state, parameters; step=derivative_step)
    return (beta=modes.beta,
            dbeta_dcore_radius=get(derivatives, :core_radius, nothing),
            dbeta_dNA=get(derivatives, :NA, nothing),
            dbeta_dwavelength=derivatives[:wavelength],
            modes=modes,
            group_spread=spreads)
end

# -----------------------------------------------------------------------------
# Differentiable propagation constants

"""
    vector_mode_betas(fiber, material, wavelength; kwargs...) -> Vector{Float64}

Propagation constants (1/m, descending) of [`solve_vector_modes`](@ref). For
`StepIndex` and `GRIN` fibers a ChainRulesCore `rrule` differentiates them with
respect to `fiber.core_radius`, `fiber.NA` and `wavelength` by implicit
differentiation of the eigenproblem at a fixed grid (pass `half_width`);
`fiber.lambda0` does not enter the solve and gets a zero tangent.
"""
vector_mode_betas(fiber::Union{StepIndex,GRIN}, material, wavelength; kwargs...) =
    _vfd_betas(_vfd_kind(fiber), fiber.lambda0, fiber.core_radius, fiber.NA,
               material, wavelength; kwargs...)

vector_mode_betas(fiber, material, wavelength; kwargs...) =
    solve_vector_modes(fiber, material, wavelength; kwargs...).beta

_vfd_kind(::StepIndex) = :step_index
_vfd_kind(::GRIN) = :grin

function _vfd_build(kind::Symbol, lambda0, core_radius, NA)
    kind === :step_index && return StepIndex(; lambda0=lambda0, core_radius=core_radius, NA=NA)
    kind === :grin && return GRIN(; lambda0=lambda0, core_radius=core_radius, NA=NA)
    throw(ArgumentError("Unknown fiber kind $kind."))
end

function _vfd_betas(kind::Symbol, lambda0, core_radius, NA, material, wavelength;
                    derivative_step=1e-6, kwargs...)
    fiber = _vfd_build(kind, lambda0, core_radius, NA)
    modes, _ = _vfd_solve(fiber, material, wavelength; kwargs...)
    return modes.beta
end

function ChainRulesCore.rrule(::typeof(_vfd_betas), kind::Symbol, lambda0, core_radius, NA,
                              material, wavelength; derivative_step=1e-6, kwargs...)
    fiber = _vfd_build(kind, lambda0, core_radius, NA)
    modes, state = _vfd_solve(fiber, material, wavelength; left=true, kwargs...)
    beta = copy(modes.beta)
    function _vfd_betas_pullback(cotangent)
        bar = unthunk(cotangent)
        if bar isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent(),
                    NoTangent(), ZeroTangent())
        end
        derivatives, _ = _vfd_beta_derivatives(state, (:core_radius, :NA, :wavelength);
                                               step=derivative_step)
        weights = collect(bar)
        return (NoTangent(), NoTangent(), ZeroTangent(),
                dot(weights, derivatives[:core_radius]),
                dot(weights, derivatives[:NA]),
                NoTangent(),
                dot(weights, derivatives[:wavelength]))
    end
    return beta, _vfd_betas_pullback
end

# -----------------------------------------------------------------------------
# Nodal values for the vector nonlinear overlap

"""
    vector_fd_nodal_values(modes; n_ref=nothing, threshold=1e-3)
        -> (values, weights, x, y)

Mode fields in package units for a vector nodal overlap. `values[c, a, q]`
(c = x, y, z; mode a; node q) is `e × sqrt(ε0 c n_ref / 2)` in 1/m, so that
`∫|f_t|² dA ≈ 1` in weak guidance, and `weights[q] = dx dy (n(q)/n_ref)²` in
m², with `n(q)² = ε_zz` of the cell. Nodes are the cell centres where some
mode has `|e| > threshold × max|e|` (all cells for `threshold ≤ 0`); `x`, `y`
are their coordinates. `n_ref` defaults to the core index at the wavelength.
"""
function vector_fd_nodal_values(modes::VectorFDModes; n_ref=nothing, threshold::Real=1e-3)
    nref = n_ref === nothing ? modes.n_core : Float64(n_ref)
    isfinite(nref) && nref > 0 || throw(ArgumentError("n_ref must be finite and positive."))
    scale = sqrt(_VFD_EPS0 * _VFD_C * nref / 2)
    ny, nx, _, nm = size(modes.E)
    mask = threshold <= 0 ? trues(ny, nx) : falses(ny, nx)
    if threshold > 0
        for a in 1:nm
            amplitude = sqrt.(dropdims(sum(abs2, @view(modes.E[:, :, :, a]); dims=3); dims=3))
            mask .|= amplitude .> threshold * maximum(amplitude)
        end
    end
    nodes = findall(mask)
    Q = length(nodes)
    values = Array{ComplexF64}(undef, 3, nm, Q)
    weights = Vector{Float64}(undef, Q)
    xq = Vector{Float64}(undef, Q)
    yq = Vector{Float64}(undef, Q)
    area = (modes.x[2] - modes.x[1]) * (modes.y[2] - modes.y[1])
    for (q, node) in enumerate(nodes)
        iy, ix = Tuple(node)
        for a in 1:nm, c in 1:3
            values[c, a, q] = modes.E[iy, ix, c, a] * scale
        end
        weights[q] = area * modes.eps[iy, ix, 4] / nref^2
        xq[q] = modes.x[ix]
        yq[q] = modes.y[iy]
    end
    return (values=values, weights=weights, x=xq, y=yq)
end

# -----------------------------------------------------------------------------
# Exact circular step-index vector modes

# Pole-free residuals of the exact eigenvalue equations (u in (0, V)).
function _exact_step_residual(family::Symbol, l::Int, u, V, a, nc, ns, k0)
    w = sqrt(max(V^2 - u^2, 0.0))
    neff = sqrt(nc^2 - (u / (a * k0))^2)
    if family === :TE || family === :TM
        kratio = SpecialFunctions.besselkx(1, w) / SpecialFunctions.besselkx(0, w)
        j0 = SpecialFunctions.besselj(0, u)
        j1 = SpecialFunctions.besselj(1, u)
        family === :TE && return j1 / u + j0 * kratio / w
        return nc^2 * j1 / u + ns^2 * j0 * kratio / w
    end
    jl = SpecialFunctions.besselj(l, u)
    jlp = (SpecialFunctions.besselj(l - 1, u) - SpecialFunctions.besselj(l + 1, u)) / 2
    kl = SpecialFunctions.besselkx(l, w)
    klp = -(SpecialFunctions.besselkx(l - 1, w) + SpecialFunctions.besselkx(l + 1, w)) / 2
    B = klp / (w * kl)
    D = 1 / u^2 + 1 / w^2
    c = (nc^2 + ns^2) / (2nc^2)
    R = sqrt(((nc^2 - ns^2) / (2nc^2) * B)^2 + (l * neff * D / nc)^2)
    sign = family === :HE ? 1 : -1
    return jlp / u + (c * B + sign * R) * jl
end

function _exact_bisect(f, lo, hi)
    flo = f(lo)
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        fmid = f(mid)
        fmid == 0 && return mid
        if signbit(fmid) == signbit(flo)
            lo, flo = mid, fmid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

function _exact_step_roots(family::Symbol, l::Int, V, a, nc, ns, k0)
    f(u) = _exact_step_residual(family, l, u, V, a, nc, ns, k0)
    samples = max(4000, ceil(Int, 800V))
    axis = range(V * 1e-7, V * (1 - 1e-11); length=samples)
    roots = Float64[]
    previous = f(axis[1])
    for k in 2:length(axis)
        current = f(axis[k])
        if isfinite(previous) && isfinite(current) && signbit(previous) != signbit(current)
            push!(roots, _exact_bisect(f, axis[k - 1], axis[k]))
        end
        previous = current
    end
    return roots
end

"""
    exact_step_index_vector_modes(fiber::StepIndex, material, wavelength)
    exact_step_index_vector_modes(core_radius, n_core, n_clad, wavelength)

Exact guided vector modes of a circular step-index fiber from the separate
HE/EH (l ≥ 1) and TE/TM (l = 0) characteristic equations, solved by scanning
their pole-free residuals and bisecting each sign change in Float64. Returns
`NamedTuple`s `(family, l, m, beta, neff, u, w, multiplicity)` sorted by
decreasing β (1/m). `multiplicity` is 2 for hybrid modes (two polarizations or
angular parities) and 1 for TE/TM. The fiber form uses the material core index
at `wavelength` and `n_clad = sqrt(n_core² - NA²)`.
"""
function exact_step_index_vector_modes(fiber::StepIndex, material, wavelength)
    wavelength = _vfd_check_wavelength(wavelength)
    nc = _material_index_checked(material, wavelength)
    ns = _cladding_index(material, wavelength, fiber.NA)
    return exact_step_index_vector_modes(fiber.core_radius, nc, ns, wavelength)
end

function exact_step_index_vector_modes(core_radius::Real, n_core::Real, n_clad::Real,
                                       wavelength::Real)
    a, nc, ns, lambda = Float64(core_radius), Float64(n_core), Float64(n_clad),
                        _vfd_check_wavelength(wavelength)
    nc > ns > 0 || throw(ArgumentError("Requires n_core > n_clad > 0."))
    k0 = 2pi / lambda
    V = k0 * a * sqrt(nc^2 - ns^2)
    modes = NamedTuple[]
    function record!(family, l, roots)
        for (m, u) in enumerate(roots)
            beta = sqrt((k0 * nc)^2 - (u / a)^2)
            push!(modes, (family=family, l=l, m=m, beta=beta, neff=beta / k0, u=u,
                          w=sqrt(V^2 - u^2), multiplicity=family in (:TE, :TM) ? 1 : 2))
        end
    end
    record!(:TE, 0, _exact_step_roots(:TE, 0, V, a, nc, ns, k0))
    record!(:TM, 0, _exact_step_roots(:TM, 0, V, a, nc, ns, k0))
    for l in 1:max(2, ceil(Int, V) + 2)
        he = _exact_step_roots(:HE, l, V, a, nc, ns, k0)
        eh = _exact_step_roots(:EH, l, V, a, nc, ns, k0)
        isempty(he) && isempty(eh) && l > 2 && break
        record!(:HE, l, he)
        record!(:EH, l, eh)
    end
    sort!(modes; by=mode -> -mode.beta)
    return modes
end

# -- Full-vector modes in compute_fiber_properties ------------------------------

_mode_data_fields(modes::VectorFDModes) = modes.E
_mode_data_beta(modes::VectorFDModes) = modes.beta

# Full-vector modes, dispersion and overlap: every dispersion sample is a
# full-vector solve on the carrier's grid; modes keep their β order (degenerate
# partners share β, so swaps inside a group do not matter).
function _full_vector_fiber_properties(fiber, material, num_modes; beta_order,
                                       dispersion_span, dispersion_samples,
                                       dispersion_fit_order, grid_size, half_width)
    offsets, omega0 = _dispersion_offsets(fiber.lambda0, beta_order, dispersion_span,
                                          dispersion_samples)
    wavelengths = [2pi * _FIBER_C_M_PER_PS / (omega0 + offset) for offset in offsets]
    if half_width === nothing && fiber isa Union{GRIN,StepIndex}
        half_width = _vfd_default_half_width(fiber, material, maximum(wavelengths), num_modes)
    end
    samples = zeros(length(offsets), num_modes)
    carrier = nothing
    for (k, wavelength) in enumerate(wavelengths)
        modes = solve_vector_modes(fiber, material, wavelength; nmodes=num_modes,
                                   grid_size, half_width)
        length(modes.beta) == num_modes || throw(ArgumentError(
            "The full-vector solver found $(length(modes.beta)) guided modes at " *
            "$(wavelength) m; requested $num_modes."))
        samples[k, :] .= modes.beta
        iszero(offsets[k]) && (carrier = modes)
    end
    beta = _fit_taylor_beta(offsets, samples, beta_order, dispersion_fit_order)
    nodal = vector_fd_nodal_values(carrier)
    overlap = VectorNodalOverlap(nodal.values, nodal.weights;
        description="full-vector FD, $(length(carrier.x))² cells, $(length(nodal.weights)) nodes")
    config = (profile=_profile_kind(fiber), material=Symbol(nameof(typeof(material))),
              lambda0=fiber.lambda0, num_modes=num_modes, polarization=:vector,
              mode_solver=:full_vector, beta_order, dispersion_span=float(dispersion_span),
              dispersion_samples, dispersion_fit_order,
              grid=(n=length(carrier.x), half_width=half_width),
              overlap=(representation=:vector_quadrature, requested=:auto))
    return FiberProperties(beta, overlap, _material_raman(material), carrier, config,
                           _material_n2(material), omega0)
end
