function _centered_time(grid::TimeGrid)
    return centered_time_grid(grid.nt, grid.dt)
end


function _mmgnlse_pulse_coefficients(coefficients, nmodes::Int,
                                     npolarizations::Int,
                                     mode::Int, polarization::Int)
    values = if coefficients === nothing
        1 <= mode <= nmodes || throw(ArgumentError(
            "mode must lie in 1:$nmodes; got $mode."))
        1 <= polarization <= npolarizations || throw(ArgumentError(
            "polarization must lie in 1:$npolarizations; got $polarization."))
        result = zeros(ComplexF64, nmodes, npolarizations)
        result[mode, polarization] = 1
        result
    elseif coefficients isa AbstractVector
        npolarizations == 1 || throw(DimensionMismatch(
            "Vector coefficients are accepted only for scalar polarization; " *
            "use a mode × polarization matrix."))
        length(coefficients) == nmodes || throw(DimensionMismatch(
            "coefficients must contain $nmodes mode entries."))
        reshape(ComplexF64.(coefficients), nmodes, 1)
    elseif coefficients isa AbstractMatrix
        size(coefficients) == (nmodes, npolarizations) ||
            throw(DimensionMismatch(
                "coefficients must have shape ($nmodes, $npolarizations)."))
        ComplexF64.(coefficients)
    else
        throw(ArgumentError(
            "coefficients must be a mode vector or mode × polarization matrix."))
    end
    all(_mmgnlse_isfinite, values) || throw(ArgumentError(
        "coefficients must be finite."))
    coefficient_norm = norm(values)
    coefficient_norm > 0 || throw(ArgumentError(
        "coefficients must not be identically zero."))
    return values ./ coefficient_norm
end

"""
    gaussian_pulse(grid::TimeGrid, nmodes; peak_power, fwhm, ...)
    gaussian_pulse(domain::MMGNLSEDomain, nmodes; peak_power, fwhm, ...)

Construct a power-normalized Gaussian pulse with public field axes
`(time, mode, polarization)`. `peak_power` is in watts and `fwhm` is the
intensity full width at half maximum in ps.

By default the pulse is launched in mode 1 and x polarization. Pass
`coefficients` as a mode vector for scalar polarization or as a
`mode × polarization` matrix; coefficients are normalized so `peak_power`
remains the total peak power. `time_offset` is in ps and `omega_offset` is an
angular-frequency detuning in rad/ps.
"""
function gaussian_pulse(grid::TimeGrid, nmodes::Integer;
                        peak_power,
                        fwhm,
                        npolarizations::Integer=1,
                        mode::Integer=1,
                        polarization::Integer=1,
                        coefficients=nothing,
                        time_offset=0,
                        omega_offset=0)
    nm = Int(nmodes)
    np = Int(npolarizations)
    nm > 0 || throw(ArgumentError("nmodes must be positive."))
    np in (1, 2) || throw(ArgumentError(
        "npolarizations must be one or two."))
    power = float(peak_power)
    width = float(fwhm)
    offset = float(time_offset)
    detuning = float(omega_offset)
    isfinite(power) && power >= 0 || throw(ArgumentError(
        "peak_power must be finite and nonnegative."))
    isfinite(width) && width > 0 || throw(ArgumentError(
        "fwhm must be finite and positive."))
    isfinite(offset) || throw(ArgumentError("time_offset must be finite."))
    isfinite(detuning) || throw(ArgumentError("omega_offset must be finite."))

    component_weights = _mmgnlse_pulse_coefficients(
        coefficients, nm, np, Int(mode), Int(polarization))
    time = time_axis(grid)
    profile = sqrt(power) .* exp.(-2log(2) .* ((time .- offset) ./ width) .^ 2)
    profile = ComplexF64.(profile .* exp.(-1im .* detuning .* time))
    return reshape(profile, grid.nt, 1, 1) .*
           reshape(component_weights, 1, nm, np)
end

function gaussian_pulse(domain::MMGNLSEDomain, nmodes::Integer; kwargs...)
    has_dof(domain.dofs, :time) || throw(ArgumentError(
        "gaussian_pulse requires the :time degree of freedom."))
    has_dof(domain.dofs, :space) || nmodes == 1 || throw(ArgumentError(
        "nmodes must be one when the domain has no :space degree of freedom."))
    return gaussian_pulse(
        domain.time_grid, nmodes;
        npolarizations=polarization_count(domain), kwargs...)
end
