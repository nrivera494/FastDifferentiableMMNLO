# Linearized quantum covariance: one discrete adjoint per observable.
#
# About a bright mean field every noise increment changes an observable
# linearly, δO_i = 2Re⟨λ_i(z), δu(z)⟩, where λ_i(z) is the discrete adjoint of
# O_i at the plane where the increment enters. The covariance sums the same
# sources at the same planes that `solve_mmgnlse_stochastic` samples: input
# noise at z = 0, and loss, gain and Raman noise split between the two ends of
# every step (trapezoidal injection).
#
#   input        V_ij  = Σ_k F_k Re(λ_ik* λ_jk) / w_k
#   loss, gain   ΔV_ij = Σ_k 4 a_k² Re(λ_ik* λ_jk)          a_k: ensemble amplitude
#   Raman        ΔV_ij = Σ_{r,p,k} dz df c_r(Ω_k) Re(R̂_irp,k* R̂_jrp,k)
#
# R_irp(t) = (2/N) Re Σ_{n∈p} c_n conj(W_in(t)) J_r E_n(t) is the real response
# of O_i to the Raman increment ζ_rp(t): E holds the node values of the mean
# field, W those of fft(conj(prefactor) ⊙ λ_i), and J_r the polarization
# matrix of channel r. This is the leading order in the fluctuations (noise
# coefficients frozen at the mean field), so it agrees with ensembles only for
# bright fields; a photon number at an empty output has a zero adjoint.

"""
    QuantumCovariance

Result of [`quantum_covariance`](@ref).

- `mean`: observable values on the mean field;
- `covariance`: symmetrized covariance from all sources;
- `sources`: the same split into `input`, `loss`, `gain`, `raman` and
  `detection` (the vacuum behind a detector efficiency);
- `budget_z`, `budget`: with `by_step=true`, `budget[i, s, j]` is the variance
  of observable `i` from the noise of source `s` (loss, gain, Raman) injected
  at plane `budget_z[j]` (the step grid).
"""
struct QuantumCovariance{O,M}
    observables::O
    mean::Vector{Float64}
    covariance::Matrix{Float64}
    sources::NamedTuple{(:input, :loss, :gain, :raman, :detection),NTuple{5,Matrix{Float64}}}
    model::M
    budget_z::Vector{Float64}
    budget::Array{Float64,3}
end

function Base.show(io::IO, result::QuantumCovariance)
    n = length(result.mean)
    print(io, "QuantumCovariance($n observable", n == 1 ? "" : "s", ")")
end

# Raman contraction workspace.
mutable struct _QSARaman{T,G,PF,PR}
    geometry::G
    weight::Matrix{Float64}            # (nt÷2+1) × channels: sqrt(mult df c)
    field_t::Array{Complex{T},3}       # nt × nm × np
    mean_nodes::Array{Complex{T},3}    # nt × K × np
    adjoint_nodes::Array{Complex{T},3}
    response::Array{T,3}               # nt × P × channels
    response_w::Array{Complex{T},3}    # (nt÷2+1) × P × channels
    columns::Matrix{ComplexF64}        # ((nt÷2+1) P channels) × nobs
    fft!::PF
    rfft::PR
end

function _QSARaman(parameters, bath::RamanBath, ::Type{T}, nobs) where {T}
    nt, nm, np = _mmgnlse_public_shape(parameters)
    geometry = _raman_bath_geometry(parameters.S, T)
    lc = _bath_local_components(geometry, np)
    spectra = _raman_bath_spectra(parameters, bath, lc)
    nh = nt ÷ 2 + 1
    df = 1 / (nt * parameters.domain.time_grid.dt * 1e-12)
    weight = zeros(nh, length(spectra))
    for (channel, c) in enumerate(spectra), k in 1:nh
        multiplicity = (k == 1 || (iseven(nt) && k == nh)) ? 1 : 2
        weight[k, channel] = sqrt(multiplicity * df * max(c[k], 0.0))
    end
    P, K, C = geometry.nprocesses, length(geometry.coefficient), length(spectra)
    field = zeros(Complex{T}, nt, nm, np)
    response = zeros(T, nt, P, C)
    return _QSARaman(geometry, weight, field, zeros(Complex{T}, nt, K, lc),
                     zeros(Complex{T}, nt, K, lc), response,
                     zeros(Complex{T}, nh, P, C), zeros(ComplexF64, nh * P * C, nobs),
                     plan_fft!(field, 1), plan_rfft(response, 1))
end

# R(t, p, r) for one observable from the node values of mean field and adjoint.
function _qsa_raman_response!(R, E, W, geometry, scale)
    fill!(R, 0)
    c, process = geometry.coefficient, geometry.process
    lc = size(E, 3)
    if lc == 1
        @inbounds for n in axes(E, 2)
            p, s = process[n], scale * c[n]
            @simd for t in axes(E, 1)
                R[t, p, 1] += s * real(conj(W[t, n, 1]) * E[t, n, 1])
            end
        end
    elseif lc == 2
        r = inv(sqrt(eltype(R)(2)))
        @inbounds for n in axes(E, 2)
            p, s = process[n], scale * c[n]
            @simd for t in axes(E, 1)
                wx, wy, ex, ey = conj(W[t, n, 1]), conj(W[t, n, 2]), E[t, n, 1], E[t, n, 2]
                xx, yy = real(wx * ex), real(wy * ey)
                R[t, p, 1] += s * (xx + yy)
                R[t, p, 2] += s * xx
                R[t, p, 3] += s * yy
                R[t, p, 4] += s * r * real(wx * ey + wy * ex)
            end
        end
    else
        r = inv(sqrt(eltype(R)(2)))
        pairs = _bath_pairs(lc)
        @inbounds for n in axes(E, 2), t in axes(E, 1)
            p, s = process[n], scale * c[n]
            total = zero(eltype(R))
            for i in 1:lc
                total += real(conj(W[t, n, i]) * E[t, n, i])
            end
            R[t, p, 1] += s * total
            for (μ, (i, j)) in enumerate(pairs)
                value = i == j ? real(conj(W[t, n, i]) * E[t, n, i]) :
                        r * real(conj(W[t, n, i]) * E[t, n, j] + conj(W[t, n, j]) * E[t, n, i])
                R[t, p, 1 + μ] += s * value
            end
        end
    end
    return R
end

_qsa_synthesize!(nodes, field, geometry) = geometry.components > 0 ?
    _vector_synthesize!(nodes, field, geometry.values) :
    _nodal_synthesize!(nodes, field, geometry.values)

function _qsa_raman!(V, ws::_QSARaman, lambda, mean_w, prefactor, dz)
    nt = size(mean_w, 1)
    ws.field_t .= mean_w
    ws.fft! * ws.field_t
    _qsa_synthesize!(ws.mean_nodes, ws.field_t, ws.geometry)
    nh, P, C = size(ws.response_w)
    root = sqrt(Float64(dz))
    for i in axes(lambda, 4)
        @views ws.field_t .= conj.(prefactor) .* lambda[:, :, :, i]
        ws.fft! * ws.field_t
        _qsa_synthesize!(ws.adjoint_nodes, ws.field_t, ws.geometry)
        _qsa_raman_response!(ws.response, ws.mean_nodes, ws.adjoint_nodes, ws.geometry,
                             2 / nt)
        mul!(ws.response_w, ws.rfft, ws.response)
        index = 0
        @inbounds for channel in 1:C, p in 1:P, k in 1:nh
            index += 1
            ws.columns[index, i] = (root * ws.weight[k, channel]) * ws.response_w[k, p, channel]
        end
    end
    return _qsa_gram!(V, ws.columns)
end

# V += Re(XᴴX).
function _qsa_gram!(V, X)
    G = X' * X
    @inbounds for j in axes(V, 2), i in axes(V, 1)
        V[i, j] += real(G[i, j])
    end
    return V
end

# Columns 2 a ⊙ λ_i for the linear (loss or gain) increment.
function _qsa_linear!(V, columns, lambda, amplitude)
    n = length(amplitude)
    flat = reshape(lambda, n, :)
    @inbounds for i in axes(flat, 2), index in 1:n
        columns[index, i] = 2 * amplitude[index] * flat[index, i]
    end
    return _qsa_gram!(V, columns)
end

"""
    quantum_covariance(observables, forward; noise_model=QuantumNoiseModel(),
                       checkpoint_stride=:auto, by_step=false)

Linearized (leading-order) quantum covariance of `observables` at the output
of the RK4IP solution `forward`, from every source in `noise_model`: input
fluctuations, loss and gain reservoirs and the multimode Raman bath. Each
source is contracted with the discrete adjoint at the planes where
`solve_mmgnlse_stochastic` injects it, so the result is the covariance that
a bright-field ensemble with the same model and step converges to. One
adjoint sweep per observable; the replayed forward segments are shared.

`efficiency` (scalar or array in public order, in [0, 1]) puts a detector in
front of the observables: they see `sqrt(η) B + sqrt(1 - η) v`, and the
vacuum `v` is the `detection` source.

`observables` is one observable or a collection. Returns a
[`QuantumCovariance`](@ref); variances are in squared observable units (for
photon numbers, Var N = N is shot noise; for a unit-norm
[`HomodyneQuadrature`](@ref), 1/4). Covariances are accumulated in Float64
for Float32 forward solutions too.
"""
function quantum_covariance(observables, forward::MMGNLSESolution;
                            noise_model::QuantumNoiseModel=QuantumNoiseModel(),
                            checkpoint_stride=:auto, by_step::Bool=false,
                            efficiency=nothing)
    observables = observables isa AbstractObservable ? (observables,) : Tuple(observables)
    nobs = length(observables)
    nobs >= 1 || throw(ArgumentError("Give at least one observable."))
    parameters = forward.parameters
    _validate_bath_rates(parameters, noise_model)
    initial, integration_z, _, _, T = _mmgnlse_discrete_forward_spec(
        parameters, forward.dz; forward_solution=forward, initial_field=nothing,
        dz_forward=nothing)
    nt, nm, np = size(initial)
    # A detector B → sqrt(η) B + sqrt(1 - η) v: observables see the attenuated
    # mean field, cotangents reach the fiber through sqrt(η), vacuum fills in.
    detected = forward
    eta = nothing
    if efficiency !== nothing
        eta = _detection_efficiency(efficiency, (nt, nm, np))
        spectrum = sqrt.(eta) .* get_spectral_field(forward)
        detected = MMGNLSESolution(; z=[Float64(parameters.length)],
            fields=reshape(fft(ifftshift(spectrum, 1), 1), nt, nm, np, 1), parameters,
            initial_field=forward.initial_field, dz=forward.dz, method=RK4IP())
    end
    means = [Float64(value(observable, detected; z=:final)) for observable in observables]
    lambda = Array{Complex{T},4}(undef, nt, nm, np, nobs)
    shifted_weights = _mmgnlse_photon_weights(parameters)
    detection = zeros(nobs, nobs)
    detector_columns = eta === nothing ? nothing : zeros(ComplexF64, nt * nm * np, nobs)
    for (i, observable) in enumerate(observables)
        terminal = _mmgnlse_validate_adjoint_terminal(
            terminal_condition(observable, detected; z=:final), parameters)
        if eta !== nothing
            for index in eachindex(terminal)
                w = shifted_weights[mod1(index, nt)]
                detector_columns[index, i] = w > 0 ?
                    sqrt((1 - eta[index]) / w) * terminal[index] : 0
            end
            terminal .*= sqrt.(eta)
        end
        @views lambda[:, :, :, i] .= ifftshift(terminal, 1)
    end
    detector_columns === nothing || _qsa_gram!(detection, detector_columns)

    engine = _RK4IPEngine(parameters, T)
    checkpoint_indices, _ = _mmgnlse_checkpoint_indices(length(integration_z),
                                                        checkpoint_stride)
    checkpoints = Array{Complex{T},4}(undef, nt, nm, np, length(checkpoint_indices))
    field_w = ifft(Complex{T}.(initial), 1)
    next_w = similar(field_w)
    checkpoints[:, :, :, 1] .= field_w
    cursor = 2
    for step in 1:length(integration_z)-1
        _engine_step!(next_w, field_w, engine, integration_z[step], integration_z[step+1])
        field_w, next_w = next_w, field_w
        if cursor <= length(checkpoint_indices) && step + 1 == checkpoint_indices[cursor]
            checkpoints[:, :, :, cursor] .= field_w
            cursor += 1
        end
    end

    weights = _unshifted_photon_weights(parameters)
    loss_on = _bath_active(noise_model.loss, parameters.alpha)
    gain_on = _bath_active(noise_model.gain, parameters.gain)
    loss_model = QuantumNoiseModel(noise_model.input, noise_model.loss, nothing, nothing)
    gain_model = QuantumNoiseModel(noise_model.input, nothing, noise_model.gain, nothing)
    raman = _raman_bath_active(noise_model.raman, parameters) ?
            _QSARaman(parameters, noise_model.raman, T, nobs) : nothing
    amplitude = zeros(Float64, nt, nm, np)
    columns = zeros(ComplexF64, nt * nm * np, nobs)
    totals = ntuple(_ -> zeros(nobs, nobs), 4)          # input, loss, gain, Raman
    nplanes = length(integration_z)
    budget = zeros(nobs, 3, by_step ? nplanes : 0)
    increment = zeros(nobs, nobs)
    prefactor = engine.cache.nonlinear_prefactor
    adjoint = similar(field_w)

    function accumulate!(source, plane, add!)
        if by_step
            fill!(increment, 0)
            add!(increment)
            totals[source] .+= increment
            @views budget[:, source - 1, plane] .= diag(increment)
        else
            add!(totals[source])
        end
    end
    # Reservoir noise injected at `plane` (both adjacent half steps) seen by λ there.
    function reservoirs!(plane, mean_w)
        start, stop = plane < nplanes, plane > 1
        if loss_on
            _linear_bath_amplitude!(amplitude, parameters, loss_model, weights,
                                    integration_z, plane, start, stop)
            accumulate!(2, plane, V -> _qsa_linear!(V, columns, lambda, amplitude))
        end
        if gain_on
            _linear_bath_amplitude!(amplitude, parameters, gain_model, weights,
                                    integration_z, plane, start, stop)
            accumulate!(3, plane, V -> _qsa_linear!(V, columns, lambda, amplitude))
        end
        if raman !== nothing
            h = _raman_plane_step(integration_z, plane, start, stop)
            accumulate!(4, plane, V -> _qsa_raman!(V, raman, lambda, mean_w, prefactor, h))
        end
    end

    maximum_segment = maximum(diff(checkpoint_indices))
    segment = Array{Complex{T},4}(undef, nt, nm, np, maximum_segment + 1)
    for s in length(checkpoint_indices)-1:-1:1
        first_state, last_state = checkpoint_indices[s], checkpoint_indices[s+1]
        segment[:, :, :, 1] .= @view checkpoints[:, :, :, s]
        for local_step in 1:(last_state - first_state)
            step = first_state + local_step - 1
            field_w .= @view segment[:, :, :, local_step]
            _engine_step!(next_w, field_w, engine, integration_z[step], integration_z[step+1])
            segment[:, :, :, local_step + 1] .= next_w
        end
        for local_step in (last_state - first_state):-1:1
            step = first_state + local_step - 1
            reservoirs!(step + 1, view(segment, :, :, :, local_step + 1))
            field_w .= @view segment[:, :, :, local_step]
            for i in 1:nobs
                adjoint .= @view lambda[:, :, :, i]
                _engine_step_vjp!(adjoint, field_w, adjoint, engine,
                                  integration_z[step], integration_z[step+1])
                lambda[:, :, :, i] .= adjoint
            end
        end
    end
    reservoirs!(1, view(checkpoints, :, :, :, 1))

    # Input fluctuations at z = 0: E|δA_k|² = F_k / (2 w_k).
    fano = ifftshift(_mmgnlse_noise_specification(_input_fano(noise_model.input),
                                                  (nt, nm, np)), 1)
    flat = reshape(lambda, :, nobs)
    for i in 1:nobs, index in axes(flat, 1)
        k = mod1(index, nt)
        columns[index, i] = weights[k] > 0 ? sqrt(fano[index] / weights[k]) * flat[index, i] : 0
    end
    _qsa_gram!(totals[1], columns)

    sources = NamedTuple{(:input, :loss, :gain, :raman, :detection)}(
        map(V -> (V + V') / 2, (totals..., detection)))
    covariance = sum(values(sources))
    return QuantumCovariance(observables, means, covariance, sources, noise_model,
                             by_step ? Float64.(integration_z) : Float64[], budget)
end
