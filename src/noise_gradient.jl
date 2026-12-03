# Gradients of the linearized quantum noise: conjugate-noise kicks.
#
# `quantum_covariance` writes the variance of an observable O as a sum over the
# planes k where noise enters (input fluctuations at z = 0; loss, gain and
# Raman noise split between the two ends of every step; the detector vacuum
# after the fiber):
#
#     Var O = Σ_k ⟨λ_k, C_k λ_k⟩,
#
# with λ_k the discrete adjoint of O at plane k. Replace the random increment
# at every plane by the deterministic one it pairs with, ξ_k = ε C_k λ_k (for
# the multiplicative Raman bath, ε M_k(u) ζ_k with ζ_k = K_k R_k, R_k the
# response that quantum_covariance contracts), and let Õ(u, ε) be the
# observable of the kicked trajectory. Then ∂Õ/∂ε = Var O at ε = 0, and with
# the kicks frozen at their ε = 0 values
#
#     ∇ Var O = 2 ∂_ε ∇Õ |₀ ≈ (∇Õ(+ε) - ∇Õ(-ε)) / ε,
#
# for the initial field and the fiber parameters alike. The adjoint runs
# through the kicks, so the field dependence of the multiplicative Raman noise
# is included. Where the strength of a noise source depends on a parameter
# (the Raman bath spectrum ∝ 1/n2, the loss and gain reservoirs' rates) that
# explicit term is added. The central difference in ε is exact to O(ε²); at the
# default relative kick of 1e-5 the gradients agree with Richardson-extrapolated
# finite differences of `quantum_covariance` to about 1e-9.

"""
    NoiseGradient

Result of [`noise_gradient`](@ref).

- `mean`, `variance`: the observable on the (detected) mean field and its
  linearized variance, the numbers `quantum_covariance` gives; `sources`
  splits the variance into `input`, `loss`, `gain`, `raman` and `detection`.
- `initial`: `dVar/dconj(Aω(0))` in centered order, the convention of the input
  gradient of `solve_adjoint` (`δVar = 2Re⟨initial, δAω(0)⟩`).
- `mean_initial`: `dO/dconj(Aω(0))` from the same sweeps.
- `parameters`, `mean_parameters` (with `parameter_gradients=true`): gradients of
  the variance and of the mean with respect to `beta` (Taylor coefficients),
  `beta_operator` (per frequency bin, centered), `alpha`, `gain` (z-constant
  profiles, else `nothing`) and `n2`, shaped as by `get_parameter_gradients`.
- `kick`: the kick size relative to the input field; `consistency`:
  `|∂Õ/∂ε / Var - 1|`, which checks that the kicks reproduce the variance.
"""
struct NoiseGradient{O,P,Q}
    observable::O
    mean::Float64
    variance::Float64
    sources::NamedTuple{(:input, :loss, :gain, :raman, :detection),NTuple{5,Float64}}
    initial::Array{ComplexF64,3}
    mean_initial::Array{ComplexF64,3}
    parameters::P
    mean_parameters::Q
    kick::Float64
    consistency::Float64
end

Base.show(io::IO, result::NoiseGradient) =
    print(io, "NoiseGradient(variance = ", result.variance, ", consistency = ",
          result.consistency, ")")

# Observable and terminal cotangent on a final internal field, after an
# optional detector efficiency (on the centered spectrum) and an additive kick.
function _ng_output(observable, forward, final_w, eta, detection_kick)
    parameters = forward.parameters
    nt, nm, np = size(final_w)
    spectrum = fftshift(final_w, 1)
    eta === nothing || (spectrum = sqrt.(eta) .* spectrum)
    detection_kick === nothing || (spectrum = spectrum .+ detection_kick)
    output = MMGNLSESolution(; z=[Float64(parameters.length)],
        fields=reshape(fft(ifftshift(spectrum, 1), 1), nt, nm, np, 1), parameters,
        initial_field=forward.initial_field, dz=forward.dz, method=RK4IP())
    result = Float64(value(observable, output; z=:final))
    terminal = _mmgnlse_validate_adjoint_terminal(
        terminal_condition(observable, output; z=:final), parameters)
    return result, ComplexF64.(terminal)
end

# Raman bath pieces: the response workspace of quantum_covariance (for R_k)
# and the ensemble's bath operator (for the kick M(ζ) u).
struct _NGRaman{Q,B}
    qsa::Q
    bath::B
    spectra::Vector{Vector{Float64}}   # c_r(Ω) on the rfft bins
    df::Float64
    zeta::Array{Float64,3}             # nt × processes × channels
end

function _NGRaman(parameters, bath::RamanBath, np)
    qsa = _QSARaman(parameters, bath, Float64, 1)
    lc = _bath_local_components(qsa.geometry, np)
    nt = parameters.domain.time_grid.nt
    spectra = [c[1:(nt ÷ 2 + 1)] for c in _raman_bath_spectra(parameters, bath, lc)]
    df = 1 / (nt * parameters.domain.time_grid.dt * 1e-12)
    workspace = _RamanBathWorkspace(parameters, bath, Float64)
    return _NGRaman(qsa, workspace, spectra, df, zeros(size(workspace.zeta)))
end

# ζ_k = K_k R_k at one plane (into raman.zeta); returns the variance ⟨R_k, K_k R_k⟩.
function _ng_raman_zeta!(raman::_NGRaman, mean_w, lambda_w, prefactor, h)
    ws = raman.qsa
    nt = size(mean_w, 1)
    ws.field_t .= mean_w
    ws.fft! * ws.field_t
    _qsa_synthesize!(ws.mean_nodes, ws.field_t, ws.geometry)
    ws.field_t .= conj.(prefactor) .* lambda_w
    ws.fft! * ws.field_t
    _qsa_synthesize!(ws.adjoint_nodes, ws.field_t, ws.geometry)
    _qsa_raman_response!(ws.response, ws.mean_nodes, ws.adjoint_nodes, ws.geometry, 2 / nt)
    variance = 0.0
    for channel in axes(ws.response, 3), p in axes(ws.response, 2)
        R = ws.response[:, p, channel]
        K = (nt * h * raman.df) .* irfft(raman.spectra[channel] .* rfft(R), nt)
        raman.zeta[:, p, channel] .= K
        variance += dot(R, K)
    end
    return variance
end

# Derivatives of the trapezoidal loss/gain halves of one step with respect to
# the (z-constant) alpha and gain profiles, elementwise. Mirrors
# `_linear_bath_halves`.
function _ng_bath_half_derivatives(parameters, model, h)
    loss_on = _bath_active(model.loss, parameters.alpha)
    gain_on = _bath_active(model.gain, parameters.gain)
    alpha = _mmgnlse_profile_slice(parameters.alpha, parameters, zero(parameters.length))
    gain = _mmgnlse_profile_slice(parameters.gain, parameters, zero(parameters.length))
    occupation = loss_on ? model.loss.occupation : 0.0
    nsp = gain_on ? model.gain.nsp : 1.0
    density = (loss_on ? alpha .* (occupation + 0.5) : zero.(alpha)) .+
              (gain_on ? gain .* (nsp - 0.5) : zero.(gain))
    rate = gain .- alpha
    growth = @. ifelse(abs(rate * h) < 1e-8, h * (1 + rate * h / 2), expm1(rate * h) / rate)
    dgrowth = @. ifelse(abs(rate * h) < 1e-6, h^2 / 2 + rate * h^3 / 3,
                        (h * exp(rate * h) - growth) / rate)
    stop = density .* growth ./ 2
    decay = exp.(-rate .* h)
    dstop_alpha = (loss_on ? occupation + 0.5 : 0.0) .* growth ./ 2 .- density .* dgrowth ./ 2
    dstop_gain = (gain_on ? nsp - 0.5 : 0.0) .* growth ./ 2 .+ density .* dgrowth ./ 2
    return (; stop_alpha=dstop_alpha, stop_gain=dstop_gain,
            start_alpha=dstop_alpha .* decay .+ stop .* h .* decay,
            start_gain=dstop_gain .* decay .- stop .* h .* decay)
end

# Accumulate the explicit d(Var)/d(alpha, gain) of one reservoir at `plane`:
# Var = Σ 4 a² |λ|² with a² = Q / 2w.
function _ng_explicit_rates!(Ea, Eg, parameters, model, weights, steps, plane, lambda)
    nplanes = length(steps)
    dQa, dQg = 0.0, 0.0
    if plane > 1
        d = _ng_bath_half_derivatives(parameters, model, steps[plane] - steps[plane-1])
        dQa, dQg = dQa .+ d.stop_alpha, dQg .+ d.stop_gain
    end
    if plane < nplanes
        d = _ng_bath_half_derivatives(parameters, model, steps[plane+1] - steps[plane])
        dQa, dQg = dQa .+ d.start_alpha, dQg .+ d.start_gain
    end
    A = dQa isa AbstractArray ? dQa : reshape([dQa], 1, 1, 1)
    G = dQg isa AbstractArray ? dQg : reshape([dQg], 1, 1, 1)
    nt = size(Ea, 1)
    @inbounds for p in axes(Ea, 3), m in axes(Ea, 2), k in 1:nt
        w = weights[k]
        w > 0 || continue
        s = 2 * abs2(lambda[k, m, p]) / w
        Ea[k, m, p] += s * A[size(A, 1) == 1 ? 1 : k, size(A, 2) == 1 ? 1 : m, size(A, 3) == 1 ? 1 : p]
        Eg[k, m, p] += s * G[size(G, 1) == 1 ? 1 : k, size(G, 2) == 1 ? 1 : m, size(G, 3) == 1 ? 1 : p]
    end
    return nothing
end

# Sum an unshifted (nt, nm, np) gradient onto the shape of a z-constant profile.
function _ng_profile_reduce(E, profile)
    size(profile, 4) == 1 || return nothing
    nf, nmp, npp = size(profile, 1), size(profile, 2), size(profile, 3)
    g = nf == size(E, 1) ? fftshift(E, 1) : E
    dims = Tuple(d for (d, n) in enumerate((nf, nmp, npp)) if n == 1 && size(g, d) > 1)
    return reshape(isempty(dims) ? g : sum(g; dims), size(profile))
end

_ng_difference(a, b, ε) = a === nothing || b === nothing ? nothing : (a .- b) ./ ε
_ng_add(a, b) = a === nothing || b === nothing ? nothing : a .+ b

"""
    noise_gradient(observable, forward; noise_model=QuantumNoiseModel(),
                   efficiency=nothing, parameter_gradients=false, kick=1e-5,
                   max_bytes=Sys.total_memory() / 4)

Gradient of the linearized variance of `observable` (the variance
[`quantum_covariance`](@ref) gives, from every source in `noise_model` and an
optional detector `efficiency`) with respect to the initial field and, with
`parameter_gradients=true`, the fiber parameters β, α, gain and n2. Returns a
[`NoiseGradient`](@ref), which also holds the mean and its gradients.

Each random noise increment is replaced by the deterministic kick it pairs
with in the adjoint; the variance is the first-order change of the observable
under these kicks, and its gradient the difference of two adjoint gradients
of kicked runs. Cost: one forward and adjoint storing every plane plus two
kicked forward and adjoint pairs (about four times a `quantum_covariance` call
with one observable). It needs an RK4IP, Float64, CPU forward solution without
bends, and stores three trajectories (`max_bytes` guards the memory). For the
Fano factor `F = Var/O` of a photon number, `∇F = (∇Var - F ∇O)/O` with both
gradients from the result.
"""
function noise_gradient(observable::AbstractObservable, forward::MMGNLSESolution;
                        noise_model::QuantumNoiseModel=QuantumNoiseModel(),
                        efficiency=nothing, parameter_gradients::Bool=false,
                        kick::Real=1e-5, max_bytes::Real=Sys.total_memory() / 4)
    parameters = forward.parameters
    forward.method isa RK4IP || throw(ArgumentError(
        "noise_gradient needs an RK4IP forward solution."))
    forward.cache isa NamedTuple && hasproperty(forward.cache, :bend) && throw(ArgumentError(
        "noise_gradient does not include Macrobend coupling."))
    0 < kick < 1 || throw(ArgumentError("kick must lie in (0, 1)."))
    _validate_bath_rates(parameters, noise_model)
    initial, z, _, _, T = _mmgnlse_discrete_forward_spec(parameters, forward.dz;
        forward_solution=forward, initial_field=nothing, dz_forward=nothing)
    T === Float64 || throw(ArgumentError(
        "noise_gradient needs a Float64 forward solution: it differences kicked runs."))
    nt, nm, np = size(initial)
    nplanes = length(z)
    bytes = 3 * sizeof(ComplexF64) * nt * nm * np * nplanes
    bytes <= max_bytes || throw(ArgumentError(
        "noise_gradient stores three trajectories ($(round(bytes / 2^30; digits=2)) GiB " *
        "for $nplanes planes); use fewer steps or raise max_bytes."))
    engine = _RK4IPEngine(parameters, Float64)
    prefactor = engine.cache.nonlinear_prefactor

    # Mean trajectory at every plane.
    states = Array{ComplexF64,4}(undef, nt, nm, np, nplanes)
    states[:, :, :, 1] .= ifft(ComplexF64.(initial), 1)
    current, step_out = zeros(ComplexF64, nt, nm, np), zeros(ComplexF64, nt, nm, np)
    for k in 1:nplanes-1
        current .= view(states, :, :, :, k)
        _engine_step!(step_out, current, engine, z[k], z[k+1])
        states[:, :, :, k+1] .= step_out
    end

    # Detector: observables see sqrt(η) B + sqrt(1 - η) v.
    eta = efficiency === nothing ? nothing : _detection_efficiency(efficiency, (nt, nm, np))
    shifted_weights = _mmgnlse_photon_weights(parameters)
    mean, terminal = _ng_output(observable, forward, view(states, :, :, :, nplanes), eta, nothing)
    detection = 0.0
    detection_kick = nothing
    if eta !== nothing
        detection_kick = zeros(ComplexF64, nt, nm, np)
        for index in eachindex(terminal)
            w = shifted_weights[mod1(index, nt)]
            w > 0 || continue
            detection += (1 - eta[index]) * abs2(terminal[index]) / w
            detection_kick[index] = (1 - eta[index]) * terminal[index] / (2w)
        end
    end
    fiber_terminal(t) = ifftshift(eta === nothing ? t : sqrt.(eta) .* t, 1)

    # Adjoint of the mean trajectory at every plane (and the mean's parameter cotangents).
    lambda = similar(states)
    l = fiber_terminal(terminal)
    lambda[:, :, :, nplanes] .= l
    operator_mean = parameter_gradients ? zeros(ComplexF64, nt, nm, np) : nothing
    n2_mean = parameter_gradients ? Ref(0.0) : nothing
    for k in nplanes-1:-1:1
        current .= view(states, :, :, :, k)
        _engine_step_vjp!(l, current, l, engine, z[k], z[k+1], operator_mean, n2_mean)
        lambda[:, :, :, k] .= l
    end

    # Input kick F λ / 2w (unshifted weights); variance Σ F |λ|² / w.
    weights = _unshifted_photon_weights(parameters)
    fano = ifftshift(_mmgnlse_noise_specification(_input_fano(noise_model.input),
                                                  (nt, nm, np)), 1)
    input_kick = zeros(ComplexF64, nt, nm, np)
    variance_input, yardstick = 0.0, 0.0
    for index in eachindex(input_kick)
        w = weights[mod1(index, nt)]
        w > 0 || continue
        λ0 = lambda[index]
        input_kick[index] = fano[index] * λ0 / (2w)
        variance_input += fano[index] * abs2(λ0) / w
        yardstick += abs2(λ0 / (2w))
    end

    # Reservoirs and the Raman bath, plane by plane.
    loss_on = _bath_active(noise_model.loss, parameters.alpha)
    gain_on = _bath_active(noise_model.gain, parameters.gain)
    loss_model = QuantumNoiseModel(noise_model.input, noise_model.loss, nothing, nothing)
    gain_model = QuantumNoiseModel(noise_model.input, nothing, noise_model.gain, nothing)
    raman = _raman_bath_active(noise_model.raman, parameters) ?
            _NGRaman(parameters, noise_model.raman, np) : nothing
    amplitude = zeros(Float64, nt, nm, np)
    linear = zeros(Float64, nt, nm, np)               # 2(a_loss² + a_gain²) at a plane
    function linear_kick!(plane)
        fill!(linear, 0)
        for (on, model) in ((loss_on, loss_model), (gain_on, gain_model))
            on || continue
            _linear_bath_amplitude!(amplitude, parameters, model, weights, z, plane,
                                    plane < nplanes, plane > 1)
            linear .+= 2 .* amplitude .^ 2
        end
        return linear
    end
    explicit_rates = parameter_gradients && (loss_on || gain_on) &&
                     size(parameters.alpha, 4) == 1 && size(parameters.gain, 4) == 1
    Ealpha = explicit_rates ? zeros(nt, nm, np) : nothing
    Egain = explicit_rates ? zeros(nt, nm, np) : nothing
    variance_loss = variance_gain = variance_raman = 0.0
    for k in 1:nplanes
        λk = view(lambda, :, :, :, k)
        for (on, model, source) in ((loss_on, loss_model, :loss), (gain_on, gain_model, :gain))
            on || continue
            _linear_bath_amplitude!(amplitude, parameters, model, weights, z, k,
                                    k < nplanes, k > 1)
            v = 4 * sum(amplitude .^ 2 .* abs2.(λk))
            source === :loss ? (variance_loss += v) : (variance_gain += v)
            explicit_rates && _ng_explicit_rates!(Ealpha, Egain, parameters, model,
                                                  weights, z, k, λk)
        end
        if raman !== nothing
            h = _raman_plane_step(z, k, k < nplanes, k > 1)
            h > 0 && (variance_raman += _ng_raman_zeta!(raman, view(states, :, :, :, k),
                                                        λk, prefactor, h))
        end
    end
    variance = variance_input + variance_loss + variance_gain + variance_raman + detection
    sources = (input=variance_input, loss=variance_loss, gain=variance_gain,
               raman=variance_raman, detection=detection)

    # Kicked runs at ±ε.
    ε = yardstick > 0 ? kick * norm(view(states, :, :, :, 1)) / sqrt(yardstick) : kick
    kicked = similar(states)
    scratch, scratch2 = zeros(ComplexF64, nt, nm, np), zeros(ComplexF64, nt, nm, np)
    function kicked_run(σε)
        v = states[:, :, :, 1] .+ σε .* input_kick
        buffer = similar(v)
        for k in 1:nplanes
            if k > 1
                _engine_step!(buffer, v, engine, z[k-1], z[k])
                v, buffer = buffer, v
            end
            (loss_on || gain_on) && (v .+= σε .* linear_kick!(k) .* view(lambda, :, :, :, k))
            if raman !== nothing
                h = _raman_plane_step(z, k, k < nplanes, k > 1)
                if h > 0
                    _ng_raman_zeta!(raman, view(states, :, :, :, k), view(lambda, :, :, :, k),
                                    prefactor, h)
                    raman.bath.zeta .= σε .* raman.zeta
                    _raman_bath_operator!(scratch, v, raman.bath, prefactor)
                    v .+= scratch
                end
            end
            kicked[:, :, :, k] .= v
        end
        kick_d = detection_kick === nothing ? nothing : σε .* detection_kick
        result, kterminal = _ng_output(observable, forward, view(kicked, :, :, :, nplanes),
                                       eta, kick_d)
        λ = fiber_terminal(kterminal)
        operator = parameter_gradients ? zeros(ComplexF64, nt, nm, np) : nothing
        n2_bar = parameter_gradients ? Ref(0.0) : nothing
        for k in nplanes:-1:1
            if raman !== nothing
                h = _raman_plane_step(z, k, k < nplanes, k > 1)
                if h > 0
                    _ng_raman_zeta!(raman, view(states, :, :, :, k), view(lambda, :, :, :, k),
                                    prefactor, h)
                    raman.bath.zeta .= σε .* raman.zeta
                    if parameter_gradients
                        # The kick is ∝ prefactor ∝ n2: d/d ln n2 of ⟨λ⁺, M u⟩ (u⁺ for u⁻;
                        # the difference is even in ε and cancels in the central difference).
                        _raman_bath_operator!(scratch, view(kicked, :, :, :, k), raman.bath,
                                              prefactor)
                        n2_bar[] += 2 * real(dot(λ, scratch))
                    end
                    scratch2 .= conj.(prefactor) .* λ
                    _raman_bath_operator!(scratch, scratch2, raman.bath, one(ComplexF64))
                    λ .+= scratch
                end
            end
            k == 1 && break
            buffer .= view(kicked, :, :, :, k-1)
            _engine_step_vjp!(λ, buffer, λ, engine, z[k-1], z[k], operator, n2_bar)
        end
        return (; result, gradient=fftshift(λ, 1), operator, n2_bar)
    end
    plus, minus = kicked_run(ε), kicked_run(-ε)
    consistency = abs((plus.result - minus.result) / (2ε) / variance - 1)
    initial_gradient = (plus.gradient .- minus.gradient) ./ ε

    parameter_result = nothing
    mean_parameters = nothing
    if parameter_gradients
        mean_parameters = _mmgnlse_parameter_gradients(parameters, operator_mean, n2_mean)
        gp = _mmgnlse_parameter_gradients(parameters, plus.operator, plus.n2_bar)
        gm = _mmgnlse_parameter_gradients(parameters, minus.operator, minus.n2_bar)
        n2 = gp.n2 === nothing ? nothing :
             (gp.n2 - gm.n2) / ε - variance_raman / parameters.n2   # bath spectrum ∝ 1/n2
        alpha = _ng_difference(gp.alpha, gm.alpha, ε)
        gain = _ng_difference(gp.gain, gm.gain, ε)
        if explicit_rates
            alpha = _ng_add(alpha, _ng_profile_reduce(Ealpha, parameters.alpha))
            gain = _ng_add(gain, _ng_profile_reduce(Egain, parameters.gain))
        end
        parameter_result = (; beta=_ng_difference(gp.beta, gm.beta, ε),
                            beta_operator=_ng_difference(gp.beta_operator, gm.beta_operator, ε),
                            alpha, gain, n2)
    end
    return NoiseGradient(observable, mean, variance, sources, initial_gradient,
                         fftshift(lambda[:, :, :, 1], 1), parameter_result, mean_parameters,
                         Float64(kick), consistency)
end
