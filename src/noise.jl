# Quantum-noise sources. For now: the Raman Langevin spectrum, its samplers
# and the finite-grid Agarwal response. The v1 noise layer (loss, gain,
# multimode Raman, detectors) builds on these.

_stochastic_randn(rng) = rng === nothing ? randn() : randn(rng)

"""
    raman_langevin_spectrum(nt, dt, f0, hRω, gamma_eff;
                            temperature_K=300, ordering=:wigner)

Return the unshifted finite-grid Raman Langevin spectrum `Cω`. It drives
spontaneous Raman scattering in stochastic runs and enters the adjoint Raman
variance contraction

```
gamma_eff^2 * dz * df_Hz * sum(Cω .* abs2.(fft(Bt)))
```

for a time-domain test function `Bt`. `hRω` must use the unshifted Fourier
ordering of `ifft_frequency_grid(nt, dt)` and include the Raman fraction.

`ordering=:wigner` (the default) is the symmetrically ordered source that
truncated-Wigner ensembles and linearized (adjoint) noise analysis need:
`abs(Im hR(ω)) * (2nth(|ω|) + 1) = abs(Im hR(ω)) * coth(ħ|ω| / 2kT)`. It is
the same on both sides of zero. At ω = 0 it takes the finite thermal limit
`2kT * abs(dIm hR/dω) / ħ`.

`ordering=:legacy` reproduces v0.1.0 exactly: the factor `2nth + Θ(ω)` and a
zero DC bin. The noise is real, so the legacy spectrum acted through its
symmetric part `2nth + 1/2`. That halved the zero-point part of the Raman
noise and dropped the DC bin. Use it only to compare with v0 results.
"""
function raman_langevin_spectrum(nt::Integer,
                                 dt::T,
                                 f0::T,
                                 hRω::AbstractVector{Complex{T}},
                                 gamma_eff::T;
                                 temperature_K::T=T(300.0),
                                 ordering::Symbol=:wigner) where {T}
    length(hRω) == nt || error("hRω must have length nt.")
    gamma_eff > zero(T) || error("gamma_eff must be positive.")
    temperature_K >= zero(T) || error("temperature_K must be nonnegative.")
    ordering in (:legacy, :wigner) || error(
        "ordering must be :legacy or :wigner.")
    omega = ifft_frequency_grid(nt, dt)
    hbar = T(1.054571817e-34)
    kb = T(1.380649e-23)
    prefactor = (hbar / gamma_eff) * (T(2π) * f0 * T(1e12))
    cω = zeros(T, nt)
    @inbounds for k in 1:nt
        kabs = k <= (nt ÷ 2 + 1) ? k : nt - k + 2
        omega_abs_si = abs(omega[kabs]) * T(1e12)
        if ordering === :wigner
            cω[k] = prefactor * (omega_abs_si == zero(T) ?
                _raman_thermal_dc_limit(omega, hRω, hbar, kb * temperature_K) :
                abs(imag(hRω[kabs])) * _raman_symmetric_occupation(
                    hbar * omega_abs_si, kb * temperature_K))
        else
            nω = if omega_abs_si == zero(T)
                zero(T)
            else
                x = hbar * omega_abs_si / (kb * temperature_K)
                x > T(500) ? zero(T) : inv(exp(x) - one(T))
            end
            theta = omega[k] >= T(-1e-10) ? one(T) : zero(T)
            cω[k] = prefactor * abs(imag(hRω[kabs])) * (T(2) * nω + theta)
        end
    end
    return cω
end

# 2nth + 1 = coth(ħω / 2kT); it is 1 at zero temperature.
function _raman_symmetric_occupation(energy::T, thermal_energy::T) where {T}
    thermal_energy == zero(T) && return one(T)
    x = energy / (2 * thermal_energy)
    return x > T(20) ? one(T) : coth(x)
end

# Im hR is odd and vanishes at ω = 0, so abs(Im hR(ω)) * coth(ħω / 2kT) tends
# to 2kT * abs(s) / ħ with s = dIm hR/dω (SI). Im hR(ω)/ω = s + O(ω²), so the
# first two positive bins extrapolate s to zero. abs() removes the alternating
# sign that a centred response picks up on the unshifted grid.
function _raman_thermal_dc_limit(omega::AbstractVector{T}, hRω, hbar::T,
                                 thermal_energy::T) where {T}
    nt = length(omega)
    (thermal_energy == zero(T) || nt < 2) && return zero(T)
    w1 = omega[2] * T(1e12)
    g1 = abs(imag(hRω[2])) / w1
    slope = if nt >= 4
        w2 = omega[3] * T(1e12)
        g2 = abs(imag(hRω[3])) / w2
        (w2^2 * g1 - w1^2 * g2) / (w2^2 - w1^2)
    else
        g1
    end
    return 2 * thermal_energy * abs(slope) / hbar
end

function raman_langevin_spectrum(nt::Integer,
                                 dt::T,
                                 f0::T,
                                 gamma_eff::T;
                                 raman_fraction::T=T(0.18),
                                 temperature_K::T=T(300.0),
                                 ordering::Symbol=:wigner) where {T}
    hRω = agarwal_raman_response(nt, dt, raman_fraction)
    return raman_langevin_spectrum(nt, dt, f0, hRω, gamma_eff;
                                   temperature_K=temperature_K,
                                   ordering=ordering)
end

"""
    sample_raman_langevin_noise(Cω, dz, dt; rng=nothing)

Sample one finite-step Raman Langevin realization on the unshifted time grid.
If `ηω = fft(ηt)`, then

```
E abs2(ηω[k]) = Nt^2 * dz * df_Hz * Cω[k]
```

with `df_Hz = 1 / (Nt * dt_ps) * 1e12`.  This is the discrete version of a
`δ(z-z')` Langevin correlation: the regularized per-unit-length noise contains
the usual `1/sqrt(dz)`, while the finite field increment uses `sqrt(dz)`.
The Raman spectrum is generally asymmetric, so this sampler intentionally uses
complex circular Fourier noise rather than enforcing a real time-domain process.
"""
function sample_raman_langevin_noise(Cω::AbstractVector{T},
                                     dz::T,
                                     dt::T;
                                     rng=nothing,
                                     noise_scale::T=one(T)) where {T}
    nt = length(Cω)
    dz >= zero(T) || error("dz must be nonnegative.")
    df_hz = inv(T(nt) * dt) * T(1e12)
    ηω = zeros(Complex{T}, nt)
    @inbounds for k in 1:nt
        c = Cω[k]
        c > zero(T) || continue
        ξ = Complex{T}(_stochastic_randn(rng), _stochastic_randn(rng)) / sqrt(T(2))
        ηω[k] = noise_scale * T(nt) * sqrt(dz * df_hz * c) * ξ
    end
    return inverse_fft(ηω, dims=1)
end

"""
    sample_real_raman_langevin_noise(Cω, dz, dt; rng=nothing, noise_scale=1)

Sample a real time-domain Raman Langevin increment.  Frequency bins are drawn
in Hermitian pairs using the symmetrized pair spectrum `(Cω[k] + Cω[-k]) / 2`.
For real test functions this reproduces the same discrete variance
`dz * df_Hz * sum(Cω .* abs2.(fft(Bt)))`, while avoiding the unphysical
terminal amplitude kick produced by circular complex time-domain noise in
`δA = im * gamma * A * η`.
"""
function sample_real_raman_langevin_noise(Cω::AbstractVector{T},
                                          dz::T,
                                          dt::T;
                                          rng=nothing,
                                          noise_scale::T=one(T)) where {T}
    nt = length(Cω)
    dz >= zero(T) || error("dz must be nonnegative.")
    df_hz = inv(T(nt) * dt) * T(1e12)
    ηω = zeros(Complex{T}, nt)
    used = falses(nt)
    @inbounds for k in 1:nt
        used[k] && continue
        kp = k == 1 ? 1 : nt - k + 2
        if kp == k
            c = max(real(Cω[k]), zero(T))
            ηω[k] = noise_scale * T(nt) * sqrt(dz * df_hz * c) *
                    Complex{T}(_stochastic_randn(rng), 0)
        else
            c = max((real(Cω[k]) + real(Cω[kp])) / T(2), zero(T))
            ξ = Complex{T}(_stochastic_randn(rng), _stochastic_randn(rng)) / sqrt(T(2))
            ηω[k] = noise_scale * T(nt) * sqrt(dz * df_hz * c) * ξ
            ηω[kp] = conj(ηω[k])
            used[kp] = true
        end
        used[k] = true
    end
    return real.(inverse_fft(ηω, dims=1))
end

function agarwal_raman_response(nt::Integer, dt::T,
                                fR::T=T(0.18),
                                tau1::T=T(12.2),
                                tau2::T=T(32.0)) where {T}
    t = (collect(T, 0:nt-1) .- floor(T, nt / 2)) .* dt .* T(1e-12)
    hrt = zeros(T, nt)
    idx = t .>= zero(T)
    tpos = t[idx]
    hrt[idx] .= fR .* dt .* T(1e3) .* (tau1^2 + tau2^2) ./ (tau1 * tau2^2) .*
                exp.(-tpos .* T(1e15) ./ tau2) .* sin.(tpos .* T(1e15) ./ tau1)
    return forward_fft(hrt, dims=1)
end

# -- Quantum noise model ----------------------------------------------------------
#
# Truncated-Wigner (symmetrized) conventions in photon-bin coordinates
# B_k = sqrt(w_k) u_k, with w_k = T_window / (ħ ω_k): vacuum has E|δB|² = 1/2.
# Every deterministic loss or gain rate has a matching reservoir:
#
#   loss α, occupation n:  dB = -α/2 B dz + sqrt(α (n + 1/2)) dZ
#   gain g, factor nsp:    dB =  g/2 B dz + sqrt(g (nsp - 1/2)) dZ
#
# with E[dZ dZ*] = dz. Over a step [z0, z1] the injected covariance is
# Q = ∫ exp(∫_s^z1 (g - α)) D(s) ds, sampled as sqrt(Q/2) (ξ1 + iξ2), which
# is exact for the linear dynamics.

abstract type AbstractInputState end

"""Coherent input: vacuum fluctuations, symmetrized variance 1/2 per photon bin."""
struct CoherentInput <: AbstractInputState end

"""Displaced thermal input with `occupation` photons per bin."""
struct ThermalInput{T<:Real} <: AbstractInputState
    occupation::T
end
ThermalInput(; occupation) = ThermalInput(occupation)

"""
Circular excess noise `δB = sqrt(F)/2 (ξ1 + iξ2)`; `F = 1` is vacuum. A
diagnostic: `F < 1` is not a physical (squeezed) state.
"""
struct ExcessInput{T} <: AbstractInputState
    fano::T
end

"""Reservoir for every positive `alpha`, with thermal `occupation` (default 0)."""
struct LossBath{T<:Real}
    occupation::T
end
LossBath(; occupation=0.0) = LossBath(float(occupation))

"""Reservoir for every positive `gain`, with spontaneous-emission factor `nsp ≥ 1`."""
struct GainBath{T<:Real}
    nsp::T
end
function GainBath(; nsp=1.0)
    nsp >= 1 || throw(ArgumentError("nsp must be at least 1."))
    return GainBath(float(nsp))
end

"""Raman phonon bath at `temperature_K` for the material's Raman response."""
struct RamanBath{T<:Real}
    temperature_K::T
end
RamanBath(; temperature_K=300.0) = RamanBath(float(temperature_K))

"""
    QuantumNoiseModel(; input=CoherentInput(), loss=LossBath(), gain=GainBath(),
                        raman=RamanBath())

Quantum noise for truncated-Wigner ensembles and linearized covariance. Each
reservoir applies wherever its deterministic process is present (positive
`alpha`, positive `gain`, a Raman response with `n2 > 0`); set one to
`nothing` to omit it explicitly, which is no longer a matched quantum model.
"""
struct QuantumNoiseModel{I<:AbstractInputState,L,G,R}
    input::I
    loss::L
    gain::G
    raman::R
end
QuantumNoiseModel(; input=CoherentInput(), loss=LossBath(), gain=GainBath(),
                  raman=RamanBath()) = QuantumNoiseModel(input, loss, gain, raman)

_input_fano(::CoherentInput) = 1.0
_input_fano(input::ThermalInput) = 2 * float(input.occupation) + 1
_input_fano(input::ExcessInput) = input.fano

# Photon weights in the solver's unshifted frequency order.
_unshifted_photon_weights(parameters) = ifftshift(_mmgnlse_photon_weights(parameters))

function _validate_bath_rates(parameters, model::QuantumNoiseModel)
    if model.loss !== nothing && any(<(0), parameters.alpha)
        throw(ArgumentError("A loss reservoir needs alpha >= 0; negative alpha is " *
                            "gain without its noise. Use gain for amplification."))
    end
    if model.gain !== nothing && any(<(0), parameters.gain)
        throw(ArgumentError("A gain reservoir needs gain >= 0."))
    end
    return nothing
end

_bath_active(::Nothing, rates) = false
_bath_active(bath, rates) = any(>(0), rates)

"""
Variance per photon bin that the loss and gain reservoirs add over [z0, z1],
split for trapezoidal injection: `start` enters at z0 and is propagated
through the step, `stop` enters at z1, and `start exp(∫(g - α)) + stop` is the
exact linear covariance of the step. Injecting the two halves at both ends,
rather than the whole step at z1, makes the injected noise second order in
the step.
"""
function _linear_bath_halves(parameters, model::QuantumNoiseModel, z0, z1)
    h = z1 - z0
    loss_on = _bath_active(model.loss, parameters.alpha)
    gain_on = _bath_active(model.gain, parameters.gain)
    alpha0 = _mmgnlse_profile_slice(parameters.alpha, parameters, z0)
    gain0 = _mmgnlse_profile_slice(parameters.gain, parameters, z0)
    occupation = loss_on ? model.loss.occupation : 0.0
    nsp = gain_on ? model.gain.nsp : 1.0
    density(alpha, gain) = (loss_on ? alpha .* (occupation + 0.5) : zero.(alpha)) .+
                           (gain_on ? gain .* (nsp - 0.5) : zero.(gain))
    if size(parameters.alpha, 4) == 1 && size(parameters.gain, 4) == 1
        rate = gain0 .- alpha0
        growth = @. ifelse(abs(rate * h) < 1e-8, h * (1 + rate * h / 2),
                           expm1(rate * h) / rate)
        stop = density(alpha0, gain0) .* growth ./ 2
        return stop .* exp.(-rate .* h), stop
    end
    alpha1 = _mmgnlse_profile_slice(parameters.alpha, parameters, z1)
    gain1 = _mmgnlse_profile_slice(parameters.gain, parameters, z1)
    return (h / 2) .* density(alpha0, gain0), (h / 2) .* density(alpha1, gain1)
end

"""
Per-bin amplitude `sqrt(Q/2) / sqrt(w)` (unshifted order, zero where w = 0) of
the loss and gain noise injected at `plane` of the step grid `steps`: the stop
half of the step ending there (if `stop`) plus the start half of the step
beginning there (if `start`).
"""
function _linear_bath_amplitude!(amplitude, parameters, model::QuantumNoiseModel,
                                 weights, steps, plane::Integer, start::Bool, stop::Bool)
    variance = 0.0
    if stop && plane > 1
        variance = variance .+ last(_linear_bath_halves(parameters, model,
                                                        steps[plane-1], steps[plane]))
    end
    if start && plane < length(steps)
        variance = variance .+ first(_linear_bath_halves(parameters, model,
                                                         steps[plane], steps[plane+1]))
    end
    Q = variance isa AbstractArray ? variance : reshape([variance], 1, 1, 1)
    nt = size(amplitude, 1)
    @inbounds for p in axes(amplitude, 3), m in axes(amplitude, 2), k in 1:nt
        w = weights[k]
        q = Q[size(Q, 1) == 1 ? 1 : k, size(Q, 2) == 1 ? 1 : m, size(Q, 3) == 1 ? 1 : p]
        amplitude[k, m, p] = w > 0 && q > 0 ? sqrt(q / 2 / w) : 0.0
    end
    return amplitude
end

# Raman bath step at `plane`: half of each adjacent step, as for the linear baths.
function _raman_plane_step(steps, plane::Integer, start::Bool, stop::Bool)
    h = 0.0
    stop && plane > 1 && (h += (steps[plane] - steps[plane-1]) / 2)
    start && plane < length(steps) && (h += (steps[plane+1] - steps[plane]) / 2)
    return h
end

function _inject_linear_noise!(field_w, amplitude, rng)
    @inbounds for index in eachindex(field_w)
        a = amplitude[index]
        iszero(a) && continue
        field_w[index] += a * complex(randn(rng), randn(rng))
    end
    return field_w
end
