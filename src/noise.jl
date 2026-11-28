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
