# Detection: efficiencies and photon-counting statistics.
#
# A detector with per-bin efficiency η is a beamsplitter to vacuum,
# B_out = sqrt(η) B + sqrt(1 - η) v with E|v|² = 1/2 (eq. 22 of the design
# notes). Ensembles are Wigner (symmetrically) ordered; photon counts are
# normally ordered, so for real weights g the counts N_g = Σ g n satisfy
#
#   ⟨N_g⟩ = E_W[Y_g] - Σ g/2,   Cov(N_g, N_h) = Cov_W(Y_g, Y_h) - Σ g h/4,
#
# with Y_g = Σ g |B|². Behind efficiency η (g = f η, h = h η) the partition
# noise adds Σ f h η (1 - η) ⟨n⟩.

function _detection_weights(spec, target, name)
    spec isa Real && (spec = fill(Float64(spec), 1, 1, 1))
    spec isa AbstractArray{<:Real} && 1 <= ndims(spec) <= 3 || throw(ArgumentError(
        "$name must be a real scalar or a real array with at most three axes."))
    spec = reshape(Float64.(Array(spec)), size(spec)..., ntuple(_ -> 1, 3 - ndims(spec))...)
    for axis in 1:3
        size(spec, axis) in (1, target[axis]) || throw(DimensionMismatch(
            "$name axis $axis has size $(size(spec, axis)); expected 1 or $(target[axis])."))
    end
    result = zeros(target)
    result .= spec
    return result
end

function _detection_efficiency(efficiency, target)
    eta = _detection_weights(efficiency, target, "efficiency")
    all(x -> 0 <= x <= 1, eta) || throw(ArgumentError("efficiency must lie in [0, 1]."))
    return eta
end

_counting_filter(filter::SpectralPhotonNumber, target) =
    _mmgnlse_observable_filter(filter.filter, target, filter.modes)
_counting_filter(filter, target) = _detection_weights(filter, target, "filter")

"""
    photon_statistics(ensemble, filters...; z=:final, efficiency=1.0, batches=20)

Normally ordered photon-counting statistics of a truncated-Wigner ensemble
(`solve_mmgnlse_stochastic` with stored fields). Each filter is a real array
in public order, broadcastable to (frequency, mode, polarization), or a
`SpectralPhotonNumber`; the count is `N_f = Σ f n` over positive-frequency
bins. `efficiency` (scalar or array, in [0, 1]) is a detector in front of
every count, with its partition noise.

Returns `(; mean, covariance, fano, covariance_error)`: `fano[i] = Var N_i /
⟨N_i⟩`, and `covariance_error` the standard error of `covariance` from
`batches` batches of trajectories (`NaN` when there are too few).
"""
function photon_statistics(ensemble::MMGNLSEStochasticSolution, filters...; z=:final,
                           efficiency=1.0, batches::Integer=20)
    isempty(filters) && throw(ArgumentError("Give at least one filter."))
    ensemble.fields === nothing && throw(ArgumentError(
        "The ensemble kept no fields; rerun with store=:fields or store=:final."))
    spectrum = get_spectral_field(ensemble; z)
    target = size(spectrum)[1:3]
    ntraj = size(spectrum, 4)
    weights = _mmgnlse_photon_weights(ensemble.parameters)
    occupied = reshape(weights .> 0, :, 1, 1)
    eta = _detection_efficiency(efficiency, target)
    intensity = reshape(weights, :, 1, 1, 1) .* abs2.(spectrum)        # |B|²
    occupation = dropdims(mean(intensity; dims=4); dims=4) .- 0.5 .* occupied
    nf = length(filters)
    f = [_counting_filter(filter, target) .* occupied for filter in filters]
    g = [fi .* eta for fi in f]
    Y = [vec(sum(reshape(gi, target..., 1) .* intensity; dims=(1, 2, 3))) for gi in g]
    means = [mean(Y[i]) - sum(g[i]) / 2 for i in 1:nf]
    correction(i, j) = -sum(g[i] .* g[j]) / 4 +
                       sum(f[i] .* f[j] .* eta .* (1 .- eta) .* occupation)
    covariance = [cov(Y[i], Y[j]) + correction(i, j) for i in 1:nf, j in 1:nf]
    covariance_error = fill(NaN, nf, nf)
    nb = min(Int(batches), ntraj ÷ 2)
    if nb >= 2
        edges = round.(Int, range(0, ntraj; length=nb + 1))
        estimates = [[cov(Y[i][edges[b]+1:edges[b+1]], Y[j][edges[b]+1:edges[b+1]])
                      for i in 1:nf, j in 1:nf] for b in 1:nb]
        covariance_error = [std(getindex.(estimates, i, j)) / sqrt(nb) for i in 1:nf, j in 1:nf]
    end
    return (; mean=means, covariance, fano=diag(covariance) ./ means, covariance_error)
end

"""
    apply_detection(ensemble, efficiency; seed=nothing)

Pass every stored field of a truncated-Wigner ensemble through a detector of
per-bin `efficiency` (scalar or array in public order), adding the vacuum
that the lost light is replaced with, `B → sqrt(η) B + sqrt(1 - η) v`. Each
plane and trajectory gets independent vacuum. Returns a new ensemble without
stored observable values.
"""
function apply_detection(ensemble::MMGNLSEStochasticSolution, efficiency; seed=nothing)
    ensemble.fields === nothing && throw(ArgumentError(
        "The ensemble kept no fields; rerun with store=:fields or store=:final."))
    fields = ensemble.fields
    nt, nm, np = size(fields, 1), size(fields, 2), size(fields, 3)
    eta = _detection_efficiency(efficiency, (nt, nm, np))
    weights = _mmgnlse_photon_weights(ensemble.parameters)
    master = _ensemble_seed(seed, nothing)
    detected = similar(fields)
    for trajectory in axes(fields, 5)
        rng = _trajectory_rng(master, trajectory)
        for plane in axes(fields, 4)
            spectrum = fftshift(ifft(fields[:, :, :, plane, trajectory], 1), 1)
            for p in 1:np, m in 1:nm, k in 1:nt
                a = sqrt(eta[k, m, p])
                vacuum = weights[k] > 0 ?
                         sqrt((1 - eta[k, m, p]) / weights[k]) / 2 *
                         complex(randn(rng), randn(rng)) : zero(ComplexF64)
                spectrum[k, m, p] = a * spectrum[k, m, p] + vacuum
            end
            detected[:, :, :, plane, trajectory] .= fft(ifftshift(spectrum, 1), 1)
        end
    end
    return MMGNLSEStochasticSolution(ensemble.z, detected, ensemble.parameters,
                                     merge(ensemble.noise, (; detection=eta)), nothing, ())
end
