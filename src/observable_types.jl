abstract type AbstractObservable end

"""Photon number through a spectral `filter`, summed over `modes`."""
Base.@kwdef struct SpectralPhotonNumber{F} <: AbstractObservable
    filter::F
    modes::Any = :all
end

Base.@kwdef struct FilterEnergy{F} <: AbstractObservable
    filter::F
    domain::Symbol = :frequency
    modes::Any = :all
end

struct BinEnergy <: AbstractObservable
    index::Any
    domain::Symbol
end

function BinEnergy(; bin::Integer, mode::Integer=1, domain::Symbol=:frequency)
    return BinEnergy((Int(bin), Int(mode)), domain)
end

Base.@kwdef struct TemporalMoment <: AbstractObservable
    order::Int = 1
    center::Any = 0.0
    normalized::Bool = true
    modes::Any = :all
end

Base.@kwdef struct SpectralMoment <: AbstractObservable
    order::Int = 1
    center::Any = 0.0
    normalized::Bool = true
    modes::Any = :all
end

struct RatioObservable{N,D} <: AbstractObservable
    numerator::N
    denominator::D
end

RatioObservable(; numerator, denominator) = RatioObservable(numerator, denominator)

TemporalCentroid(; modes=:all) =
    TemporalMoment(; order=1, center=0.0, normalized=true, modes=modes)
SpectralCentroid(; modes=:all) =
    SpectralMoment(; order=1, center=0.0, normalized=true, modes=modes)

"""
    HomodyneQuadrature(local_oscillator; phase=0.0)

Quadrature `X = Re(exp(-i phase) Σ conj(L) B)` of the photon-normalized
spectrum `B = sqrt(w) Aω` against a complex local oscillator `L` in public
frequency order, broadcastable to (frequency, mode, polarization). For a
unit-norm `L`, vacuum gives `Var X = 1/4`.
"""
struct HomodyneQuadrature{L} <: AbstractObservable
    local_oscillator::L
    phase::Float64
end
HomodyneQuadrature(local_oscillator; phase=0.0) =
    HomodyneQuadrature(local_oscillator, Float64(phase))

"""
    CombinedPhotonNumber(coefficients; filter=1.0)

Photon number `Σ_ω filter(ω) |Σ_{m,p} c_{mp} B_{mp}(ω)|²` of a linear combination
of modes and polarizations, such as one output port of an interferometer or a
beamsplitter that recombines fields propagated as separate modes (`B = sqrt(w)
Aω`, photon units). `coefficients` is a number, a vector over modes or a
(mode × polarization) matrix; `filter` a real number or a real vector over
frequency (centered order). A lossless port has `Σ |c|² = 1`.
"""
struct CombinedPhotonNumber{C,F} <: AbstractObservable
    coefficients::C
    filter::F
end
CombinedPhotonNumber(coefficients; filter=1.0) = CombinedPhotonNumber(coefficients, filter)
