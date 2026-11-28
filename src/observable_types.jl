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
