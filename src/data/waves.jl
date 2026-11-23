## Waves ##

"""
    AbstractWave

Real-time growth-rate observations of one wave on the wave clock (`t = 0` at the wave start):
[`PastWave`](@ref) or [`CurrentWave`](@ref).
"""
abstract type AbstractWave end

"""
    PastWave(rate_mean, t; T, rate_std = 0, rate_bias = 0, start = 0.0, i = 1:length(rate_mean))

A past wave, finished by the analysis date, so its duration `T` is observed: growth rates `rate_mean` at
times `t ∈ [0, T]`. A fit conditions on `T`.

- `rate_std`: the real-time (revision) standard deviation of each rate, a number or a vector.
- `rate_bias`: the real-time (revision) bias of each rate, `E[r_real-time - r_settled]`.
- `start`: the absolute time of `t = 0` (a number or a `Date`), used to date forecasts.
- `i`: the positions of the observations in the series the wave was cut from, by [`segment`](@ref), to
  slice other series aligned with it, e.g. `trend_std[w.i]`.
"""
struct PastWave{S} <: AbstractWave
    t::Vector{Float64}
    rate_mean::Vector{Float64}
    rate_std::Vector{Float64}
    rate_bias::Vector{Float64}
    T::Float64
    start::S
    i::UnitRange{Int}
    function PastWave(r, t; T::Real, rate_std = 0, rate_bias = 0, start = 0.0, i = 1:length(r))
        t, r, rate_std, rate_bias, i = _check_series(t, r, rate_std, rate_bias, i)
        T > 0 || throw(DomainError(T, "the duration T must be positive."))
        last(t) ≤ T || throw(ArgumentError("times must lie in [0, T]; last(t) = $(last(t)) > T = $T."))
        return new{typeof(start)}(t, r, rate_std, rate_bias, T, start, i)
    end
end

"""
    CurrentWave(rate_mean, t; tlast = last(t), rate_std = 0, rate_bias = 0, start = 0.0,
                i = 1:length(rate_mean))

The current wave, still in progress at the analysis date `tlast`, so its duration is only known to exceed
`tlast`; a fit censors `T` there. Use it for any wave whose end is not observed. Keywords as in
[`PastWave`](@ref).
"""
struct CurrentWave{S} <: AbstractWave
    t::Vector{Float64}
    rate_mean::Vector{Float64}
    rate_std::Vector{Float64}
    rate_bias::Vector{Float64}
    tlast::Float64
    start::S
    i::UnitRange{Int}
    function CurrentWave(r, t; tlast::Real = last(t), rate_std = 0, rate_bias = 0, start = 0.0,
            i = 1:length(r))
        t, r, rate_std, rate_bias, i = _check_series(t, r, rate_std, rate_bias, i)
        last(t) ≤ tlast || throw(ArgumentError("tlast = $tlast precedes the last time $(last(t))."))
        return new{typeof(start)}(t, r, rate_std, rate_bias, tlast, start, i)
    end
end

"""
    PastWave(w::PastWave; rate_std = w.rate_std, rate_bias = w.rate_bias)
    CurrentWave(w::CurrentWave; rate_std = w.rate_std, rate_bias = w.rate_bias)

Copy the wave `w` with its revision error replaced, e.g.
`CurrentWave(waves.current; rate_std = σ[waves.current.i])` for `waves = segment(r)`.
"""
PastWave(w::PastWave; rate_std = w.rate_std, rate_bias = w.rate_bias) =
    PastWave(w.rate_mean, w.t; T = w.T, rate_std, rate_bias, start = w.start, i = w.i)
CurrentWave(w::CurrentWave; rate_std = w.rate_std, rate_bias = w.rate_bias) =
    CurrentWave(w.rate_mean, w.t; tlast = w.tlast, rate_std, rate_bias, start = w.start, i = w.i)

function _check_series(t, r, rate_std, rate_bias, i)
    n = length(t)
    n > 0 || throw(ArgumentError("a wave needs at least one observation."))
    length(r) == n || throw(DimensionMismatch("t has $n entries and r has $(length(r))."))
    issorted(t) || throw(ArgumentError("times must be sorted."))
    first(t) ≥ 0 || throw(ArgumentError("times are on the wave clock and must be ≥ 0."))
    rate_std = _fill(rate_std, n, :rate_std)
    all(≥(0), rate_std) || throw(DomainError(rate_std, "rate_std must be non-negative."))
    length(i) == n || throw(DimensionMismatch("i has $(length(i)) entries; expected $n."))
    rate_bias = _fill(rate_bias, n, :rate_bias)
    return collect(Float64, t), collect(Float64, r), rate_std, rate_bias, UnitRange{Int}(i)
end

_fill(x::Real, n, _) = fill(Float64(x), n)
function _fill(x::AbstractVector, n, name)
    length(x) == n || throw(DimensionMismatch("$name has $(length(x)) entries; expected $n."))
    return collect(Float64, x)
end

Base.length(w::AbstractWave) = length(w.t)
Base.broadcastable(w::AbstractWave) = Ref(w)

function Base.show(io::IO, w::PastWave)
    print(io, "PastWave(", length(w), " rates, T = ", w.T, ", start = ", w.start, ")")
end
function Base.show(io::IO, w::CurrentWave)
    print(io, "CurrentWave(", length(w), " rates, tlast = ", w.tlast, ", start = ", w.start, ")")
end
