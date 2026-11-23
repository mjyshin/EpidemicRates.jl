## Waves ##

"""
    AbstractWave

Real-time growth-rate observations of one wave on the wave clock (`t = 0` at the wave start):
[`PastWave`](@ref) or [`CurrentWave`](@ref).
"""
abstract type AbstractWave end

"""
    PastWave(rate, t; T, std = 0, bias = 0, start = 0.0, i = 1:length(rate))

A past wave, finished by the analysis date, so its duration `T` is observed: growth rates `rate` at times
`t ∈ [0, T]`. A fit conditions on `T`.

- `std`: the revision standard deviation of each rate, a number or a vector (σ in the model).
- `bias`: revision bias of each rate, `E[r_real-time - r_settled]`.
- `start`: the absolute time of `t = 0` (a number or a `Date`), used to date forecasts.
- `i`: the positions of the observations in the series the wave was cut from, by [`segment`](@ref), to
  slice other series aligned with it, e.g. `trend_std[w.i]`.
"""
struct PastWave{S} <: AbstractWave
    t::Vector{Float64}
    rate::Vector{Float64}
    std::Vector{Float64}
    bias::Vector{Float64}
    T::Float64
    start::S
    i::UnitRange{Int}
    function PastWave(r, t; T::Real, std = 0, bias = 0, start = 0.0, i = 1:length(r))
        t, r, std, bias, i = _check_series(t, r, std, bias, i)
        T > 0 || throw(DomainError(T, "the duration T must be positive."))
        last(t) ≤ T || throw(ArgumentError("times must lie in [0, T]; last(t) = $(last(t)) > T = $T."))
        return new{typeof(start)}(t, r, std, bias, T, start, i)
    end
end

"""
    CurrentWave(rate, t; tlast = last(t), std = 0, bias = 0, start = 0.0, i = 1:length(rate))

The current wave, still in progress at the analysis date `tlast`, so its duration is only known to exceed
`tlast`; a fit censors `T` there. Use it for any wave whose end is not observed. Keywords as in
[`PastWave`](@ref).
"""
struct CurrentWave{S} <: AbstractWave
    t::Vector{Float64}
    rate::Vector{Float64}
    std::Vector{Float64}
    bias::Vector{Float64}
    tlast::Float64
    start::S
    i::UnitRange{Int}
    function CurrentWave(r, t; tlast::Real = last(t), std = 0, bias = 0, start = 0.0, i = 1:length(r))
        t, r, std, bias, i = _check_series(t, r, std, bias, i)
        last(t) ≤ tlast || throw(ArgumentError("tlast = $tlast precedes the last time $(last(t))."))
        return new{typeof(start)}(t, r, std, bias, tlast, start, i)
    end
end

"""
    PastWave(w::PastWave; std = w.std, bias = w.bias)
    CurrentWave(w::CurrentWave; std = w.std, bias = w.bias)

Copy the wave `w` with its revision error replaced, e.g.
`CurrentWave(waves.current; std = rate_std[waves.current.i])` for `waves = segment(r)`.
"""
PastWave(w::PastWave; std = w.std, bias = w.bias) =
    PastWave(w.rate, w.t; T = w.T, std, bias, start = w.start, i = w.i)
CurrentWave(w::CurrentWave; std = w.std, bias = w.bias) =
    CurrentWave(w.rate, w.t; tlast = w.tlast, std, bias, start = w.start, i = w.i)

function _check_series(t, r, std, bias, i)
    n = length(t)
    n > 0 || throw(ArgumentError("a wave needs at least one observation."))
    length(r) == n || throw(DimensionMismatch("t has $n entries and r has $(length(r))."))
    issorted(t) || throw(ArgumentError("times must be sorted."))
    first(t) ≥ 0 || throw(ArgumentError("times are on the wave clock and must be ≥ 0."))
    std = _fill(std, n, :std)
    all(≥(0), std) || throw(DomainError(std, "std must be non-negative."))
    length(i) == n || throw(DimensionMismatch("i has $(length(i)) entries; expected $n."))
    return collect(Float64, t), collect(Float64, r), std, _fill(bias, n, :bias), UnitRange{Int}(i)
end

_fill(x::Real, n, _) = fill(Float64(x), n)
function _fill(x::AbstractVector, n, name)
    length(x) == n || throw(DimensionMismatch("$name has $(length(x)) entries; expected $n."))
    return collect(Float64, x)
end

Base.length(w::AbstractWave) = length(w.t)

function Base.show(io::IO, w::PastWave)
    print(io, "PastWave(", length(w), " rates, T = ", w.T, ", start = ", w.start, ")")
end
function Base.show(io::IO, w::CurrentWave)
    print(io, "CurrentWave(", length(w), " rates, tlast = ", w.tlast, ", start = ", w.start, ")")
end
