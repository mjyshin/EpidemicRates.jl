## Waves ##

"""
    AbstractWave

Real-time growth-rate observations of one wave on the wave clock (`t = 0` at the wave start):
[`PastWave`](@ref) or [`CurrentWave`](@ref).
"""
abstract type AbstractWave end

"""
    PastWave(growth_rate_mean, t; T, growth_rate_std = 0, growth_rate_bias = 0, logincidence_mean = nothing,
             logincidence_std = 0, wave_size = nothing, start = 0.0, i = 1:length(growth_rate_mean))

A past wave, finished by the analysis date, so its duration `T` is observed: growth rates
`growth_rate_mean` at times `t ∈ [0, T]`. A fit conditions on `T`.

The growth rate is the derivative of the log incidence. Estimate both from the incidence counts with
zeros replaced (by 0.5, say) so that their logarithm exists; the incidence is then `exp` of the log
incidence.

- `growth_rate_std`: the real-time (revision) standard deviation of each rate, a number or a vector.
- `growth_rate_bias`: the real-time (revision) bias of each rate, `E[r_real-time - r_settled]`.
- `logincidence_mean`, `logincidence_std`: the estimated log incidence at the times `t` and its standard
  deviation (a number or a vector), from which [`predict`](@ref) starts a forecast and against which
  plots draw it; `nothing` if not given.
- `wave_size`: the cumulative incidence over the wave, ``\\int_0^T x(t)\\,dt`` with ``x = \\exp`` of the
  log incidence, in the units of the incidence times those of `t` (cases, for daily cases on a daily
  clock); `nothing` if not given. It is the observable proxy for the attack rate, which would need the
  population and the ascertainment. [`segment`](@ref) computes it from the whole series, since the
  wave's own observations stop short of `T`.
- `start`: the absolute time of `t = 0` (a number or a `Date`), used to date forecasts.
- `i`: the positions of the observations in the series the wave was cut from, by [`segment`](@ref), to
  slice other series aligned with it, e.g. `trend_std[w.i]`.
"""
struct PastWave{S} <: AbstractWave
    t::Vector{Float64}
    growth_rate_mean::Vector{Float64}
    growth_rate_std::Vector{Float64}
    growth_rate_bias::Vector{Float64}
    logincidence_mean::Union{Nothing, Vector{Float64}}
    logincidence_std::Vector{Float64}
    wave_size::Union{Nothing, Float64}
    T::Float64
    start::S
    i::UnitRange{Int}
    function PastWave(r, t; T::Real, growth_rate_std = 0,
            growth_rate_bias = 0, logincidence_mean = nothing,
            logincidence_std = 0, wave_size::Union{Nothing, Real} = nothing, start = 0.0, i = 1:length(r))
        c = _check_series(
            t, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
        T > 0 || throw(DomainError(T, "the duration T must be positive."))
        last(c[1]) ≤ T ||
            throw(ArgumentError("times must lie in [0, T]; last(t) = $(last(c[1])) > T = $T."))
        isnothing(wave_size) || wave_size > 0 ||
            throw(DomainError(wave_size, "the wave size must be positive."))
        return new{typeof(start)}(c[1:6]..., wave_size, T, start, c[7])
    end
end

"""
    CurrentWave(growth_rate_mean, t; tlast = last(t), growth_rate_std = 0, growth_rate_bias = 0,
                logincidence_mean = nothing, logincidence_std = 0, start = 0.0,
                i = 1:length(growth_rate_mean))

The current wave, still in progress at the analysis date `tlast`, so its duration is only known to exceed
`tlast`; a fit censors `T` there. Use it for any wave whose end is not observed. Keywords as in
[`PastWave`](@ref); a forecast needs `logincidence_mean`.
"""
struct CurrentWave{S} <: AbstractWave
    t::Vector{Float64}
    growth_rate_mean::Vector{Float64}
    growth_rate_std::Vector{Float64}
    growth_rate_bias::Vector{Float64}
    logincidence_mean::Union{Nothing, Vector{Float64}}
    logincidence_std::Vector{Float64}
    tlast::Float64
    start::S
    i::UnitRange{Int}
    function CurrentWave(
            r, t; tlast::Real = last(t), growth_rate_std = 0, growth_rate_bias = 0,
            logincidence_mean = nothing, logincidence_std = 0, start = 0.0, i = 1:length(r))
        c = _check_series(
            t, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
        last(c[1]) ≤ tlast ||
            throw(ArgumentError("tlast = $tlast precedes the last time $(last(c[1]))."))
        return new{typeof(start)}(c[1:6]..., tlast, start, c[7])
    end
end

"""
    PastWave(w::PastWave; kwargs...)
    CurrentWave(w::CurrentWave; kwargs...)

Copy the wave `w` with the given keywords replaced (`growth_rate_std`, `growth_rate_bias`,
`logincidence_mean`, `logincidence_std`, and the `wave_size` of a past wave), e.g.
`CurrentWave(waves.current; growth_rate_std = σ[waves.current.i])` for `waves = segment(r)`.
"""
function PastWave(w::PastWave; growth_rate_std = w.growth_rate_std,
        growth_rate_bias = w.growth_rate_bias,
        logincidence_mean = w.logincidence_mean, logincidence_std = w.logincidence_std,
        wave_size = w.wave_size)
    return PastWave(w.growth_rate_mean, w.t; T = w.T, growth_rate_std,
        growth_rate_bias, logincidence_mean,
        logincidence_std, wave_size, start = w.start, i = w.i)
end
function CurrentWave(w::CurrentWave; growth_rate_std = w.growth_rate_std,
        growth_rate_bias = w.growth_rate_bias, logincidence_mean = w.logincidence_mean,
        logincidence_std = w.logincidence_std)
    return CurrentWave(
        w.growth_rate_mean, w.t; tlast = w.tlast, growth_rate_std, growth_rate_bias,
        logincidence_mean, logincidence_std, start = w.start, i = w.i)
end

function _check_series(
        t, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
    n = length(t)
    n > 0 || throw(ArgumentError("a wave needs at least one observation."))
    length(r) == n ||
        throw(DimensionMismatch("t has $n entries and the growth rates $(length(r))."))
    issorted(t) || throw(ArgumentError("times must be sorted."))
    first(t) ≥ 0 || throw(ArgumentError("times are on the wave clock and must be ≥ 0."))
    length(i) == n || throw(DimensionMismatch("i has $(length(i)) entries; expected $n."))
    growth_rate_std = _nonnegative(_fill(growth_rate_std, n, :growth_rate_std), :growth_rate_std)
    growth_rate_bias = _fill(growth_rate_bias, n, :growth_rate_bias)
    logincidence_mean = isnothing(logincidence_mean) ? nothing :
                        _fill(logincidence_mean, n, :logincidence_mean)
    logincidence_std = _nonnegative(_fill(logincidence_std, n, :logincidence_std), :logincidence_std)
    return collect(Float64, t),
    collect(Float64, r), growth_rate_std, growth_rate_bias, logincidence_mean,
    logincidence_std, UnitRange{Int}(i)
end

function _nonnegative(x, name)
    all(≥(0), x) || throw(DomainError(x, "$name must be non-negative."))
    return x
end

_fill(x::Real, n, _) = fill(Float64(x), n)
function _fill(x::AbstractVector, n, name)
    length(x) == n ||
        throw(DimensionMismatch("$name has $(length(x)) entries; expected $n."))
    return collect(Float64, x)
end

Base.length(w::AbstractWave) = length(w.t)
Base.broadcastable(w::AbstractWave) = Ref(w)

function Base.show(io::IO, w::PastWave)
    print(io, "PastWave(", length(w), " rates, T = ", w.T, ", start = ", w.start, ")")
end
function Base.show(io::IO, w::CurrentWave)
    print(io, "CurrentWave(", length(w), " rates, tlast = ",
        w.tlast, ", start = ", w.start, ")")
end
