## Waves ##

"""
    AbstractWave

Real-time growth-rate observations of one wave at times `t`, in the units of the series it was cut from,
from its start `tstart`: [`PastWave`](@ref) or [`CurrentWave`](@ref).

The model's time is the time since the start, `w.trel = w.t .- w.tstart` (computed when accessed): the
parameters of a wave ([`WaveParams`](@ref)), and the functions of them such as [`growth_rate`](@ref), take
it. The waves and forecasts report absolute times, and `trel` alongside.
"""
abstract type AbstractWave end

"""
    PastWave(growth_rate_mean, t; T, tstart = first(t), growth_rate_std = 0, growth_rate_bias = 0,
             logincidence_mean = nothing, logincidence_std = 0, wave_size = nothing,
             i = 1:length(growth_rate_mean))

A past wave, finished by the analysis date, so its duration `T` is observed: growth rates
`growth_rate_mean` at times `t` from its start `tstart` to its end `tstart + T`. A fit conditions on `T`.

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
  series); `nothing` if not given. It is the observable proxy for the attack rate, which would need the
  population and the ascertainment. [`segment`](@ref) computes it from the whole series, since the
  wave's own observations stop short of `T`.
- `tstart`: the time the wave starts, at or before its first observation; [`segment`](@ref) puts it where
  the growth rate crosses zero upwards, between observations.
- `i`: the positions of the observations in the series the wave was cut from, by [`segment`](@ref), to
  slice other series aligned with it, e.g. `trend_std[w.i]`.

`w.incidence_peak` is the observed `(time, value)` of the incidence peak, computed when accessed: where the
growth rate (less its bias) crosses zero downwards at the highest point of its integral over the wave,
interpolated between observations, and the incidence there, `exp` of `logincidence_mean` interpolated
(`NaN` without it). Both are `NaN` if the integral is highest at either end of the wave. The peak of a
current wave is to come: see the `incidence_peak` of its forecast, [`WaveForecast`](@ref).
"""
struct PastWave <: AbstractWave
    t::Vector{Float64}
    τ::Vector{Float64}              # the wave clock, t .- tstart, for the model
    growth_rate_mean::Vector{Float64}
    growth_rate_std::Vector{Float64}
    growth_rate_bias::Vector{Float64}
    logincidence_mean::Union{Nothing, Vector{Float64}}
    logincidence_std::Vector{Float64}
    wave_size::Union{Nothing, Float64}
    T::Float64
    tstart::Float64
    i::UnitRange{Int}
    function PastWave(r, t; T::Real, tstart::Real = first(t), growth_rate_std = 0,
            growth_rate_bias = 0, logincidence_mean = nothing,
            logincidence_std = 0, wave_size::Union{Nothing, Real} = nothing, i = 1:length(r))
        c = _check_series(
            t, tstart, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
        T > 0 || throw(DomainError(T, "the duration T must be positive."))
        last(c[2]) ≤ T || throw(ArgumentError("times must lie in [tstart, tstart + T]; \
            last(t) - tstart = $(last(c[2])) > T = $T."))
        isnothing(wave_size) || wave_size > 0 ||
            throw(DomainError(wave_size, "the wave size must be positive."))
        return new(c[1:7]..., wave_size, T, tstart, c[8])
    end
end

"""
    CurrentWave(growth_rate_mean, t; tstart = first(t), growth_rate_std = 0, growth_rate_bias = 0,
                logincidence_mean = nothing, logincidence_std = 0, i = 1:length(growth_rate_mean))

The current wave, still in progress at its last observation, so its duration is only known to exceed
`last(t) - tstart`; a fit censors `T` there. Use it for any wave whose end is not observed. Keywords as in
[`PastWave`](@ref); a forecast needs `logincidence_mean`.
"""
struct CurrentWave <: AbstractWave
    t::Vector{Float64}
    τ::Vector{Float64}              # the wave clock, t .- tstart, for the model
    growth_rate_mean::Vector{Float64}
    growth_rate_std::Vector{Float64}
    growth_rate_bias::Vector{Float64}
    logincidence_mean::Union{Nothing, Vector{Float64}}
    logincidence_std::Vector{Float64}
    tstart::Float64
    i::UnitRange{Int}
    function CurrentWave(
            r, t; tstart::Real = first(t), growth_rate_std = 0, growth_rate_bias = 0,
            logincidence_mean = nothing, logincidence_std = 0, i = 1:length(r))
        c = _check_series(
            t, tstart, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
        return new(c[1:7]..., tstart, c[8])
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
    return PastWave(w.growth_rate_mean, w.t; T = w.T, tstart = w.tstart, growth_rate_std,
        growth_rate_bias, logincidence_mean, logincidence_std, wave_size, i = w.i)
end
function CurrentWave(w::CurrentWave; growth_rate_std = w.growth_rate_std,
        growth_rate_bias = w.growth_rate_bias, logincidence_mean = w.logincidence_mean,
        logincidence_std = w.logincidence_std)
    return CurrentWave(
        w.growth_rate_mean, w.t; tstart = w.tstart, growth_rate_std, growth_rate_bias,
        logincidence_mean, logincidence_std, i = w.i)
end

function _check_series(
        t, tstart, r, growth_rate_std, growth_rate_bias, logincidence_mean, logincidence_std, i)
    n = length(t)
    n > 0 || throw(ArgumentError("a wave needs at least one observation."))
    length(r) == n ||
        throw(DimensionMismatch("t has $n entries and the growth rates $(length(r))."))
    issorted(t) || throw(ArgumentError("times must be sorted."))
    first(t) ≥ tstart ||
        throw(ArgumentError("the wave starts at tstart = $tstart, after its first time $(first(t))."))
    length(i) == n || throw(DimensionMismatch("i has $(length(i)) entries; expected $n."))
    growth_rate_std = _nonnegative(_fill(growth_rate_std, n, :growth_rate_std), :growth_rate_std)
    growth_rate_bias = _fill(growth_rate_bias, n, :growth_rate_bias)
    logincidence_mean = isnothing(logincidence_mean) ? nothing :
                        _fill(logincidence_mean, n, :logincidence_mean)
    logincidence_std = _nonnegative(_fill(logincidence_std, n, :logincidence_std), :logincidence_std)
    t = collect(Float64, t)
    return t, t .- Float64(tstart),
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

# The time since the start, `trel`, is a copy of the internal `τ`, which the model reads.
function Base.getproperty(w::AbstractWave, name::Symbol)
    name === :trel && return copy(getfield(w, :τ))
    name === :incidence_peak && w isa PastWave && return _wave_peak(w)
    return getfield(w, name)
end
function Base.propertynames(w::AbstractWave, private::Bool = false)
    names = (filter(!=(:τ), fieldnames(typeof(w)))..., :trel,
        (w isa PastWave ? (:incidence_peak,) : ())...)
    return private ? (names..., :τ) : names
end

# The observed incidence peak of a past wave: the downward zero crossing of the rates at the highest point of
# their integral, as the model's incidence peaks where its rate crosses zero.
function _wave_peak(w::PastWave)
    t, r, x = getfield(w, :t), w.growth_rate_mean .- w.growth_rate_bias, w.logincidence_mean
    k = argmax(_cumtrapz(t, r))
    1 < k < length(t) || return (time = NaN, value = NaN)
    j = r[k] > 0 ? k : k - 1                        # the rate crosses zero between t[j] and t[j + 1]
    u = clamp(r[j] / (r[j] - r[j + 1]), 0, 1)
    value = isnothing(x) ? NaN : exp(x[j] + u * (x[j + 1] - x[j]))
    return (time = t[j] + u * (t[j + 1] - t[j]), value)
end

function Base.show(io::IO, w::PastWave)
    print(io, "PastWave(", length(w), " rates, tstart = ", w.tstart, ", T = ", w.T, ")")
end
function Base.show(io::IO, w::CurrentWave)
    print(io, "CurrentWave(", length(w), " rates, tstart = ", w.tstart, ", last at ", last(w.t), ")")
end
