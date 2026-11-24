## Forecast ##

"""
    WaveForecast

The result of [`predict`](@ref): draws of a wave (and, for a forecast, the waves after it) at horizons `h`
from the wave's end (its last observation, or `T` for a past wave), which are the times `t` on the wave
clock, starting from the `anchor`.
Index it by name for a matrix of draws × horizons: `fc[:growth_rate]`, `fc[:logincidence]` or
`fc[:incidence]`, and use `quantile(fc, name, p)` and [`incidence_peak`](@ref)`(fc)` to summarise it.

Public fields: `posterior`, the [`WavePosterior`](@ref) forecast from; `wave`, its wave with the log
incidence the forecast started from; `h` and `t`; `anchor`, the time on the wave clock where the forecast
starts; `nextwaves`, the waves drawn after the current one for each draw, as `(start, θ)` on the wave clock.
"""
struct WaveForecast{P <: WavePosterior, W <: AbstractWave}
    posterior::P
    wave::W
    h::Vector{Float64}
    t::Vector{Float64}
    anchor::Float64
    nextwaves::Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}
    growth_rate::Matrix{Float64}
    logincidence::Matrix{Float64}
    peaks::Vector{Tuple{Float64, Float64}}
    observed::Union{Nothing, @NamedTuple{time::Float64, logincidence::Float64}}
end

Base.keys(::WaveForecast) = (:growth_rate, :logincidence, :incidence)

function Base.getindex(fc::WaveForecast, name::Symbol)
    name === :growth_rate && return copy(fc.growth_rate)
    name === :logincidence && return copy(fc.logincidence)
    name === :incidence && return exp.(fc.logincidence)
    throw(ArgumentError("unknown quantity :$name; use :growth_rate, :logincidence or :incidence."))
end

"""
    quantile(fc::WaveForecast, name::Symbol, p)

Return the quantile `p` of the forecast `name` (`:growth_rate`, `:logincidence` or `:incidence`) at each
horizon, or a matrix of horizons × levels for several levels `p`.
"""
function Statistics.quantile(fc::WaveForecast, name::Symbol, p::Real)
    return [quantile(x, p) for x in eachcol(fc[name])]
end
function Statistics.quantile(fc::WaveForecast, name::Symbol, p)
    x = fc[name]
    return [quantile(view(x, :, j), q) for j in axes(x, 2), q in p]
end

"""
    predict(post::WavePosterior, h; logincidence_mean, logincidence_std, nextwave, residual = true, rng)
    predict(post::WavePosterior; logincidence_mean, logincidence_std, residual = true, rng)

Forecast the current wave of `post` at horizons `h` from its last observation, continuing with the
waves after it, and return a [`WaveForecast`](@ref). Each posterior draw gives one trajectory. Without
horizons, return the whole wave at its own times instead, past or current, started at its first
observation: how the fitted growth rates, integrated, reproduce the incidence.

The forecast starts from the log incidence of the wave: at the earliest horizon if it is negative, and at the last
observation otherwise. `predict(curr, -7:49)` starts 7 days before the last observation, which lessens the
pull of the most recent oscillations. Each draw sets the log incidence there to a draw from
`Normal(logincidence_mean, logincidence_std)` at that time and integrates its growth rate from it.

- `logincidence_mean`, `logincidence_std`: the estimated log incidence at the wave's times and its
  standard deviation, by default the wave's own (given to [`segment`](@ref) or [`CurrentWave`](@ref)).
  Give them here to use another estimate without refitting. For the current wave, vectors are aligned
  to its end, at the analysis date: a longer one, such as the whole series, is clipped to the wave, and a
  shorter or scalar `logincidence_std` covers the last observations, as in `segment`. A past wave does not
  end at the analysis date, so it takes its own slice, as `logincidence_mean[post.wave.i]`.
- `nextwave`: what follows the current wave, wave after wave, as far as the horizons reach: a prior
  ([`AbstractWavePrior`](@ref EpiRates.AbstractWavePrior)), drawn afresh for each draw; a
  [`WaveParams`](@ref), the same for every draw; or `nothing`, a growth rate of zero after the wave. The
  default is the prior of the fit refitted with the current wave added, if it was fitted to past
  waves, or else the prior of the fit.
- `residual`: include the residual `f` of the model, conditioned on each draw's data and integrated into
  the log incidence (independent noise for a [`WhiteResidual`](@ref), a smooth path for a
  [`GPResidual`](@ref)); `false` forecasts the four-phase wave alone.
"""
function StatsAPI.predict(post::WavePosterior{<:Any, <:CurrentWave}, h::AbstractVector{<:Real};
        logincidence_mean = post.wave.logincidence_mean, logincidence_std = post.wave.logincidence_std,
        nextwave = _with_wave(post.model.prior, post), residual::Bool = true,
        rng::AbstractRNG = Random.default_rng())
    w = _with_logincidence(post.wave, logincidence_mean, logincidence_std)
    isempty(h) && throw(ArgumentError("give at least one horizon."))
    h = collect(Float64, h)
    t = w.tlast .+ h
    all(≥(0), t) || throw(DomainError(h, "horizons must not reach before the wave start."))
    return _forecast(post, t, w.tlast + min(minimum(h), 0.0), w; h, nextwave, residual, rng)
end

function StatsAPI.predict(post::WavePosterior; logincidence_mean = post.wave.logincidence_mean,
        logincidence_std = post.wave.logincidence_std, residual::Bool = true,
        rng::AbstractRNG = Random.default_rng())
    w = _with_logincidence(post.wave, logincidence_mean, logincidence_std)
    return _forecast(post, w.t, first(w.t), w; nextwave = nothing, residual, rng)
end

# The wave with the log incidence to start from: the current wave's aligned to its end, a past wave's its own.
function _with_logincidence(w, x, s)
    isnothing(x) && throw(ArgumentError("no log incidence to start from; give logincidence_mean (and \
        logincidence_std) to segment, PastWave/CurrentWave or predict."))
    return _with_logincidence_aligned(w, x, s)
end
function _with_logincidence_aligned(w::CurrentWave, x, s)
    n = length(w)
    return CurrentWave(w; logincidence_mean = _clip_end(x, n),
        logincidence_std = _align_end(_clip_end(s, n), n, :logincidence_std))
end
function _with_logincidence_aligned(w::PastWave, x, s)
    for (v, name) in ((x, :logincidence_mean), (s, :logincidence_std))
        v isa AbstractVector && length(v) != length(w) && throw(DimensionMismatch("$name has \
            $(length(v)) entries and the wave $(length(w)); give the wave's slice, as $name[post.wave.i]."))
    end
    return PastWave(w; logincidence_mean = x, logincidence_std = s)
end

_tend(w::PastWave) = w.T
_tend(w::CurrentWave) = w.tlast

# The last `n` entries of a vector longer than the wave, aligned to the analysis date.
_clip_end(x, _) = x
_clip_end(x::AbstractVector, n) = length(x) > n ? x[(end - n + 1):end] : x

# Draws at the times `t` from the log incidence of the wave `w` at `ta`, or from zero if it has none (as the
# plots of the growth rate do, which do not depend on it).
function _forecast(post, t, ta, w = post.wave; h = t .- _tend(w), nextwave, residual,
        rng = Random.default_rng())
    x = something(w.logincidence_mean, 0.0)
    s = isnothing(w.logincidence_mean) ? 0.0 : w.logincidence_std
    μ, σ = _at(x, w, ta), _at(s, w, ta)
    next = _nextwave(nextwave, post)
    g = residual ? _grid(post.model.residual, post, ta, t) : nothing
    F = residual ? _residual_paths(rng, post.model.residual, post, g) : nothing
    D = length(post)
    rate = Matrix{Float64}(undef, D, length(t))
    logx = similar(rate)
    peaks = Vector{Tuple{Float64, Float64}}(undef, D)
    nextwaves = Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}(undef, D)
    for (d, θ) in enumerate(vec(post.draws))
        offset = μ + σ * randn(rng) - logincidence(θ, ta)
        ν = nextwaves[d] = _following(rng, next, duration(θ), maximum(t))
        if isnothing(F)
            rate[d, :] = _mean_rate.(Ref(θ), Ref(ν), t)
            logx[d, :] = offset .+ _mean_logincidence.(Ref(θ), Ref(ν), t)
            tz = inflections(θ).T_zero
            peaks[d] = tz > ta ? (tz, offset + logincidence(θ, tz)) : (NaN, -Inf)
        else
            f = view(F, d, :)
            r = _mean_rate.(Ref(θ), Ref(ν), g) .+ f
            lx = offset .+ _mean_logincidence.(Ref(θ), Ref(ν), g) .+ _cumtrapz(g, f)
            j = searchsortedfirst.(Ref(g), t)
            rate[d, :], logx[d, :] = r[j], lx[j]
            peaks[d] = _trajectory_peak(θ, g, r, lx)
        end
    end
    return WaveForecast(post, w, h, t, ta, nextwaves, rate, logx, peaks, _observed(x, w))
end

_mean_rate(θ, ν, s) = growth_rate(θ, s) + sum(((a, η),) -> growth_rate(η, s - a), ν; init = 0.0)
function _mean_logincidence(θ, ν, s)
    return logincidence(θ, s) + sum(((a, η),) -> logincidence(η, s - a), ν; init = 0.0)
end

# The times at which the residual is drawn: the forecast times, and a grid from the start fine enough to
# integrate it, the step of the observations for white noise and finer for a short lengthscale.
_step(w) = length(w.t) > 1 ? median(diff(w.t)) : 1.0
_grid(::WhiteResidual, post, ta, t) = _gridded(_step(post.wave), ta, t)
_grid(::GPResidual, post, ta, t) = _gridded(min(_step(post.wave), quantile(vec(post.l), 0.05) / 4), ta, t)
function _gridded(δ, ta, t)
    tmax = maximum(t)
    return sort!(unique!([collect(range(ta, tmax; length = ceil(Int, (tmax - ta) / δ) + 1)); t]))
end

# The incidence peak of a trajectory: its highest point on the grid within the current wave, unless that
# is the grid's start (the peak came before the forecast) or the grid ends first, where the wave's own zero
# crossing is the peak if it lies beyond.
function _trajectory_peak(θ, g, r, lx)
    K = something(findlast(≤(duration(θ)), g), 0)
    K < 2 && return (NaN, -Inf)
    k = argmax(view(lx, 1:K))
    if k == length(g)
        tz = inflections(θ).T_zero
        tz > last(g) && return (tz, last(lx) + logincidence(θ, tz) - logincidence(θ, last(g)))
        return (NaN, -Inf)
    end
    k == 1 && return (NaN, -Inf)
    j = r[k] > 0 ? k : k - 1                        # the rate crosses zero between g[j] and g[j + 1]
    u = clamp(r[j] / (r[j] - r[j + 1]), 0, 1)
    return (g[j] + u * (g[j + 1] - g[j]), lx[j] + u * (lx[j + 1] - lx[j]))
end

# The value at the start `ta` of a series at the wave's times, interpolated linearly; a number is the value.
_at(x::Real, _, _) = Float64(x)
function _at(x::AbstractVector, w, ta)
    first(w.t) ≤ ta || throw(DomainError(ta, "the forecast starts at $ta, before the first observation \
        $(first(w.t)) of the log incidence."))
    i = clamp(searchsortedlast(w.t, ta), 1, max(1, length(w.t) - 1))
    i == length(w.t) && return x[i]
    return x[i] + (x[i + 1] - x[i]) * (ta - w.t[i]) / (w.t[i + 1] - w.t[i])
end

_observed(::Real, _) = nothing
function _observed(x::AbstractVector, w)
    k = argmax(x)
    return (time = w.t[k], logincidence = x[k])
end

# A sampler of the waves after the current one.
_nextwave(::Nothing, _) = nothing
_nextwave(θ::WaveParams, _) = θ
_nextwave(p::AbstractWavePrior, post) = (post.model, marginals(p, post.model, post.wave))

_following(_, ::Nothing, _, _) = Tuple{Float64, WaveParams{Float64}}[]
function _following(rng, next, start, tmax)
    waves = Tuple{Float64, WaveParams{Float64}}[]
    while start ≤ tmax
        θ = _draw_wave(rng, next)
        push!(waves, (start, θ))
        start += duration(θ)
    end
    return waves
end

_draw_wave(_, θ::WaveParams) = WaveParams{Float64}(θ.A_peak, θ.A_trough, θ.Δ, θ.κ)
function _draw_wave(rng, (m, p)::Tuple)
    κ = _draw_shape(rng, m.shape, p)
    Δ = _draw_times(rng, m.times, p)
    a = NamedTuple{coord_names(m.amplitudes)}(map(k -> rand(rng, p[k]), coord_names(m.amplitudes)))
    A_peak, A_trough = _amplitudes(m.amplitudes, a, Δ, κ)
    return WaveParams(A_peak, A_trough, Δ, κ)
end

_draw_shape(_, s::FixedShape, _) = s.κ
_draw_shape(rng, s::DiscreteShape, p) = s.κ[rand(rng, p.κ)]
_draw_shape(rng, ::ContinuousShape, p) = rand(rng, p.κ)

_draw_times(rng, ::Durations, p) = ntuple(k -> rand(rng, p[_DURATIONS[k]]), 4)
function _draw_times(rng, ::Fractions, p)
    f, T = rand(rng, p.fractions), rand(rng, p.T)
    return ntuple(k -> T * f[k], 4)
end
# The product prior restricted to ordered times, by rejection.
function _draw_times(rng, ::InflectionTimes, p)
    for _ in 1:100_000
        k = map(n -> rand(rng, p[n]), _INFLECTIONS)
        issorted(k; lt = ≤) && return (k[1], k[2] - k[1], k[3] - k[2], k[4] - k[3])
    end
    throw(ArgumentError("the prior on the inflection times rarely orders them; check its marginals."))
end

"""
    incidence_peak(fc::WaveForecast)

Return draws of the `time` (on the wave clock) and `value` of the incidence peak of the current wave.
A draw peaks at the highest point of its trajectory after the start of the forecast (at its rate's
zero crossing, without the residual); otherwise, or if the observed peak is higher, the
peak is the highest observed log incidence of the wave.
"""
function incidence_peak(fc::WaveForecast)
    obs = fc.observed
    n = length(fc.peaks)
    time, value = fill(NaN, n), fill(NaN, n)
    for (d, (tz, lz)) in enumerate(fc.peaks)
        if !isnothing(obs) && obs.logincidence ≥ lz
            time[d], value[d] = obs.time, exp(obs.logincidence)
        elseif !isnan(tz)
            time[d], value[d] = tz, exp(lz)
        end
    end
    return (; time, value)
end

function Base.show(io::IO, ::MIME"text/plain", fc::WaveForecast)
    println(io, "WaveForecast of ", fc.posterior.wave)
    print(io, "  ", size(fc.growth_rate, 1), " draws at ", length(fc.h), " horizons ", first(fc.h), "…",
        last(fc.h), "; next waves per draw ", minimum(length, fc.nextwaves), "…",
        maximum(length, fc.nextwaves))
end
