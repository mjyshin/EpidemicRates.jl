## Forecast ##

"""
    WaveForecast

The result of [`predict`](@ref): forecast draws of the current wave and the waves after it at horizons
`h` from the last observation, which are the times `t` on the wave clock, starting from the `anchor`.
Index it by name for a matrix of draws × horizons: `fc[:rate]`, `fc[:log_incidence]` or
`fc[:incidence]`, and use `quantile(fc, name, p)` and [`incidence_peak`](@ref)`(fc)` to summarise it.

Public fields: `posterior`, the [`WavePosterior`](@ref) forecast from; `h` and `t`; `anchor`, the time
on the wave clock where the forecast starts; `nextwaves`, the waves drawn after the current one for each
draw, as `(start, θ)` on the wave clock; `data`, the log incidence given to `predict` as vectors, as
`(; t, log_incidence_mean, log_incidence_std)` on the wave clock, or `nothing` if given as numbers.
"""
struct WaveForecast{P <: WavePosterior, F}
    posterior::P
    h::Vector{Float64}
    t::Vector{Float64}
    anchor::Float64
    nextwaves::Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}
    rate::Matrix{Float64}
    log_incidence::Matrix{Float64}
    peaks::Vector{Tuple{Float64, Float64}}
    observed::Union{Nothing, @NamedTuple{time::Float64, log_incidence::Float64}}
    data::Union{Nothing, @NamedTuple{t::Vector{Float64}, log_incidence_mean::Vector{Float64},
        log_incidence_std::Vector{Float64}}}
    inverse::F
end

Base.keys(::WaveForecast) = (:rate, :log_incidence, :incidence)

function Base.getindex(fc::WaveForecast, name::Symbol)
    name === :rate && return copy(fc.rate)
    name === :log_incidence && return copy(fc.log_incidence)
    name === :incidence && return fc.inverse.(fc.log_incidence)
    throw(ArgumentError("unknown quantity :$name; use :rate, :log_incidence or :incidence."))
end

"""
    quantile(fc::WaveForecast, name::Symbol, p)

Return the quantile `p` of the forecast `name` (`:rate`, `:log_incidence` or `:incidence`) at each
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
    predict(post::WavePosterior, h; log_incidence_mean, log_incidence_std = 0, nextwave,
            residual = true, inverse = exp, rng)

Forecast the current wave of `post` at horizons `h` from its last observation, continuing with the
waves after it, and return a [`WaveForecast`](@ref). Each posterior draw gives one trajectory.

The forecast starts at the earliest horizon if it is negative, and at the last observation otherwise:
`predict(curr, -7:49; …)` starts 7 steps before the last observation, which lessens the pull of the
most recent oscillations of the trend. Each draw sets the log incidence there to a draw from
`Normal(log_incidence_mean, log_incidence_std)` at that time and integrates its rate from it.

- `log_incidence_mean`, `log_incidence_std`: the log incidence of the current wave, as a vector aligned
  to its last observations (as `trend_mean[curr.wave.i]`, or any vector reaching back to the start of
  the forecast), or as a number at the start. A vector `log_incidence_mean` also gives the observed
  incidence peak to [`incidence_peak`](@ref).
- `nextwave`: what follows the current wave, wave after wave, as far as the horizons reach: a prior
  ([`AbstractWavePrior`](@ref EpiRates.AbstractWavePrior)), drawn afresh for each draw; a
  [`WaveParams`](@ref), the same for every draw; or `nothing`, a rate of zero after the wave. The
  default is the prior of the fit refitted with the current wave added, if it was fitted to past
  waves, or else the prior of the fit.
- `residual`: include the residual `f` of the model, conditioned on each draw's data and integrated into
  the log incidence (independent noise for a [`WhiteResidual`](@ref), a smooth path for a
  [`GPResidual`](@ref)); `false` forecasts the four-phase wave alone.
- `inverse`: the inverse of the transform of the incidence, `exp` for a log transform; `expm1` for log1p.
"""
function StatsAPI.predict(post::WavePosterior{<:Any, <:CurrentWave}, h::AbstractVector{<:Real};
        log_incidence_mean, log_incidence_std = 0, nextwave = _with_wave(post.model.prior, post),
        residual::Bool = true, inverse = exp, rng::AbstractRNG = Random.default_rng())
    isempty(h) && throw(ArgumentError("give at least one horizon."))
    w = post.wave
    h = collect(Float64, h)
    t = w.tlast .+ h
    all(≥(0), t) || throw(DomainError(h, "horizons must not reach before the wave start."))
    ta = w.tlast + min(minimum(h), 0.0)
    μ = _at(log_incidence_mean, w, ta, :log_incidence_mean)
    σ = _at(log_incidence_std, w, ta, :log_incidence_std)
    σ ≥ 0 || throw(DomainError(σ, "log_incidence_std must be non-negative."))
    next = _nextwave(nextwave, post)
    g = residual ? _grid(post.model.residual, post, ta, t) : nothing
    F = residual ? _residual_paths(rng, post.model.residual, post, g) : nothing
    D = length(post)
    rate = Matrix{Float64}(undef, D, length(t))
    logx = similar(rate)
    peaks = Vector{Tuple{Float64, Float64}}(undef, D)
    nextwaves = Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}(undef, D)
    for (d, θ) in enumerate(vec(post.draws))
        offset = μ + σ * randn(rng) - log_incidence(θ, ta)
        ν = nextwaves[d] = _following(rng, next, duration(θ), maximum(t))
        if isnothing(F)
            rate[d, :] = _mean_rate.(Ref(θ), Ref(ν), t)
            logx[d, :] = offset .+ _mean_log_incidence.(Ref(θ), Ref(ν), t)
            tz = inflections(θ).T_zero
            peaks[d] = tz > ta ? (tz, offset + log_incidence(θ, tz)) : (NaN, -Inf)
        else
            f = view(F, d, :)
            r = _mean_rate.(Ref(θ), Ref(ν), g) .+ f
            lx = offset .+ _mean_log_incidence.(Ref(θ), Ref(ν), g) .+ _cumtrapz(g, f)
            j = searchsortedfirst.(Ref(g), t)
            rate[d, :], logx[d, :] = r[j], lx[j]
            peaks[d] = _trajectory_peak(θ, g, r, lx)
        end
    end
    observed = _observed(log_incidence_mean, w)
    data = _data(log_incidence_mean, log_incidence_std, w)
    return WaveForecast(post, h, t, ta, nextwaves, rate, logx, peaks, observed, data, inverse)
end

_mean_rate(θ, ν, s) = growth_rate(θ, s) + sum(((a, η),) -> growth_rate(η, s - a), ν; init = 0.0)
function _mean_log_incidence(θ, ν, s)
    return log_incidence(θ, s) + sum(((a, η),) -> log_incidence(η, s - a), ν; init = 0.0)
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
        tz > last(g) && return (tz, last(lx) + log_incidence(θ, tz) - log_incidence(θ, last(g)))
        return (NaN, -Inf)
    end
    k == 1 && return (NaN, -Inf)
    j = r[k] > 0 ? k : k - 1                        # the rate crosses zero between g[j] and g[j + 1]
    u = clamp(r[j] / (r[j] - r[j + 1]), 0, 1)
    return (g[j] + u * (g[j + 1] - g[j]), lx[j] + u * (lx[j + 1] - lx[j]))
end

# A vector is aligned to the wave's last observations; a number is the value at the start `ta`.
_at(x::Real, _, _, _) = Float64(x)
function _at(x::AbstractVector, w, ta, name)
    ts, xs = _aligned(x, w)
    first(ts) ≤ ta ≤ last(ts) || throw(DimensionMismatch("$name covers the wave clock from \
        $(first(ts)) to $(last(ts)); the forecast starts at $ta."))
    i = clamp(searchsortedlast(ts, ta), 1, max(1, length(ts) - 1))
    i == length(ts) && return Float64(xs[i])
    return xs[i] + (xs[i + 1] - xs[i]) * (ta - ts[i]) / (ts[i + 1] - ts[i])
end

function _aligned(x::AbstractVector, w)
    isempty(x) && throw(ArgumentError("the log incidence vector is empty."))
    n = min(length(x), length(w.t))
    return w.t[(end - n + 1):end], collect(Float64, x[(end - n + 1):end])
end

# The log incidence given as vectors, on the wave clock; a shorter or scalar standard deviation is aligned
# to the end of the mean's times and padded with its first value, as in `segment`.
_data(::Real, _, _) = nothing
function _data(x::AbstractVector, s, w)
    ts, xs = _aligned(x, w)
    n = length(ts)
    ss = s isa Real ? fill(Float64(s), n) : _align_end(collect(Float64, s[max(1, end - n + 1):end]), n)
    return (t = ts, log_incidence_mean = xs, log_incidence_std = ss)
end

_observed(::Real, _) = nothing
function _observed(x::AbstractVector, w)
    ts, xs = _aligned(x, w)
    k = argmax(xs)
    return (time = ts[k], log_incidence = xs[k])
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
peak is the observed one, given by a vector `log_incidence_mean` to
[`predict`](@ref) (and `NaN` without it).
"""
function incidence_peak(fc::WaveForecast)
    obs = fc.observed
    n = length(fc.peaks)
    time, value = fill(NaN, n), fill(NaN, n)
    for (d, (tz, lz)) in enumerate(fc.peaks)
        if !isnothing(obs) && obs.log_incidence ≥ lz
            time[d], value[d] = obs.time, fc.inverse(obs.log_incidence)
        elseif !isnan(tz)
            time[d], value[d] = tz, fc.inverse(lz)
        end
    end
    return (; time, value)
end

function Base.show(io::IO, ::MIME"text/plain", fc::WaveForecast)
    println(io, "WaveForecast of ", fc.posterior.wave)
    print(io, "  ", size(fc.rate, 1), " draws at ", length(fc.h), " horizons ", first(fc.h), "…",
        last(fc.h), "; next waves per draw ", minimum(length, fc.nextwaves), "…",
        maximum(length, fc.nextwaves))
end
