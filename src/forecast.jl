## Forecast ##

"""
    WaveForecast{T}

The result of [`predict`](@ref): draws of a wave (and, for a forecast, the waves after it) at horizons `h`
from the wave's end (its last observation, or `tstart + T` for a past wave), which are the times `t`,
starting from `tanchor`. Times are absolute, in the units of the wave's `t`. `mean`, `median` and
`quantile` summarise its trajectories over the draws at each time.

Public fields and properties:

- `growth_rate`, `logincidence`, `incidence`: the trajectories, draws × times (`incidence` is computed from
  `logincidence` when accessed);
- `incidence_peak`: draws of the `time` and `value` of the incidence peak of the wave.
  A draw peaks at the highest point of its trajectory after the start (at its growth rate's zero crossing,
  without the residual); otherwise, or if the highest observed log incidence of the wave is higher, the
  peak is the observed one (`NaN` if the wave has no log incidence);
- `posterior`, the [`WavePosterior`](@ref) predicted from; `wave`, its wave with the log incidence the
  prediction started from; `h` and `t`; `trel`, the times since the wave's start, `t .- wave.tstart`, the
  model's time (computed when accessed); `tanchor`, the time where it starts; `nextwaves`, the waves
  drawn after the current one for each draw, as `(tstart, θ)`.

`T` is the floating-point type of the trajectories and next waves, that of the posterior's draws: a
[`WavePosterior{Float32}`](@ref WavePosterior) gives a `WaveForecast{Float32}`, computed in `Float64`
and stored in `Float32`. The times (`h`, `t`, `tanchor`, the starts of `nextwaves` and the times of
the peaks) are `Float64`.
"""
struct WaveForecast{T <: AbstractFloat, P <: WavePosterior, W <: AbstractWave}
    posterior::P
    wave::W
    h::Vector{Float64}
    t::Vector{Float64}
    tanchor::Float64
    nextwaves::Vector{Vector{Tuple{Float64, WaveParams{T}}}}
    growth_rate::Matrix{T}
    logincidence::Matrix{T}
    draw_peaks::Vector{Tuple{Float64, T}}   # each draw's own peak (time, log incidence)
end

function WaveForecast(post::WavePosterior{T}, w::AbstractWave, h, t, tanchor, nextwaves, growth_rate,
        logincidence, draw_peaks) where {T}
    return WaveForecast{T, typeof(post), typeof(w)}(post, w, h, t, tanchor, nextwaves, growth_rate,
        logincidence, draw_peaks)
end

"""
    WaveForecast{T}(fc::WaveForecast)

Copy `fc` with its trajectories and next waves stored as `T`, typically `Float32` to halve their memory,
and its posterior converted to [`WavePosterior{T}`](@ref WavePosterior), which drops the chain. The wave
and the times are shared with `fc`. The copy equals the forecast `predict` gives from the converted
posterior up to rounding.

```julia
fc32 = WaveForecast{Float32}(predict(post, 0:28))
```
"""
function WaveForecast{T}(fc::WaveForecast) where {T <: AbstractFloat}
    return WaveForecast(WavePosterior{T}(fc.posterior), fc.wave, fc.h, fc.t, fc.tanchor,
        [_stored(T, ν) for ν in fc.nextwaves],
        Matrix{T}(fc.growth_rate), Matrix{T}(fc.logincidence), [(a, T(x)) for (a, x) in fc.draw_peaks])
end

function Base.getproperty(fc::WaveForecast, name::Symbol)
    name === :incidence && return exp.(getfield(fc, :logincidence))
    name === :incidence_peak && return _incidence_peak(fc)
    name === :trel && return getfield(fc, :t) .- getfield(fc, :wave).tstart
    return getfield(fc, name)
end

function Base.propertynames(::WaveForecast, private::Bool = false)
    (Base.front(fieldnames(WaveForecast))..., :incidence,
        :incidence_peak, :trel, (private ? (:draw_peaks,) : ())...)
end

"""
    mean(fc::WaveForecast)
    median(fc::WaveForecast)
    quantile(fc::WaveForecast, p)

Return a `NamedTuple` of the mean, median or quantile `p` over the draws of `growth_rate`,
`logincidence` and `incidence` at each time `fc.t`; several levels `p` give a times × levels matrix for
each. Each is summarised from its own draws, so the mean incidence is not `exp` of the mean log incidence.
"""
Statistics.mean(fc::WaveForecast) = _summarise_draws(x -> mean(x), fc)
Statistics.median(fc::WaveForecast) = _summarise_draws(x -> median(x), fc)
Statistics.quantile(fc::WaveForecast, p::Real) = _summarise_draws(x -> quantile(x, p), fc)
function Statistics.quantile(fc::WaveForecast, p)
    return _summarise_draws(fc; matrix = true) do x
        [quantile(x, q) for q in p]
    end
end

function _summarise_draws(f, fc; matrix = false)
    over(X) = matrix ? permutedims(reduce(hcat, [f(c) for c in eachcol(X)])) :
              [f(c) for c in eachcol(X)]
    return (growth_rate = over(fc.growth_rate), logincidence = over(fc.logincidence),
        incidence = over(fc.incidence))
end

"""
    predict(post::WavePosterior, h; logincidence_mean, logincidence_std, nextwave, residual = true, rng)
    predict(post::WavePosterior; logincidence_mean, logincidence_std, residual = true, rng)

Forecast the current wave of `post` at horizons `h` from its last observation, continuing with the
waves after it, and return a [`WaveForecast`](@ref). Each posterior draw gives one trajectory. A number
`h` means the daily horizons `0:h`, from the last observation, where the forecast joins the data. (R's
`forecast(fit, h)` takes `1:h`.) Without
horizons, return the whole wave at its own times instead, past or current, started at its first
observation: how the fitted growth rates, integrated, reproduce the incidence.

A past wave ends at its `T` and has no waves after it, so its horizons count back from `T` and must be
`≤ 0`, and it takes no `nextwave`. A number `h ≤ 0` means the daily horizons from `h` to `0`, ending at `T`:
`predict(past, -14)` starts 14 days before the wave's end, and `predict(past, -past.wave.T)` covers the
whole wave, as `predict(past)` does on its observation times. The posterior has seen the whole wave, so
this is the fit started late, not a forecast of data it has not seen: for that, fit a
[`CurrentWave`](@ref) to the data up to the earlier date.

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
  ([`AbstractWavePrior`](@ref EpidemicRates.AbstractWavePrior)), drawn afresh for each draw; a
  [`WaveParams`](@ref), the same for every draw; or `nothing`, a growth rate of zero after the wave. The
  default is the prior of the fit refitted with the current wave added, if it was fitted to past
  waves, or else the prior of the fit.
- `residual`: include the residual `f` of the model, conditioned on each draw's data and integrated into
  the log incidence (independent noise for a [`WhiteResidual`](@ref), a smooth path for a
  [`GPResidual`](@ref)); `false` forecasts the four-phase wave alone.
"""
function StatsAPI.predict(
        post::WavePosterior{<:Any, <:Any, <:CurrentWave}, h::AbstractVector{<:Real};
        logincidence_mean = post.wave.logincidence_mean, logincidence_std = post.wave.logincidence_std,
        nextwave = _with_wave(post.model.prior, post), residual::Bool = true,
        rng::AbstractRNG = Random.default_rng())
    w = _with_logincidence(post.wave, logincidence_mean, logincidence_std)
    return _predict_horizons(post, w, h; nextwave, residual, rng)
end

function StatsAPI.predict(post::WavePosterior{<:Any, <:Any, <:CurrentWave}, h::Real; kwargs...)
    h ≥ 0 ||
        throw(DomainError(h, "a number of days ahead must be non-negative; give negative \
        horizons as a range, as -7:h."))
    return predict(post, 0:h; kwargs...)
end

function StatsAPI.predict(
        post::WavePosterior{<:Any, <:Any, <:PastWave}, h::AbstractVector{<:Real};
        logincidence_mean = post.wave.logincidence_mean, logincidence_std = post.wave.logincidence_std,
        residual::Bool = true, rng::AbstractRNG = Random.default_rng())
    all(≤(0), h) ||
        throw(DomainError(h, "a past wave ends at T and has no waves after it; give horizons ≤ 0, \
        counted back from T."))
    w = _with_logincidence(post.wave, logincidence_mean, logincidence_std)
    return _predict_horizons(post, w, h; nextwave = nothing, residual, rng)
end

# Daily from `h` to the wave's end, which the grid keeps when `h` is not a whole number of days.
function StatsAPI.predict(post::WavePosterior{<:Any, <:Any, <:PastWave}, h::Real; kwargs...)
    h ≤ 0 ||
        throw(DomainError(h, "a past wave ends at T and has no waves after it; give a number of days \
        back from T, ≤ 0, as -14."))
    return predict(post, reverse(0:-1:h); kwargs...)
end

# The draws at the horizons `h` from the wave's end, started at the earliest horizon if it is negative.
function _predict_horizons(post, w, h; nextwave, residual, rng)
    isempty(h) && throw(ArgumentError("give at least one horizon."))
    h = collect(Float64, h)
    τ = _tend(w) .+ h
    all(≥(0), τ) || throw(DomainError(h, "horizons must not reach before the wave start."))
    h0 = min(minimum(h), 0.0)
    return _forecast(post, τ, _tend(w) + h0, w; t = _tend_abs(w) .+ h, tanchor = _tend_abs(w) + h0, h,
        nextwave, residual, rng)
end

function StatsAPI.predict(
        post::WavePosterior; logincidence_mean = post.wave.logincidence_mean,
        logincidence_std = post.wave.logincidence_std, residual::Bool = true,
        rng::AbstractRNG = Random.default_rng())
    w = _with_logincidence(post.wave, logincidence_mean, logincidence_std)
    return _forecast(post, w.τ, first(w.τ), w; t = w.t, tanchor = first(w.t), nextwave = nothing,
        residual, rng)
end

# The wave with the log incidence to start from: the current wave's aligned to its end, a past wave's its own.
function _with_logincidence(w, x, s)
    isnothing(x) &&
        throw(ArgumentError("no log incidence to start from; give logincidence_mean (and \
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
        v isa AbstractVector && length(v) != length(w) &&
            throw(DimensionMismatch("$name has \
            $(length(v)) entries and the wave $(length(w)); give the wave's slice, as $name[post.wave.i]."))
    end
    return PastWave(w; logincidence_mean = x, logincidence_std = s)
end

# The wave's end, on the wave clock and in absolute time.
_tend(w::PastWave) = w.T
_tend(w::CurrentWave) = last(w.τ)
_tend_abs(w::PastWave) = w.tstart + w.T
_tend_abs(w::CurrentWave) = last(w.t)

# The last `n` entries of a vector longer than the wave, aligned to the analysis date.
_clip_end(x, _) = x
_clip_end(x::AbstractVector, n) = length(x) > n ? x[(end - n + 1):end] : x

# Draws at the times `τ` on the wave clock from the log incidence of the wave `w` at `ta`, or from zero if it
# has none (as the plots of the growth rate do, which do not depend on it). Stored at the absolute times `t`.
function _forecast(post, τ, ta, w = post.wave; t = w.tstart .+ τ, tanchor = w.tstart + ta,
        h = τ .- _tend(w), nextwave, residual, rng = Random.default_rng())
    x = something(w.logincidence_mean, 0.0)
    s = isnothing(w.logincidence_mean) ? 0.0 : w.logincidence_std
    μ, σ = _at(x, w, ta), _at(s, w, ta)
    next = _nextwave(nextwave, post)
    g = residual ? _grid(post.model.residual, post, ta, τ) : nothing
    F = residual ? _residual_paths(rng, post.model.residual, post, g) : nothing
    # Each draw is computed in Float64 and stored as the posterior's type T.
    T = _floattype(post)
    D = length(post)
    rate = Matrix{T}(undef, D, length(τ))
    logx = similar(rate)
    peaks = Vector{Tuple{Float64, T}}(undef, D)
    nextwaves = Vector{Vector{Tuple{Float64, WaveParams{T}}}}(undef, D)
    for (d, θ) in enumerate(vec(post.wave_params))
        θ = _f64(θ)
        offset = μ + σ * randn(rng) - logincidence(θ, ta)
        ν = _following(rng, next, duration(θ), maximum(τ))
        nextwaves[d] = _stored(T, ν, w.tstart)
        if isnothing(F)
            rate[d, :] = _mean_rate.(Ref(θ), Ref(ν), τ)
            logx[d, :] = offset .+ _mean_logincidence.(Ref(θ), Ref(ν), τ)
            tz = inflections(θ).T_zero
            peaks[d] = tz > ta ? (w.tstart + tz, offset + logincidence(θ, tz)) : (NaN, -Inf)
        else
            f = view(F, d, :)
            r = _mean_rate.(Ref(θ), Ref(ν), g) .+ f
            lx = offset .+ _mean_logincidence.(Ref(θ), Ref(ν), g) .+ _cumtrapz(g, f)
            j = searchsortedfirst.(Ref(g), τ)
            rate[d, :], logx[d, :] = r[j], lx[j]
            tp, lp = _trajectory_peak(θ, g, r, lx)
            peaks[d] = (w.tstart + tp, lp)
        end
    end
    return WaveForecast(post, w, h, t, tanchor, nextwaves, rate, logx, peaks)
end

function _mean_rate(θ, ν, s)
    growth_rate(θ, s) + sum(((a, η),) -> growth_rate(η, s - a), ν; init = 0.0)
end
function _mean_logincidence(θ, ν, s)
    return logincidence(θ, s) + sum(((a, η),) -> logincidence(η, s - a), ν; init = 0.0)
end

# The times at which the residual is drawn: the forecast times, and a grid from the start fine enough to
# integrate it, the step of the observations for white noise and finer for a short lengthscale.
_step(w) = length(w.τ) > 1 ? median(diff(w.τ)) : 1.0
_grid(::WhiteResidual, post, ta, t) = _gridded(_step(post.wave), ta, t)
function _grid(::GPResidual, post, ta, t)
    _gridded(min(_step(post.wave), Float64(quantile(vec(_l(post)), 0.05)) / 4), ta, t)
end
function _gridded(δ, ta, t)
    tmax = maximum(t)
    return sort!(unique!([collect(range(ta, tmax; length = ceil(Int, (tmax - ta) / δ) + 1));
                          t]))
end

# The incidence peak of a trajectory: its highest point on the grid within the current wave, unless that
# is the grid's start (the peak came before the forecast) or the grid ends first, where the wave's own zero
# crossing is the peak if it lies beyond. The wave's end allows for the rounding of its durations: a past
# wave's grid ends at its `T`, which the durations of a draw stored in Float32 sum to only approximately.
function _trajectory_peak(θ, g, r, lx)
    K = something(findlast(≤(duration(θ) * (1 + 1e-6)), g), 0)
    K < 2 && return (NaN, -Inf)
    k = argmax(view(lx, 1:K))
    if k == length(g)
        tz = inflections(θ).T_zero
        tz > last(g) &&
            return (tz, last(lx) + logincidence(θ, tz) - logincidence(θ, last(g)))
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
    τ = w.τ
    first(τ) ≤ ta ||
        throw(DomainError(w.tstart + ta, "the forecast starts at $(w.tstart + ta), before the first \
        observation $(first(w.t)) of the log incidence."))
    i = clamp(searchsortedlast(τ, ta), 1, max(1, length(τ) - 1))
    i == length(τ) && return x[i]
    return x[i] + (x[i + 1] - x[i]) * (ta - τ[i]) / (τ[i + 1] - τ[i])
end

# The highest observed log incidence of the wave (not necessarily a peak), or `nothing` without one.
function _observed_max(w)
    x = w.logincidence_mean
    isnothing(x) && return nothing
    k = argmax(x)
    return (time = w.t[k], logincidence = x[k])
end

# A sampler of the waves after the current one.
_nextwave(::Nothing, _) = nothing
_nextwave(θ::WaveParams, _) = θ
_nextwave(p::AbstractWavePrior, post) = (post.model, marginals(p, post.model, post.wave))

_following(_, ::Nothing, _, _) = Tuple{Float64, WaveParams{Float64}}[]

# The next waves of a draw as stored in a forecast of type T, their starts shifted by `t0` to absolute time.
function _stored(::Type{T}, ν, t0 = 0.0) where {T}
    return Tuple{Float64, WaveParams{T}}[(t0 + a, WaveParams{T}(η)) for (a, η) in ν]
end
function _following(rng, next, start, tmax)
    waves = Tuple{Float64, WaveParams{Float64}}[]
    while start ≤ tmax
        θ = _draw_wave(rng, next)
        push!(waves, (start, θ))
        start += duration(θ)
    end
    return waves
end

_draw_wave(_, θ::WaveParams) = WaveParams{Float64}(θ.A_peak, θ.A_trough, θ.Δ, θ.κ, θ.pre, θ.post, θ.A_onset,
    θ.A_end, θ.ramp)
function _draw_wave(rng, (m, p)::Tuple)
    κ = _draw_shape(rng, m.shape, _padded(m), p)
    T, A_peak, A_trough = rand(rng, p.T), rand(rng, p.A_peak), rand(rng, p.A_trough)
    _padded(m) || return WaveParams(A_peak, A_trough,
        _durations(T, rand(rng, p.p_peak), rand(rng, p.p_zero), rand(rng, p.p_trough)), κ)
    Δ = _durations(T, rand(rng, p.p_onset), rand(rng, p.p_end), rand(rng, p.p_peak),
        rand(rng, p.p_zero), rand(rng, p.p_trough))
    lv = _leveled(m) ? (rand(rng, p.q_onset) * A_peak, rand(rng, p.q_end) * A_trough) : (0.0, 0.0)
    rp = m.padding isa LinearPadding ? _linear_ramp(m.shape) :
         !(m.padding isa CurvedPadding) ? nothing :
         m.shape isa SmoothShape ? _SMAX .* (rand(rng, p.μ_edge), rand(rng, p.μ_onset), rand(rng, p.μ_end)) :
         (rand(rng, p.κ_onset), rand(rng, p.κ_end))
    return WaveParams(A_peak, A_trough, Δ, κ, lv, rp)
end

_draw_shape(_, s::FixedShape, _, _) = s.κ
_draw_shape(rng, ::SmoothShape, padded, p) = padded ? Slopes(1.0, rand(rng, p.s_zero), 1.0) :
    Slopes(_SMAX * rand(rng, p.μ_onset), rand(rng, p.s_zero), _SMAX * rand(rng, p.μ_end))
_draw_shape(rng, s::ContinuousShape, _, p) = s.shared ? rand(rng, p.κ) : map(k -> rand(rng, p[k]), _KAPPAS)

function _incidence_peak(fc)
    obs = _observed_max(fc.wave)
    n = length(fc.draw_peaks)
    time, value = fill(NaN, n), fill(NaN, n)
    for (d, (tz, lz)) in enumerate(fc.draw_peaks)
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
    print(io, "  ", size(fc.growth_rate, 1), " draws at ",
        length(fc.h), " horizons ", first(fc.h), "…",
        last(fc.h))
    any(!isempty, fc.nextwaves) &&
        print(io, "; next waves per draw ", minimum(length, fc.nextwaves), "…",
            maximum(length, fc.nextwaves))
    println(io)
    println(io, "  trajectories (draws × times): growth_rate, logincidence, incidence; also incidence_peak")
    print(io, "  fields: posterior, wave, h, t, tanchor, nextwaves")
end
