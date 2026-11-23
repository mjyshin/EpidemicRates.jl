## Forecast ##

"""
    WaveForecast

The result of [`predict`](@ref): forecast draws of the current wave and the waves after it at horizons
`h` after the last observation, which are the times `t` on the wave clock. Index it by name for a
matrix of draws × horizons: `fc[:rate]`, `fc[:log_incidence]` or `fc[:incidence]`, and use
`quantile(fc, name, p)` and [`incidence_peak`](@ref)`(fc)` to summarise it.

Public fields: `posterior`, the [`WavePosterior`](@ref) forecast from; `h` and `t`; `nextwaves`, the
waves drawn after the current one for each draw, as `(start, θ)` on the wave clock.
"""
struct WaveForecast{P <: WavePosterior, F}
    posterior::P
    h::Vector{Float64}
    t::Vector{Float64}
    nextwaves::Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}
    rate::Matrix{Float64}
    log_incidence::Matrix{Float64}
    offset::Vector{Float64}
    observed::Union{Nothing, @NamedTuple{time::Float64, log_incidence::Float64}}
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
    predict(post::WavePosterior, h; logx_mean, logx_std = 0, nextwave, inverse = exp, rng)

Forecast the current wave of `post` at horizons `h ≥ 0` after its last observation, continuing with
the waves after it, and return a [`WaveForecast`](@ref). Each posterior draw gives one trajectory.

- `logx_mean`, `logx_std`: the log incidence of the current wave, at its observations (a vector, as
  `logx[post.wave.i]`) or at the last one (a number). Each draw anchors the log incidence at the last
  observation at a draw from `Normal(logx_mean, logx_std)` and integrates its rate from there. A vector
  `logx_mean` also gives the observed incidence peak to [`incidence_peak`](@ref).
- `nextwave`: what follows the current wave, wave after wave, as far as the horizons reach: a prior
  ([`AbstractWavePrior`](@ref EpiRates.AbstractWavePrior)), drawn afresh for each draw; a
  [`WaveParams`](@ref), the same for every draw; or `nothing`, a rate of zero after the wave. The
  default is the prior of the fit refitted with the current wave added, if it was fitted to past
  waves, or else the prior of the fit.
- `inverse`: the inverse of the transform of the incidence, `exp` for a log transform; `expm1` for log1p.
"""
function StatsAPI.predict(post::WavePosterior{<:Any, <:CurrentWave}, h::AbstractVector{<:Real};
        logx_mean, logx_std = 0, nextwave = _with_wave(post.model.prior, post), inverse = exp,
        rng::AbstractRNG = Random.default_rng())
    isempty(h) && throw(ArgumentError("give at least one horizon."))
    all(≥(0), h) || throw(DomainError(h, "horizons must be non-negative."))
    w = post.wave
    μ, σ = _anchor(logx_mean, logx_std, length(w.t))
    next = _nextwave(nextwave, post)
    h = collect(Float64, h)
    t = w.tlast .+ h
    D = length(post)
    rate = Matrix{Float64}(undef, D, length(h))
    logx = similar(rate)
    offset = Vector{Float64}(undef, D)
    nextwaves = Vector{Vector{Tuple{Float64, WaveParams{Float64}}}}(undef, D)
    for (d, θ) in enumerate(vec(post.draws))
        offset[d] = μ + σ * randn(rng) - log_incidence(θ, w.tlast)
        nextwaves[d] = _following(rng, next, duration(θ), last(t))
        for (j, tj) in enumerate(t)
            rate[d, j] = growth_rate(θ, tj) + sum(((s, ν),) -> growth_rate(ν, tj - s), nextwaves[d];
                init = 0.0)
            logx[d, j] = offset[d] + log_incidence(θ, tj) +
                         sum(((s, ν),) -> log_incidence(ν, tj - s), nextwaves[d]; init = 0.0)
        end
    end
    return WaveForecast(post, h, t, nextwaves, rate, logx, offset, _observed(logx_mean, w), inverse)
end

function _anchor(μ, σ, n)
    μ isa AbstractVector && length(μ) != n &&
        throw(DimensionMismatch("logx_mean has $(length(μ)) entries; the wave has $n observations."))
    s = Float64(last(σ))
    s ≥ 0 || throw(DomainError(s, "logx_std must be non-negative."))
    return Float64(last(μ)), s
end

_observed(::Real, _) = nothing
function _observed(μ::AbstractVector, w)
    k = argmax(μ)
    return (time = w.t[k], log_incidence = Float64(μ[k]))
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
A draw whose rate crosses zero after the last observation peaks there; otherwise, or if the observed
peak is higher, the peak is the observed one, given by a vector `logx_mean` to [`predict`](@ref) (and
`NaN` without it).
"""
function incidence_peak(fc::WaveForecast)
    tlast, obs = fc.posterior.wave.tlast, fc.observed
    n = length(fc.offset)
    time, value = fill(NaN, n), fill(NaN, n)
    for (d, θ) in enumerate(vec(fc.posterior.draws))
        tz = inflections(θ).T_zero
        lz = tz > tlast ? fc.offset[d] + log_incidence(θ, tz) : -Inf
        if !isnothing(obs) && obs.log_incidence ≥ lz
            time[d], value[d] = obs.time, fc.inverse(obs.log_incidence)
        elseif tz > tlast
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
