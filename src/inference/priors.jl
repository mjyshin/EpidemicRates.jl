## Priors ##

"""
    DefaultPrior(; duration = nothing, spread = 1.0)

Weakly informative prior scaled by the data, log-normal in every positive coordinate, with medians:

- the amplitudes: half the range `a` of the rates;
- the duration `T`: the duration scale `D`;
- `ϵ`: a tenth of `a`;
- a sampled lengthscale of a [`GPResidual`](@ref): `D/12`, a third of a phase, so that the residual
  stays below the scale of the phases.

`spread` is the coefficient of variation of each, its standard deviation over its mean, so
`spread = 0.1` is a standard deviation of a tenth of the mean; the log-scale standard deviation is
`√log(1 + spread²)`. The timing fractions `p_peak`, `p_zero` and `p_trough` are `Beta(2, 2)`, centred
on equal phases, and the bounded `κ` is uniform on its interval. A [`PastWave`](@ref) sets the
duration scale to its `T`; a [`CurrentWave`](@ref) needs `duration`.
"""
struct DefaultPrior <: AbstractWavePrior
    duration::Union{Nothing, Float64}
    spread::Float64
    function DefaultPrior(; duration::Union{Nothing, Real} = nothing, spread::Real = 1.0)
        isnothing(duration) || duration > 0 ||
            throw(DomainError(duration, "duration must be positive."))
        spread > 0 || throw(DomainError(spread, "spread must be positive."))
        return new(duration, spread)
    end
end

_durationscale(p::DefaultPrior, w::PastWave) = something(p.duration, w.T)
function _durationscale(p::DefaultPrior, ::CurrentWave)
    isnothing(p.duration) && throw(ArgumentError("a current wave has no duration to scale \
        DefaultPrior: fit a prior to past waves or give DefaultPrior(duration = …)."))
    return p.duration
end

function marginals(p::DefaultPrior, m::WaveModel, w::AbstractWave)
    lo, hi = extrema(w.growth_rate_mean)
    a = (hi - lo) / 2
    a > 0 ||
        throw(ArgumentError("the rates are constant, so they cannot scale DefaultPrior."))
    D = _durationscale(p, w)
    σ = sqrt(log1p(p.spread^2))
    ln(m) = LogNormal(log(m), σ)
    l = _sampled_l(m.residual) ? (l = ln(D / 12),) : (;)
    return (;
        A_peak = ln(a), A_trough = ln(a), T = ln(D), p_peak = Beta(2, 2), p_zero = Beta(2, 2),
        p_trough = Beta(2, 2), ϵ = ln(a / 10), l..., _default_shape(m.shape)...)
end

_default_shape(::FixedShape) = (;)
_default_shape(s::ContinuousShape) = (κ = Uniform(s.lower, s.upper),)

"""
    IndependentPrior(; wave_size = true)
    IndependentPrior(marginals::NamedTuple)

Product prior over the coordinates. Construct it unfitted and fit it to past waves with
`fit(IndependentPrior(), posteriors)`, or give the marginals directly. A fitted prior keeps the
thinned draws of each wave it was fitted to, so that a wave can be added later, as [`predict`](@ref)
does with the current wave.

- `wave_size`: whether to fit the marginal on the wave size below; `false` gives the model of [1] in
  [`WaveModel`](@ref).

An optional marginal `wave_size` on the cumulative incidence of a whole wave links the wave's shape to
the level it has reached: a current wave's size is its observed incidence so far, plus the model's incidence
from its last observation to its end, so a wave must reach a plausible size from where it stands now. This
measures the current wave as [`segment`](@ref) measures the past waves, and as [`predict`](@ref) continues it. Fitting sets it when at least two of the past waves
have a `wave_size` (which [`segment`](@ref) measures given the log incidence), unless
`wave_size = false`. It applies to a [`CurrentWave`](@ref) with `logincidence_mean`, and is ignored
otherwise.
"""
struct IndependentPrior{M <: Union{Nothing, NamedTuple}, D} <: AbstractWavePrior
    wave_size::Bool
    marginals::M
    waves::D
end
IndependentPrior(; wave_size::Bool = true) = IndependentPrior(wave_size, nothing, nothing)
IndependentPrior(m::NamedTuple) = IndependentPrior(haskey(m, :wave_size), m, nothing)

function marginals(p::IndependentPrior, m::WaveModel, ::AbstractWave)
    isnothing(p.marginals) &&
        throw(ArgumentError("the prior is unfitted: use fit(IndependentPrior(…), posteriors)."))
    need = (:A_peak, :A_trough, :T, _FRACTIONS..., :ϵ,
        (_sampled_l(m.residual) ? (:l,) : ())...,
        (m.shape isa FixedShape ? () : (:κ,))...)
    missing_keys = filter(k -> !haskey(p.marginals, k), need)
    isempty(missing_keys) || throw(ArgumentError("the prior lacks the coordinates \
        $(missing_keys) of this model; fit it with the same `shape` and `residual`."))
    _check_shapeprior(m.shape, get(p.marginals, :κ, nothing))
    need = haskey(p.marginals, :wave_size) ? (need..., :wave_size) : need
    return NamedTuple{need}(map(k -> p.marginals[k], need))
end

_check_shapeprior(::FixedShape, _) = nothing
function _check_shapeprior(::ContinuousShape, d)
    d isa ContinuousUnivariateDistribution ||
        throw(ArgumentError("a continuous κ needs a continuous prior."))
    return nothing
end

"""
    fit(prior::IndependentPrior, posteriors; model = first(posteriors).model)

Fit the prior to the pooled posterior draws of past waves, with equal weight per wave, each marginal by
maximum likelihood: the amplitudes, the duration `T`, `ϵ` and a sampled `l` by log-normals, the timing
fractions by Betas, a continuous `κ` by a Beta rescaled to its interval, and the `wave_size` by a
log-normal on the waves' observed sizes, one per wave. With `prior.wave_size = false` the size is left out even when the waves have sizes, and a prior
refitted with a further wave, as [`predict`](@ref) does, keeps the choice.
"""
function fit(p::IndependentPrior, posts::AbstractVector{<:WavePosterior};
        model::WaveModel = first(posts).model)
    isempty(posts) && throw(ArgumentError("no posteriors to fit the prior to."))
    return _fit_waves(p.wave_size, model, map(_thin, posts))
end

# The draws of one wave that a prior is fitted to.
function _thin(post::WavePosterior)
    (θ = vec(post.wave_params), ϵ = vec(_ϵ(post)),
        l = (l = _l(post); isnothing(l) ? nothing : vec(l)),
        wave_size = post.wave isa PastWave ? post.wave.wave_size : nothing)
end

function _fit_waves(use_size, model, waves)
    n = minimum(w -> length(w.θ), waves)
    thin(x) = x[round.(Int, range(1, length(x), n))]
    waves = map(
        w -> (θ = thin(w.θ), ϵ = thin(w.ϵ), l = isnothing(w.l) ? nothing : thin(w.l),
            w.wave_size),
        waves)
    θs = reduce(vcat, [w.θ for w in waves])
    ϵs = reduce(vcat, [w.ϵ for w in waves])
    names = (:A_peak, :A_trough, :T)
    coords = NamedTuple{names}(map(k -> fit(LogNormal, [_quantity(θ, k) for θ in θs]), names))
    fr = map(_fractions, θs)
    coords = merge(coords, NamedTuple{_FRACTIONS}(map(
        k -> fit(Beta, clamp.(getindex.(fr, k), eps(), 1 - eps())), _FRACTIONS)))
    κ = _fit_shape(model.shape, θs)
    l = _sampled_l(model.residual) ?
        (l = fit(LogNormal, reduce(vcat, [w.l for w in waves])),) : (;)
    sizes = [w.wave_size for w in waves if !isnothing(w.wave_size)]
    size = use_size && length(sizes) ≥ 2 ? (wave_size = fit(LogNormal, sizes),) : (;)
    marg = (; coords..., ϵ = fit(LogNormal, ϵs), l..., κ..., size...)
    return IndependentPrior(use_size, marg, (; model, draws = waves))
end

# The prior refitted with one more wave, if it was fitted to waves; otherwise the prior itself.
_with_wave(p::AbstractWavePrior, _) = p
function _with_wave(p::IndependentPrior, post::WavePosterior)
    isnothing(p.waves) && return p
    return _fit_waves(p.wave_size, p.waves.model, [p.waves.draws; _thin(post)])
end

_fit_shape(::FixedShape, _) = (;)
function _fit_shape(s::ContinuousShape, θs)
    w = s.upper - s.lower
    u = [clamp((θ.κ - s.lower) / w, eps(), 1 - eps()) for θ in θs]
    return (κ = s.lower + w * fit(Beta, u),)
end
