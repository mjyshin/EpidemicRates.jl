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
on equal phases; with padding, `p_onset` is `Beta(1.5, 6)` and `p_end` is `Beta(6, 1.5)`, short padding
before and after the four phases, and the levels `q_onset` and `q_end` are `Beta(1.5, 6)`, low rates there;
these vanish at the boundary, against a funnel there. Each bounded `κ` is uniform on its interval. The
slope `s_zero` of a [`SmoothShape`](@ref) is log-normal with median 1.5, near the `π/2` of a sine-like
crossing, and log-scale standard deviation 0.5; without padding, `s_onset` and `s_end` are `2.1 μ` with
`μ ~ Beta(3, 3.3)`, centred on 1. A [`PastWave`](@ref) sets the duration scale to its `T`; a
[`CurrentWave`](@ref) needs `duration`.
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
        p_trough = Beta(2, 2), _default_padding(m.padding)...,
        ϵ = ln(a / 10), l..., _default_shape(m.shape, _padded(m))..., _default_ramp(m.padding, m.shape)...)
end

# Short padding and low levels, with priors that vanish at the boundary, against a funnel there.
function _default_padding(p::AbstractPadding)
    _padded(p) || return (;)
    t = (p_onset = Beta(1.5, 6), p_end = Beta(6, 1.5))
    return _leveled(p) ? (; t..., q_onset = Beta(1.5, 6), q_end = Beta(1.5, 6)) : t
end
# Curved ramps: each κ uniform, each slope fraction centred on a straight ramp.
function _default_ramp(p::AbstractPadding, shape)
    k = _ramp_keys(p, shape)
    return NamedTuple{k}(map(_ -> shape isa SmoothShape ? Beta(3, 3.3) : Uniform(-1, 1), k))
end

_default_shape(::FixedShape, _) = (;)
# The slope at the zero crossing near that of quarter sines on equal phases, π/2 relative to the mean slope
# from peak to trough; without padding, the slopes at the wave's start and end centred on 1, a straight start.
_default_shape(::SmoothShape, padded) = padded ? (s_zero = LogNormal(log(1.5), 0.5),) :
    (μ_onset = Beta(3, 3.3), s_zero = LogNormal(log(1.5), 0.5), μ_end = Beta(3, 3.3))
_default_shape(s::ContinuousShape, padded) = NamedTuple{_shape_keys(s, padded)}(
    map(_ -> Uniform(s.lower, s.upper), _shape_keys(s, padded)))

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
    need = (:A_peak, :A_trough, :T, _fraction_keys(m)..., :ϵ,
        (_sampled_l(m.residual) ? (:l,) : ())...,
        _shape_keys(m)...)
    missing_keys = filter(k -> !haskey(p.marginals, k), need)
    isempty(missing_keys) || throw(ArgumentError("the prior lacks the coordinates \
        $(missing_keys) of this model."))
    foreach(k -> _check_shapeprior(m.shape, p.marginals[k]), _shape_keys(m.shape, _padded(m)))
    need = haskey(p.marginals, :wave_size) ? (need..., :wave_size) : need
    return NamedTuple{need}(map(k -> p.marginals[k], need))
end

_check_shapeprior(::FixedShape, _) = nothing
_check_shapeprior(::SmoothShape, _) = nothing
function _check_shapeprior(::ContinuousShape, d)
    d isa ContinuousUnivariateDistribution ||
        throw(ArgumentError("a continuous κ needs a continuous prior."))
    return nothing
end

"""
    fit(prior::IndependentPrior, posteriors)

Fit the prior to the pooled posterior draws of past waves, with equal weight per wave, each marginal by
maximum likelihood: the amplitudes, the duration `T`, `ϵ` and a sampled `l` by log-normals, the timing
and level fractions by Betas with shapes of at least 1, each sampled `κ` by a Beta rescaled to its
interval, `s_zero` by a log-normal, and the `wave_size` by a
log-normal on the waves' observed sizes, one per wave. With `prior.wave_size = false` the size is left out even when the waves have sizes, and a prior
refitted with a further wave, as [`predict`](@ref) does, keeps the choice.
"""
function fit(p::IndependentPrior, posts::AbstractVector{<:WavePosterior})
    isempty(posts) && throw(ArgumentError("no posteriors to fit the prior to."))
    model = first(posts).model
    for post in posts
        _check_likelihood(model, post.model, "another past wave was fitted with")
    end
    return _fit_waves(p.wave_size, model, map(_thin, posts))
end

# A prior learned from past waves is over the parameters of the likelihood they were fitted with: their
# shape, padding and residual. It is learned from waves fitted with one likelihood, and placed on a model
# with that likelihood. A default prior, or one built from marginals, adapts to any model.
_check_likelihood(::AbstractWavePrior, _, _) = nothing
function _check_likelihood(p::IndependentPrior, m, what)
    isnothing(p.waves) || _check_likelihood(p.waves.model, m, what)
    return nothing
end
function _check_likelihood(learned::WaveModel, m, what)
    for k in (:shape, :padding, :residual)
        getfield(learned, k) == getfield(m, k) || throw(ArgumentError("the prior is learned from waves \
            fitted with $k = $(getfield(learned, k)), but $what $k = $(getfield(m, k)); fit every wave with \
            one model, and place the learned prior on it with WaveModel(model; prior)."))
    end
    return nothing
end

# The draws of one wave that a prior is fitted to.
function _thin(post::WavePosterior)
    (θ = map(_f64, vec(post.wave_params)), ϵ = Float64.(vec(_ϵ(post))),
        l = (l = _l(post); isnothing(l) ? nothing : Float64.(vec(l))),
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
    fk = _fraction_keys(model)
    coords = merge(coords, NamedTuple{fk}(map(
        k -> _fit_fraction(clamp.(getindex.(fr, k), eps(), 1 - eps())), fk)))
    κ = (; _fit_shape(model.shape, _padded(model), θs)..., _fit_ramp(model.padding, model.shape, θs)...)
    l = _sampled_l(model.residual) ?
        (l = fit(LogNormal, reduce(vcat, [w.l for w in waves])),) : (;)
    sizes = [w.wave_size for w in waves if !isnothing(w.wave_size)]
    size = use_size && length(sizes) ≥ 2 ? (wave_size = fit(LogNormal, sizes),) : (;)
    marg = (; coords..., ϵ = fit(LogNormal, ϵs), l..., κ..., size...)
    return IndependentPrior(use_size, marg, (; model, draws = waves))
end

# A Beta fitted to fractions, its shapes floored at 1: a shape below 1 puts an infinite density at a boundary
# the fractions never reach, a funnel in the sampler's logit space.
_fit_fraction(x) = (d = fit(Beta, x); Beta(max(d.α, 1.0), max(d.β, 1.0)))

# The prior refitted with one more wave, if it was fitted to waves; otherwise the prior itself.
_with_wave(p::AbstractWavePrior, _) = p
function _with_wave(p::IndependentPrior, post::WavePosterior)
    isnothing(p.waves) && return p
    return _fit_waves(p.wave_size, p.waves.model, [p.waves.draws; _thin(post)])
end

_fit_shape(::FixedShape, _, _) = (;)
function _fit_shape(::SmoothShape, padded, θs)
    s_zero = fit(LogNormal, [θ.κ.s_zero for θ in θs])
    padded && return (; s_zero)
    μ(k) = _fit_fraction([clamp(getfield(θ.κ, k) / _SMAX, eps(), 1 - eps()) for θ in θs])
    return (μ_onset = μ(:s_onset), s_zero, μ_end = μ(:s_end))
end
# A Beta rescaled to [lower, upper], fitted to curvatures there.
_fit_kappa(κs, lower, upper) = lower + (upper - lower) *
                               fit(Beta, [clamp((k - lower) / (upper - lower), eps(), 1 - eps()) for k in κs])
# A shared κ is fitted to the curvature of phase I, which a shared shape makes that of every phase.
function _fit_shape(s::ContinuousShape, _, θs)
    fitκ(i) = _fit_kappa([θ.κ[i] for θ in θs], s.lower, s.upper)
    s.shared && return (κ = fitκ(1),)
    return NamedTuple{_KAPPAS}(ntuple(fitκ, 4))
end
_fit_ramp(::AbstractPadding, _, _) = (;)
function _fit_ramp(::CurvedPadding, shape, θs)
    shape isa SmoothShape || return (κ_onset = _fit_kappa([θ.ramp[1] for θ in θs], -1, 1),
        κ_end = _fit_kappa([θ.ramp[2] for θ in θs], -1, 1))
    μ(i) = _fit_fraction([clamp(θ.ramp[i] / _SMAX, eps(), 1 - eps()) for θ in θs])
    return (μ_edge = μ(1), μ_onset = μ(2), μ_end = μ(3))
end
