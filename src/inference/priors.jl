## Priors ##

"""
    DefaultPrior(; duration = nothing, spread = 1.0)

Weakly informative prior scaled by the data, log-normal in every positive coordinate, with medians:

- the amplitudes: half the range `a` of the rates;
- the durations: equal phases, a quarter of the duration scale `D` each (the inflection times and `T`
  in proportion; the areas `0.3aD`);
- `ϵ`: a tenth of `a`;
- a sampled lengthscale of a [`GPResidual`](@ref): `D/12`, a third of a phase, so that the residual
  stays below the scale of the phases.

`spread` is the coefficient of variation of each, its standard deviation over its mean, so
`spread = 0.1` is a standard deviation of a tenth of the mean; the log-scale standard deviation is
`√log(1 + spread²)`. The bounded `κ` is uniform on its interval, and the phase fractions of
[`Fractions`](@ref) are Dirichlet(2, 2, 2, 2). A [`PastWave`](@ref) sets the duration scale to its `T`;
a [`CurrentWave`](@ref) needs `duration`.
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
    amps = _default_amplitudes(m.amplitudes, a, D, ln)
    times = _default_times(m.times, D, ln)
    l = _sampled_l(m.residual) ? (l = ln(D / 12),) : (;)
    return (; amps..., times..., ϵ = ln(a / 10), l..., _default_shape(m.shape)...)
end

_default_amplitudes(::Amplitudes, a, _, ln) = (A_peak = ln(a), A_trough = ln(a))
_default_amplitudes(::Areas, a, D, ln) = (rise = ln(0.3a * D), fall = ln(0.3a * D))

function _default_times(::Durations, D, ln)
    (Δ1 = ln(D / 4), Δ2 = ln(D / 4), Δ3 = ln(D / 4), Δ4 = ln(D / 4))
end
function _default_times(::InflectionTimes, D, ln)
    return (T_peak = ln(D / 4), T_zero = ln(D / 2), T_trough = ln(3D / 4), T = ln(D))
end
_default_times(::Fractions, D, ln) = (fractions = Dirichlet(4, 2.0), T = ln(D))

_default_shape(::FixedShape) = (;)
_default_shape(s::DiscreteShape) = (κ = Categorical(length(s.κ)),)
_default_shape(s::ContinuousShape) = (κ = Uniform(s.lower, s.upper),)

"""
    IndependentPrior(; positive = LogNormal, wave_size = true)
    IndependentPrior(marginals::NamedTuple)

Product prior over the coordinates. Construct it unfitted and fit it to past waves with
`fit(IndependentPrior(), posteriors)`, or give the marginals directly. A fitted prior keeps the
thinned draws of each wave it was fitted to, so that a wave can be added later, as [`predict`](@ref)
does with the current wave.

- `positive`: the distribution family of the positive coordinates (the amplitudes or areas, the
  durations or inflection times, `T`, `ϵ`, a sampled `l` and the `wave_size`). The others have their own:
  a Dirichlet for the phase fractions, a Beta rescaled to its interval for a continuous `κ`, and a
  Categorical for a discrete `κ`.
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
struct IndependentPrior{F, M <: Union{Nothing, NamedTuple}, D} <: AbstractWavePrior
    positive::F
    wave_size::Bool
    marginals::M
    waves::D
end
function IndependentPrior(; positive = LogNormal, wave_size::Bool = true)
    return IndependentPrior(positive, wave_size, nothing, nothing)
end
function IndependentPrior(m::NamedTuple)
    IndependentPrior(nothing, haskey(m, :wave_size), m, nothing)
end

function marginals(p::IndependentPrior, m::WaveModel, ::AbstractWave)
    isnothing(p.marginals) &&
        throw(ArgumentError("the prior is unfitted: use fit(IndependentPrior(…), posteriors)."))
    need = (coord_names(m.amplitudes)..., coord_names(m.times)..., :ϵ,
        (_sampled_l(m.residual) ? (:l,) : ())...,
        (m.shape isa FixedShape ? () : (:κ,))...)
    missing_keys = filter(k -> !haskey(p.marginals, k), need)
    isempty(missing_keys) || throw(ArgumentError("the prior lacks the coordinates \
        $(missing_keys) of this model; fit it with the same `times` and `amplitudes`."))
    _check_shapeprior(m.shape, get(p.marginals, :κ, nothing))
    need = haskey(p.marginals, :wave_size) ? (need..., :wave_size) : need
    return NamedTuple{need}(map(k -> p.marginals[k], need))
end

_check_shapeprior(::FixedShape, _) = nothing
function _check_shapeprior(::ContinuousShape, d)
    d isa ContinuousUnivariateDistribution ||
        throw(ArgumentError("a continuous κ needs a continuous \
        prior; this prior was fitted with a discrete κ."))
    return nothing
end
function _check_shapeprior(s::DiscreteShape, d)
    d isa Categorical ||
        throw(ArgumentError("a discrete κ needs a Categorical prior; this prior was \
        fitted with a continuous κ."))
    ncategories(d) == length(s.κ) || throw(ArgumentError("the prior weighs \
        $(ncategories(d)) values of κ but the shape has $(length(s.κ))."))
    return nothing
end

"""
    fit(prior::IndependentPrior, posteriors; model = first(posteriors).model, floor = 1e-3)

Fit the prior to the pooled posterior draws of past waves, with equal weight per wave: each positive
coordinate's marginal by maximum likelihood in `prior.positive`, the phase fractions by a Dirichlet, a
continuous `κ` by a Beta rescaled to its interval, the weights of a discrete `κ` as the mean
posterior weight, and the `wave_size` by maximum likelihood on the waves' observed sizes, one per wave.
With `prior.wave_size = false` the size is left out even when the waves have sizes, and a prior refitted
with a further wave, as [`predict`](@ref) does, keeps the choice.

!!! note
    Weights of a discrete `κ` below `floor` are raised to it, so no value is excluded for good.
"""
function fit(p::IndependentPrior, posts::AbstractVector{<:WavePosterior};
        model::WaveModel = first(posts).model, floor::Real = 1e-3)
    isnothing(p.positive) && throw(ArgumentError("give a distribution family to fit: \
        IndependentPrior(; positive = LogNormal)."))
    isempty(posts) && throw(ArgumentError("no posteriors to fit the prior to."))
    return _fit_waves(p.positive, p.wave_size, model, floor, map(_thin, posts))
end

# The draws of one wave that a prior is fitted to.
function _thin(post::WavePosterior)
    (θ = vec(post.wave_params), ϵ = vec(_ϵ(post)),
        l = (l = _l(post); isnothing(l) ? nothing : vec(l)), weights = post.shape_weights,
        wave_size = post.wave isa PastWave ? post.wave.wave_size : nothing)
end

function _fit_waves(family, use_size, model, floor, waves)
    n = minimum(w -> length(w.θ), waves)
    thin(x) = x[round.(Int, range(1, length(x), n))]
    waves = map(
        w -> (θ = thin(w.θ), ϵ = thin(w.ϵ), l = isnothing(w.l) ? nothing : thin(w.l),
            weights = w.weights, w.wave_size),
        waves)
    θs = reduce(vcat, [w.θ for w in waves])
    ϵs = reduce(vcat, [w.ϵ for w in waves])
    amps = _fit_coords(family, model.amplitudes, θs)
    times = _fit_coords(family, model.times, θs)
    κ = _fit_shape(model.shape, waves, θs, floor)
    l = _sampled_l(model.residual) ?
        (l = fit(family, reduce(vcat, [w.l for w in waves])),) : (;)
    sizes = [w.wave_size for w in waves if !isnothing(w.wave_size)]
    size = use_size && length(sizes) ≥ 2 ? (wave_size = fit(family, sizes),) : (;)
    marg = (; amps..., times..., ϵ = fit(family, ϵs), l..., κ..., size...)
    return IndependentPrior(family, use_size, marg, (; model, floor, draws = waves))
end

# The prior refitted with one more wave, if it was fitted to waves; otherwise the prior itself.
_with_wave(p::AbstractWavePrior, _) = p
function _with_wave(p::IndependentPrior, post::WavePosterior)
    isnothing(p.waves) && return p
    return _fit_waves(p.positive, p.wave_size, p.waves.model, p.waves.floor,
        [p.waves.draws; _thin(post)])
end

function _fit_coords(family, param, θs)
    cs = map(θ -> coords(param, θ), θs)
    names = coord_names(param)
    return NamedTuple{names}(map(k -> _fit_coord(family, k, getindex.(cs, k)), names))
end
_fit_coord(family, _, x::Vector{<:Real}) = fit(family, x)
_fit_coord(_, _, x::Vector{<:AbstractVector}) = fit(Dirichlet, reduce(hcat, x))

_fit_shape(::FixedShape, _, _, _) = (;)
function _fit_shape(s::ContinuousShape, _, θs, _)
    w = s.upper - s.lower
    u = [clamp((θ.κ - s.lower) / w, eps(), 1 - eps()) for θ in θs]
    return (κ = s.lower + w * fit(Beta, u),)
end
function _fit_shape(s::DiscreteShape, waves, _, floor)
    all(w -> !isnothing(w.weights) && length(w.weights) == length(s.κ), waves) ||
        throw(ArgumentError("the posteriors were fitted with different values of κ."))
    w = max.(mean(w.weights for w in waves), floor)
    return (κ = Categorical(w ./ sum(w)),)
end
