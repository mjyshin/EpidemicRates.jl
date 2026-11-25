## Posterior ##

"""
    WavePosterior

The result of `fit(model::WaveModel, wave)`. Index it by name for the draws of a quantity, a matrix of
`ndraws × nchains` as for a Turing chain: `post[:T_zero]`, `post[:κ]`, `post[:ϵ]`; `vec` pools the
chains. Which quantities there are depends on the model; `keys(post)` lists them, and printing `post`
shows them with their summaries. `mean`, `median`, `quantile`, `rand` and `summarystats` summarise all of
them; `WaveParams(median(post))` is a single wave.

Public fields, as in a SciML solution:

- `model`, `wave`: the [`WaveModel`](@ref) and the wave that were fitted;
- `retcode`: `:Success`, `:Divergent` (any divergent transition) or `:Unconverged` (an R-hat of a sampled
  coordinate above 1.01);
- `stats`: the number of `divergences`, `ndraws` and `nchains`;
- `chain`: the Turing chain;
- `wave_params`: the wave of each draw, an `ndraws × nchains` matrix of [`WaveParams`](@ref), to evaluate
  the model functions on, as `growth_rate.(vec(post.wave_params), t')` for a draws × times matrix;
- `residual_params`: the residual parameters of each draw, a matrix of `(; ϵ)` (or `(; ϵ, l)` for a
  [`GPResidual`](@ref)) aligned with `wave_params`.

Convergence diagnostics by quantity are `rhat(post)` and `ess(post)`.
"""
struct WavePosterior{M, W <: AbstractWave, C, R <: NamedTuple}
    model::M
    wave::W
    retcode::Symbol
    stats::@NamedTuple{divergences::Int, ndraws::Int, nchains::Int}
    chain::C
    wave_params::Matrix{WaveParams{Float64}}
    residual_params::Matrix{R}
    shape_weights::Union{Nothing, Vector{Float64}}
end

function Base.propertynames(::WavePosterior, private::Bool = false)
    private ? fieldnames(WavePosterior) : Base.front(fieldnames(WavePosterior))
end

# The amplitude and lengthscale of each draw (the lengthscale `nothing` for a white residual).
_ϵ(post) = map(p -> p.ϵ, post.residual_params)
function _l(post)
    :l in fieldnames(eltype(post.residual_params)) ? map(p -> p.l, post.residual_params) :
    nothing
end

const _QUANTITIES = (
    :A_peak, :A_trough, _INFLECTIONS..., _DURATIONS..., :rise, :fall, :κ, :ϵ)

"""
    keys(post::WavePosterior)

Return the names of the quantities with posterior draws: the amplitudes, the inflection times, the
durations, the log growths `rise` and `fall`, the curvature `κ` and the model error `ϵ`.
"""
Base.keys(post::WavePosterior) = _quantities(typeof(post.model))
Base.size(post::WavePosterior) = size(post.wave_params)
Base.length(post::WavePosterior) = length(post.wave_params)

function Base.getindex(post::WavePosterior, name::Symbol)
    name === :ϵ && return _ϵ(post)
    name === :l && :l in keys(post) && return _l(post)
    name in _QUANTITIES || throw(ArgumentError("unknown quantity :$name; use one of \
        $(join(map(repr, keys(post)), ", "))."))
    return map(θ -> _quantity(θ, name), post.wave_params)
end

function _quantity(θ::WaveParams, name::Symbol)
    name in (:A_peak, :A_trough, :κ) && return getproperty(θ, name)
    name in _INFLECTIONS && return getproperty(inflections(θ), name)
    name in (:rise, :fall) && return getproperty(coords(Areas(), θ), name)
    return θ.Δ[findfirst(==(name), _DURATIONS)]
end

function _draw_at(post::WavePosterior, i)
    θ = post.wave_params[i]
    wave = (
        map(k -> _quantity(θ, k), Base.front(_QUANTITIES))..., post.residual_params[i].ϵ)
    :l in keys(post) || return NamedTuple{_QUANTITIES}(wave)
    return NamedTuple{(_QUANTITIES..., :l)}((wave..., post.residual_params[i].l))
end

"""
    mean(post::WavePosterior)
    median(post::WavePosterior)
    quantile(post::WavePosterior, p)

Return a `NamedTuple` of the posterior mean, median or quantile `p` of every quantity in `keys(post)`,
pooled over chains; several levels `p` give a vector for each. `WaveParams(median(post))` is the wave of the medians: medians of ordered quantities are
ordered, so its inflection times stay valid.
"""
Statistics.mean(post::WavePosterior) = _summarise(mean, post)
Statistics.median(post::WavePosterior) = _summarise(median, post)
Statistics.quantile(post::WavePosterior, p) = _summarise(x -> _quantile(x, p), post)

_quantile(x, p::Real) = quantile(x, p)
_quantile(x, p) = [quantile(x, q) for q in p]

_summarise(f, post) = NamedTuple{keys(post)}(map(k -> f(vec(post[k])), keys(post)))

"""
    rand([rng,] post::WavePosterior, [n])

Draw from the posterior: a `NamedTuple` of every quantity in `keys(post)` for one draw, or a vector of
`n` of them.
"""
function Random.rand(rng::AbstractRNG, sp::Random.SamplerTrivial{<:WavePosterior})
    post = sp[]
    return _draw_at(post, rand(rng, eachindex(post.wave_params)))
end
function Base.eltype(::Type{<:WavePosterior{M}}) where {M}
    NamedTuple{_quantities(M), NTuple{length(_quantities(M)), Float64}}
end

"""
    rhat(post::WavePosterior; kwargs...)
    ess(post::WavePosterior; kwargs...)

Return the R-hat or effective sample size of every quantity in `keys(post)` as a `NamedTuple`, from
MCMCDiagnosticTools with its keywords (default: rank-normalised R-hat, bulk ESS). A quantity that is
constant, such as a fixed `κ` or the duration of a past wave, gets `NaN`.
"""
MCMCDiagnosticTools.rhat(post::WavePosterior; kwargs...) = _diagnose(rhat, post; kwargs...)
MCMCDiagnosticTools.ess(post::WavePosterior; kwargs...) = _diagnose(ess, post; kwargs...)

function _diagnose(f, post; kwargs...)
    return NamedTuple{keys(post)}(map(keys(post)) do k
        x = post[k]
        _isconstant(x) ? NaN : only(f(reshape(x, size(x)..., 1); kwargs...))
    end)
end

# Constant up to rounding: the duration T of a past wave is a sum of sampled durations.
_isconstant(x) = ((lo, hi) = extrema(x); hi - lo ≤ 1e-10 * max(1, abs(hi)))

"""
    summarystats(post::WavePosterior; quantiles = (0.05, 0.5, 0.95))

Return a table, as a `NamedTuple` of columns, with one row per quantity in `keys(post)`: its `name`,
`mean`, `std`, the `quantiles` (columns `q5`, `q50`, `q95`, …), bulk `ess` and `rhat`.
"""
function StatsBase.summarystats(post::WavePosterior; quantiles = (0.05, 0.5, 0.95))
    xs = map(k -> vec(post[k]), keys(post))
    qs = NamedTuple{Tuple(Symbol("q", _percent(p)) for p in quantiles)}(
        Tuple([quantile(x, p) for x in xs] for p in quantiles))
    return (; name = collect(keys(post)), mean = collect(map(mean, xs)),
        std = collect(map(std, xs)),
        qs..., ess = collect(values(ess(post))), rhat = collect(values(rhat(post))))
end

_percent(p) = (q = 100p; isinteger(q) ? Int(q) : q)

"""
    shape_weights(post::WavePosterior)

Return the posterior probability of each value of a [`DiscreteShape`](@ref), or `nothing` for any other
shape specification.
"""
shape_weights(post::WavePosterior) = post.shape_weights

function Base.show(io::IO, ::MIME"text/plain", post::WavePosterior)
    t = summarystats(post)
    println(io, "WavePosterior of ", post.wave)
    println(io, "  ", length(post), " draws (", post.stats.nchains,
        " chains), retcode :", post.retcode,
        ", divergences ", post.stats.divergences)
    cell(x) = isnan(x) ? "—" : string(round(x; sigdigits = 4))
    rows = [(string(":", k), cell(t.q50[i]), cell(t.q5[i]), cell(t.q95[i]),
                isnan(t.ess[i]) ? "—" : string(round(Int, t.ess[i])), isnan(t.rhat[i]) ?
                                                                      "—" :
                                                                      string(round(t.rhat[i]; digits = 3)))
            for (i, k) in enumerate(t.name)]
    header = ("post[…]", "median", "5%", "95%", "ESS", "R-hat")
    widths = [maximum(length, [header[j]; [r[j] for r in rows]]) for j in 1:6]
    line(r) = "  " * rpad(r[1], widths[1]) * join(lpad.(r[2:6], widths[2:6] .+ 2))
    println(io, line(header))
    foreach(r -> println(io, line(r)), rows)
    print(io, "  fields: model, wave, retcode, stats, chain, wave_params, residual_params")
    isnothing(post.shape_weights) ||
        print(io, "\n  shape weights: ", round.(post.shape_weights; digits = 3))
end
