## Posterior ##

"""
    WavePosterior

The result of `fit(model::WaveModel, wave)`. Index it by name for the draws of a quantity, a matrix of
`ndraws × nchains` as for a Turing chain: `post[:T_zero]`, `post[:κ]`, `post[:ϵ]`; `vec` pools the
chains. `keys(post)` lists the quantities, and `mean`, `median`, `rand` and `summarystats` summarise
all of them; `WaveParams(median(post))` is a single wave.

Public fields, as in a SciML solution:

- `model`, `wave`: the [`WaveModel`](@ref) and the wave that were fitted;
- `retcode`: `:Success`, `:Divergent` (any divergent transition) or `:Unconverged` (an R-hat of a sampled
  coordinate above 1.01);
- `stats`: the number of `divergences`, `ndraws` and `nchains`;
- `chain`: the Turing chain.

Convergence diagnostics by quantity are `rhat(post)` and `ess(post)`.
"""
struct WavePosterior{M, W <: AbstractWave, C}
    model::M
    wave::W
    retcode::Symbol
    stats::@NamedTuple{divergences::Int, ndraws::Int, nchains::Int}
    chain::C
    draws::Matrix{WaveParams{Float64}}
    ϵ::Matrix{Float64}
    l::Union{Nothing, Matrix{Float64}}
    shape_weights::Union{Nothing, Vector{Float64}}
end

const _QUANTITIES = (:A_peak, :A_trough, _INFLECTIONS..., _DURATIONS..., :rise, :fall, :κ, :ϵ)

"""
    keys(post::WavePosterior)

Return the names of the quantities with posterior draws: the amplitudes, the inflection times, the
durations, the log growths `rise` and `fall`, the curvature `κ` and the model error `ϵ`.
"""
Base.keys(post::WavePosterior) = _quantities(typeof(post.model))
Base.size(post::WavePosterior) = size(post.draws)
Base.length(post::WavePosterior) = length(post.draws)

function Base.getindex(post::WavePosterior, name::Symbol)
    name === :ϵ && return copy(post.ϵ)
    name === :l && !isnothing(post.l) && return copy(post.l)
    name in _QUANTITIES || throw(ArgumentError("unknown quantity :$name; use one of \
        $(join(map(repr, keys(post)), ", "))."))
    return map(θ -> _quantity(θ, name), post.draws)
end

function _quantity(θ::WaveParams, name::Symbol)
    name in (:A_peak, :A_trough, :κ) && return getproperty(θ, name)
    name in _INFLECTIONS && return getproperty(inflections(θ), name)
    name in (:rise, :fall) && return getproperty(coords(Areas(), θ), name)
    return θ.Δ[findfirst(==(name), _DURATIONS)]
end

function _draw_at(post::WavePosterior, i)
    θ = post.draws[i]
    wave = (map(k -> _quantity(θ, k), Base.front(_QUANTITIES))..., post.ϵ[i])
    isnothing(post.l) && return NamedTuple{_QUANTITIES}(wave)
    return NamedTuple{(_QUANTITIES..., :l)}((wave..., post.l[i]))
end

"""
    mean(post::WavePosterior)
    median(post::WavePosterior)

Return a `NamedTuple` of the posterior mean or median of every quantity in `keys(post)`, pooled over
chains. `WaveParams(median(post))` is the wave of the medians: medians of ordered quantities are
ordered, so its inflection times stay valid.
"""
Statistics.mean(post::WavePosterior) = _summarise(mean, post)
Statistics.median(post::WavePosterior) = _summarise(median, post)

_summarise(f, post) = NamedTuple{keys(post)}(map(k -> f(vec(post[k])), keys(post)))

"""
    rand([rng,] post::WavePosterior, [n])

Draw from the posterior: a `NamedTuple` of every quantity in `keys(post)` for one draw, or a vector of
`n` of them.
"""
function Random.rand(rng::AbstractRNG, sp::Random.SamplerTrivial{<:WavePosterior})
    post = sp[]
    return _draw_at(post, rand(rng, eachindex(post.draws)))
end
Base.eltype(::Type{<:WavePosterior{M}}) where {M} =
    NamedTuple{_quantities(M), NTuple{length(_quantities(M)), Float64}}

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
    return (; name = collect(keys(post)), mean = collect(map(mean, xs)), std = collect(map(std, xs)),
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
    rh = filter(!isnan, collect(values(rhat(post))))
    es = filter(!isnan, collect(values(ess(post))))
    m = median(post)
    println(io, "WavePosterior of ", post.wave)
    println(io, "  draws:  ", length(post), " (", post.stats.nchains, " chains), retcode :",
        post.retcode, ", max R-hat ", round(maximum(rh); digits = 3), ", min ESS ",
        round(Int, minimum(es)), ", divergences ", post.stats.divergences)
    print(io, "  median: ", WaveParams(m), ", ϵ = ", round(m.ϵ; sigdigits = 4))
    isnothing(post.shape_weights) ||
        print(io, "\n  shape weights: ", round.(post.shape_weights; digits = 3))
end
