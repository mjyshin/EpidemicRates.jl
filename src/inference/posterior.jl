## Posterior ##

"""
    WavePosterior{T}

The result of `fit(model::WaveModel, wave)`. Index it by name for the draws of a quantity, a matrix of
`ndraws × nchains` as for a Turing chain: `post[:T_zero]`, `post[:κ1]`, `post[:ϵ]`; `vec` pools the
chains. Which quantities there are depends on the model; `keys(post)` lists them, and printing `post`
shows them with their summaries. `mean`, `median`, `quantile`, `rand` and `summarystats` summarise all of
them, each quantity on its own. A function of the wave is summarised over the draws, not evaluated at a
summary: `growth_rate.(vec(post.wave_params), t')` is a draws × times matrix whose median over the draws
is the median curve, as `plot(post)` and [`predict`](@ref) draw it.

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

`T` is the floating-point type of the stored draws: `Float64` from `fit`. `WavePosterior{Float32}(post)`
stores them in `Float32`, half the memory, and drops the chain: see `WavePosterior{T}(post)`.
"""
struct WavePosterior{T <: AbstractFloat, M, W <: AbstractWave, C, R <: NamedTuple, Θ <: WaveParams{T}}
    model::M
    wave::W
    retcode::Symbol
    stats::@NamedTuple{divergences::Int, ndraws::Int, nchains::Int}
    chain::C
    wave_params::Matrix{Θ}
    residual_params::Matrix{R}
end

function WavePosterior(model, wave::AbstractWave, retcode::Symbol, stats, chain,
        wave_params::Matrix{Θ}, residual_params::Matrix{R}) where {T, Θ <: WaveParams{T}, R <: NamedTuple}
    return WavePosterior{T, typeof(model), typeof(wave), typeof(chain), R, Θ}(
        model, wave, retcode, stats, chain, wave_params, residual_params)
end

"""
    WavePosterior{T}(post::WavePosterior)

Copy `post` with its draws (`wave_params` and `residual_params`) stored as `T`, typically `Float32` to
halve their memory, and without the chain (`chain = nothing`), the largest part of a posterior: nothing
needs it after `fit`, whose `retcode` and `stats` are kept, and the draws it holds are those of
`wave_params`. The model and the wave are shared with `post`, not copied.

Everything works on the copy as on `post`: indexing, summaries, `rhat` and `ess`, `plot`, the prior
`fit(IndependentPrior(), posteriors)`, and [`predict`](@ref), which computes in `Float64` and stores its
forecast as `T`. Rounding to `Float32` changes a draw by about one part in ``10^7``, far below the Monte
Carlo error of the draws.

```julia
past = WavePosterior{Float32}.(fit.(model, waves.past))
```
"""
function WavePosterior{T}(post::WavePosterior) where {T <: AbstractFloat}
    return WavePosterior(post.model, post.wave, post.retcode, post.stats, nothing,
        map(WaveParams{T}, post.wave_params), map(p -> map(T, p), post.residual_params))
end

# The floating-point type of the stored draws.
_floattype(::WavePosterior{T}) where {T} = T

# The amplitude and lengthscale of each draw (the lengthscale `nothing` for a white residual).
_ϵ(post) = map(p -> p.ϵ, post.residual_params)
function _l(post)
    :l in fieldnames(eltype(post.residual_params)) ? map(p -> p.l, post.residual_params) :
    nothing
end


"""
    keys(post::WavePosterior)

Return the names of the quantities with posterior draws: the amplitudes and the levels `A_onset` and
`A_end`, the inflection times, the fractions of the prior (see [`WaveModel`](@ref)), the curvatures
`κ_onset` and `κ_end` or slopes `s_edge`, `s_onset` and `s_end` of [`CurvedPadding`](@ref), the shape (`κ1`, …, `κ4` of the four phases, equal for a
shared `κ`; `s_zero` of a [`SmoothShape`](@ref), with `s_onset` and `s_end` under [`NoPadding`](@ref)),
the model error `ϵ` and a sampled lengthscale `l`. Without padding there is no onset or end, and without
levels ([`ZeroPadding`](@ref), [`NoPadding`](@ref)) no `A_onset`, `A_end`, `q_onset` or `q_end`.
"""
Base.keys(post::WavePosterior) = _quantities(typeof(post.model))
Base.size(post::WavePosterior) = size(post.wave_params)
Base.length(post::WavePosterior) = length(post.wave_params)

function Base.getindex(post::WavePosterior, name::Symbol)
    name === :ϵ && return _ϵ(post)
    name === :l && :l in keys(post) && return _l(post)
    name in keys(post) || throw(ArgumentError("unknown quantity :$name; use one of \
        $(join(map(repr, keys(post)), ", "))."))
    return map(θ -> _quantity(θ, name), post.wave_params)
end

function _quantity(θ::WaveParams, name::Symbol)
    name in (:A_peak, :A_trough, :A_onset, :A_end) && return getproperty(θ, name)
    name in _KAPPAS && return θ.κ[findfirst(==(name), _KAPPAS)]
    name === :s_edge && return θ.ramp[1]
    name in (:s_onset, :s_end) && θ.ramp isa NTuple{3} && return θ.ramp[name === :s_onset ? 2 : 3]
    name in (:s_onset, :s_zero, :s_end) && return getfield(θ.κ, name)
    name === :κ_onset && return θ.ramp[1]
    name === :κ_end && return θ.ramp[2]
    name in _INFLECTIONS && return getproperty(inflections(θ), name)
    return getproperty(_fractions(θ), name)
end

function _draw_at(post::WavePosterior, i)
    θ = post.wave_params[i]
    k = keys(post)
    return NamedTuple{k}(map(n -> n === :ϵ ? post.residual_params[i].ϵ :
                                  n === :l ? post.residual_params[i].l : _quantity(θ, n), k))
end

"""
    mean(post::WavePosterior)
    median(post::WavePosterior)
    quantile(post::WavePosterior, p)

Return a `NamedTuple` of the posterior mean, median or quantile `p` of every quantity in `keys(post)`,
pooled over chains; several levels `p` give a vector for each. Each entry summarises its quantity alone,
so together they are not a wave: `median(post).T_zero` is not in general
`median(post).p_zero * median(post).T`.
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
function Base.eltype(::Type{<:WavePosterior{T, M}}) where {T, M}
    NamedTuple{_quantities(M), NTuple{length(_quantities(M)), T}}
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

# Constant up to rounding: the duration T of a past wave is a sum of sampled durations, each rounded to
# the stored type on its own in a converted posterior.
function _isconstant(x)
    lo, hi = extrema(x)
    return hi - lo ≤ max(1e-10, 100eps(float(eltype(x)))) * max(1, abs(hi))
end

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
end
