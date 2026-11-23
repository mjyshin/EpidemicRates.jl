## Posterior ##

"""
    WavePosterior

The result of `fit(model::WaveModel, wave)`: posterior draws of the wave and of the model error `ϵ`,
with the model, the wave, the Turing chain and convergence diagnostics ([`fit_info`](@ref)).

Index it by name for the draws of any quantity, pooled over chains, as for a Turing chain:
`post[:T_zero]`, `post[:A_peak]`, `post[:κ]`, `post[:ϵ]`. Use `median(post)` for a single
[`WaveParams`](@ref), and `post.chain` for the per-chain draws. The other fields are internal.
"""
struct WavePosterior{M, W <: AbstractWave, C}
    model::M
    wave::W
    draws::Vector{WaveParams{Float64}}
    ϵ::Vector{Float64}
    shape_weights::Union{Nothing, Vector{Float64}}
    chain::C
    info::NamedTuple
end

Base.length(post::WavePosterior) = length(post.draws)

function Base.getindex(post::WavePosterior, name::Symbol)
    name === :ϵ && return copy(post.ϵ)
    name in (:A_peak, :A_trough, :κ) && return getproperty.(post.draws, name)
    name in _INFLECTIONS && return [getproperty(inflections(θ), name) for θ in post.draws]
    i = findfirst(==(name), _DURATIONS)
    isnothing(i) || return [θ.Δ[i] for θ in post.draws]
    name in (:rise, :fall) && return [getproperty(coords(Areas(), θ), name) for θ in post.draws]
    throw(ArgumentError("unknown quantity :$name; use one of :A_peak, :A_trough, :κ, :ϵ, \
        $(join(map(repr, (_INFLECTIONS..., _DURATIONS...)), ", ")), :rise, :fall."))
end

"""
    fit_info(post::WavePosterior)

Return the convergence diagnostics: `retcode` (`:Success`, `:Divergent` or `:Unconverged`), `rhat` and
bulk `ess` of the sampled coordinates (on the log scale), and the number of `divergences`.
"""
fit_info(post::WavePosterior) = post.info

"""
    shape_weights(post::WavePosterior)

Return the posterior probability of each value of a [`DiscreteShape`](@ref), or `nothing` for any other
shape specification.
"""
shape_weights(post::WavePosterior) = post.shape_weights

"""
    median(post::WavePosterior)

Return the [`WaveParams`](@ref) of the element-wise posterior medians of the amplitudes, the inflection times
and `κ`. Medians of ordered quantities are ordered, so the inflections stay valid.
"""
function Statistics.median(post::WavePosterior)
    m(name) = median(post[name])
    return WaveParams(; A_peak = m(:A_peak), A_trough = m(:A_trough), T_peak = m(:T_peak),
        T_zero = m(:T_zero), T_trough = m(:T_trough), T = m(:T), κ = m(:κ))
end

function Base.show(io::IO, ::MIME"text/plain", post::WavePosterior)
    info = post.info
    println(io, "WavePosterior of ", post.wave)
    println(io, "  draws:  ", length(post), " (", info.nchains, " chains), retcode :", info.retcode,
        ", max R-hat ", round(maximum(info.rhat); digits = 3), ", min ESS ",
        round(Int, minimum(info.ess)), ", divergences ", info.divergences)
    print(io, "  median: ", median(post))
    isnothing(post.shape_weights) ||
        print(io, "\n  shape weights: ", round.(post.shape_weights; digits = 3))
end
