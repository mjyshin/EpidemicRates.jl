## Posterior ##

"""
    WavePosterior

The result of `fit(model::WaveModel, wave)`: posterior draws of [`WaveParams`](@ref) and of the model
error `ϵ`, with the model, the wave, the Turing chain and convergence diagnostics ([`fitinfo`](@ref)).
Index it by a quantity name for its draws, e.g. `post[:T_zero]`.
"""
struct WavePosterior{M, W <: AbstractWave, C}
    model::M
    wave::W
    draws::Vector{WaveParams{Float64}}
    ϵ::Vector{Float64}
    shapeweights::Union{Nothing, Vector{Float64}}
    chain::C
    info::NamedTuple
end

Base.length(post::WavePosterior) = length(post.draws)

const _KNOTS = (:T_peak, :T_zero, :T_trough, :T)
const _DURATIONS = (:Δ1, :Δ2, :Δ3, :Δ4)

function Base.getindex(post::WavePosterior, name::Symbol)
    name === :ϵ && return copy(post.ϵ)
    name in (:A_peak, :A_trough, :κ) && return getproperty.(post.draws, name)
    name in _KNOTS && return [getproperty(knots(θ), name) for θ in post.draws]
    i = findfirst(==(name), _DURATIONS)
    isnothing(i) || return [θ.Δ[i] for θ in post.draws]
    name in (:rise, :fall) && return [getproperty(coords(Areas(), θ), name) for θ in post.draws]
    throw(ArgumentError("unknown quantity :$name; use one of :A_peak, :A_trough, :κ, :ϵ, \
        $(join(map(repr, (_KNOTS..., _DURATIONS...)), ", ")), :rise, :fall."))
end

"""
    fitinfo(post::WavePosterior)

Return the convergence diagnostics: `retcode` (`:Success`, `:Divergent` or `:Unconverged`), `rhat` and
bulk `ess` of the sampled coordinates (on the log scale), and the number of `divergences`.
"""
fitinfo(post::WavePosterior) = post.info

"""
    shapeweights(post::WavePosterior)

Return the posterior probability of each curvature of a [`ShapeGrid`](@ref), or `nothing` for any other
shape specification.
"""
shapeweights(post::WavePosterior) = post.shapeweights

"""
    median(post::WavePosterior)

Return the [`WaveParams`](@ref) of the element-wise posterior medians of the amplitudes, the knot times
and `κ`. Medians of ordered quantities are ordered, so the knots stay valid.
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
    isnothing(post.shapeweights) ||
        print(io, "\n  shape weights: ", round.(post.shapeweights; digits = 3))
end
