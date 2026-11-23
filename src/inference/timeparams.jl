## Time parametrisations ##

"""
    AbstractTimeParametrisation

The coordinates in which the prior on the wave's timing is placed. All of them describe the same
curves; they differ in which quantities the prior treats as independent. Subtypes:
[`Durations`](@ref), [`KnotTimes`](@ref), [`Fractions`](@ref).
"""
abstract type AbstractTimeParametrisation end

"""
    Durations()

Place independent priors on the four phase durations `Δ1, …, Δ4`.
"""
struct Durations <: AbstractTimeParametrisation end

"""
    KnotTimes()

Place independent priors on the knot times `T_peak, T_zero, T_trough, T`, restricted to their order.
"""
struct KnotTimes <: AbstractTimeParametrisation end

"""
    Fractions()

Place a Dirichlet prior on the phase fractions `Δ/T` and an independent prior on the duration `T`.
"""
struct Fractions <: AbstractTimeParametrisation end

coord_names(::Durations) = (:Δ1, :Δ2, :Δ3, :Δ4)
coord_names(::KnotTimes) = (:T_peak, :T_zero, :T_trough, :T)
coord_names(::Fractions) = (:fractions, :T)

function coords(::Durations, θ::WaveParams)
    return NamedTuple{(:Δ1, :Δ2, :Δ3, :Δ4)}(θ.Δ)
end
coords(::KnotTimes, θ::WaveParams) = knots(θ)
function coords(::Fractions, θ::WaveParams)
    T = duration(θ)
    return (fractions = collect(θ.Δ ./ T), T = T)
end
