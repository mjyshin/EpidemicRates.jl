## Waves ##

"""
    AbstractWave

Real-time growth-rate observations of one wave on the wave clock (`t = 0` at the wave start):
[`CompleteWave`](@ref) or [`OngoingWave`](@ref).
"""
abstract type AbstractWave end

"""
    CompleteWave(t, r; T, σ = 0, bias = 0, start = 0.0)

A finished wave of known duration `T`: growth rates `r` at times `t ∈ [0, T]`.

- `σ`: revision standard deviation of each rate (a number or a vector).
- `bias`: revision bias of each rate, `E[r_real-time - r_settled]`.
- `start`: the absolute time of `t = 0` (a number or a `Date`), used to date forecasts.
"""
struct CompleteWave{S} <: AbstractWave
    t::Vector{Float64}
    r::Vector{Float64}
    σ::Vector{Float64}
    bias::Vector{Float64}
    T::Float64
    start::S
    function CompleteWave(t, r; T::Real, σ = 0, bias = 0, start = 0.0)
        t, r, σ, bias = _check_series(t, r, σ, bias)
        T > 0 || throw(DomainError(T, "the duration T must be positive."))
        last(t) ≤ T || throw(ArgumentError("times must lie in [0, T]; last(t) = $(last(t)) > T = $T."))
        return new{typeof(start)}(t, r, σ, bias, T, start)
    end
end

"""
    OngoingWave(t, r; tlast = last(t), σ = 0, bias = 0, start = 0.0)

A wave still in progress at `tlast`, so its duration satisfies `T > tlast`. Keywords as in
[`CompleteWave`](@ref).
"""
struct OngoingWave{S} <: AbstractWave
    t::Vector{Float64}
    r::Vector{Float64}
    σ::Vector{Float64}
    bias::Vector{Float64}
    tlast::Float64
    start::S
    function OngoingWave(t, r; tlast::Real = last(t), σ = 0, bias = 0, start = 0.0)
        t, r, σ, bias = _check_series(t, r, σ, bias)
        last(t) ≤ tlast || throw(ArgumentError("tlast = $tlast precedes the last time $(last(t))."))
        return new{typeof(start)}(t, r, σ, bias, tlast, start)
    end
end

"""
    CompleteWave(w::CompleteWave; σ = w.σ, bias = w.bias)
    OngoingWave(w::OngoingWave; σ = w.σ, bias = w.bias)

Copy the wave `w` with its revision error replaced, e.g. `OngoingWave(h.ongoing; σ = σr[last(h.indices)])`
for a [`WaveHistory`](@ref) `h`.
"""
CompleteWave(w::CompleteWave; σ = w.σ, bias = w.bias) =
    CompleteWave(w.t, w.r; T = w.T, σ, bias, start = w.start)
OngoingWave(w::OngoingWave; σ = w.σ, bias = w.bias) =
    OngoingWave(w.t, w.r; tlast = w.tlast, σ, bias, start = w.start)

function _check_series(t, r, σ, bias)
    n = length(t)
    n > 0 || throw(ArgumentError("a wave needs at least one observation."))
    length(r) == n || throw(DimensionMismatch("t has $n entries and r has $(length(r))."))
    issorted(t) || throw(ArgumentError("times must be sorted."))
    first(t) ≥ 0 || throw(ArgumentError("times are on the wave clock and must be ≥ 0."))
    σ = _fill(σ, n, :σ)
    all(≥(0), σ) || throw(DomainError(σ, "σ must be non-negative."))
    return collect(Float64, t), collect(Float64, r), σ, _fill(bias, n, :bias)
end

_fill(x::Real, n, _) = fill(Float64(x), n)
function _fill(x::AbstractVector, n, name)
    length(x) == n || throw(DimensionMismatch("$name has $(length(x)) entries; expected $n."))
    return collect(Float64, x)
end

Base.length(w::AbstractWave) = length(w.t)

function Base.show(io::IO, w::CompleteWave)
    print(io, "CompleteWave(", length(w), " rates, T = ", w.T, ", start = ", w.start, ")")
end
function Base.show(io::IO, w::OngoingWave)
    print(io, "OngoingWave(", length(w), " rates, tlast = ", w.tlast, ", start = ", w.start, ")")
end
