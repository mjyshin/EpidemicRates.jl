## Wave parameters ##

"""
    WaveParams(; A_peak, A_trough, T_peak, T_zero, T_trough, T, κ = 1.0)
    WaveParams(; A_peak, A_trough, Δ, κ = 1.0)
    WaveParams(A_peak, A_trough, Δ::NTuple{4}, κ)

Shape of one wave of the growth rate: the peak and trough amplitudes, the four phase durations
`Δ = (T_peak, T_zero - T_peak, T_trough - T_zero, T - T_trough)` and the profile curvature `κ`.
Give either the inflection times or the durations. The inflection times are increasing by construction.

Each phase follows the profile ``g_κ`` of [`KAPPA_RANGE`](@ref): `κ = 1` is the quarter sine of [1],
`κ = 0` is linear and `κ = -1` is the quarter sine reflected through the midpoint of the phase.

[1] - M. J. Y. Shin, J. Paireau, S. Cauchemez. "Leveraging regularity in COVID-19 growth rate dynamics
for epidemic wave forecasting". Epidemics 55, 100908. 2026.

# Examples

```jldoctest
julia> θ = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54, T = 65);

julia> inflections(θ)
(T_peak = 21.0, T_zero = 39.0, T_trough = 54.0, T = 65.0)
```
"""
struct WaveParams{T <: Real}
    A_peak::T
    A_trough::T
    Δ::NTuple{4, T}
    κ::T
    function WaveParams{T}(A_peak, A_trough, Δ, κ) where {T <: Real}
        A_peak > 0 || throw(DomainError(A_peak, "A_peak must be positive."))
        A_trough > 0 || throw(DomainError(A_trough, "A_trough must be positive."))
        all(>(0), Δ) || throw(DomainError(Δ, "phase durations must be positive."))
        first(KAPPA_RANGE) ≤ κ ≤ last(KAPPA_RANGE) ||
            throw(DomainError(κ, "κ must lie in $KAPPA_RANGE, where the profile is monotone."))
        return new{T}(A_peak, A_trough, Δ, κ)
    end
end

function WaveParams(A_peak::Real, A_trough::Real, Δ::NTuple{4, Real}, κ::Real)
    T = float(promote_type(typeof(A_peak), typeof(A_trough), map(typeof, Δ)..., typeof(κ)))
    return WaveParams{T}(A_peak, A_trough, map(T, Δ), κ)
end

function WaveParams(; A_peak, A_trough, κ = 1.0, Δ = nothing, T_peak = nothing,
        T_zero = nothing, T_trough = nothing, T = nothing)
    inflections = (T_peak, T_zero, T_trough, T)
    if isnothing(Δ)
        any(isnothing, inflections) &&
            throw(ArgumentError("give either Δ or all of T_peak, T_zero, T_trough, T."))
        Δ = (T_peak, T_zero - T_peak, T_trough - T_zero, T - T_trough)
    elseif any(!isnothing, inflections)
        throw(ArgumentError("give either Δ or the inflection times, not both."))
    end
    return WaveParams(A_peak, A_trough, Tuple(Δ), κ)
end

const _INFLECTIONS = (:T_peak, :T_zero, :T_trough, :T)
const _DURATIONS = (:Δ1, :Δ2, :Δ3, :Δ4)

"""
    WaveParams(θ::WaveParams; kwargs...)

Copy `θ` with the given fields replaced. Accept `A_peak`, `A_trough` and `κ`, together with either
inflection times (`T_peak`, `T_zero`, `T_trough`, `T`) or durations (`Δ1`, …, `Δ4`, or `Δ`), not both.
Replaced inflection times leave the others in place; replaced durations leave the others in place.

# Examples

```jldoctest
julia> θ = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54, T = 65);

julia> WaveParams(θ; T_zero = 42, κ = 0)
WaveParams(A_peak = 0.045, A_trough = 0.043, T_peak = 21.0, T_zero = 42.0, T_trough = 54.0, T = 65.0, κ = 0.0)

julia> inflections(WaveParams(θ; Δ1 = 25))
(T_peak = 25.0, T_zero = 43.0, T_trough = 58.0, T = 69.0)
```
"""
function WaveParams(
        θ::WaveParams; A_peak = θ.A_peak, A_trough = θ.A_trough, κ = θ.κ, kwargs...)
    names = keys(kwargs)
    isempty(names) && return WaveParams(A_peak, A_trough, θ.Δ, κ)
    if names == (:Δ,)
        return WaveParams(A_peak, A_trough, Tuple(kwargs[:Δ]), κ)
    elseif all(in(_INFLECTIONS), names)
        return WaveParams(; A_peak, A_trough, κ, merge(inflections(θ), values(kwargs))...)
    elseif all(in(_DURATIONS), names)
        Δ = Tuple(merge(NamedTuple{_DURATIONS}(θ.Δ), values(kwargs)))
        return WaveParams(A_peak, A_trough, Δ, κ)
    end
    throw(ArgumentError("replace inflection times or durations, not both, from " *
                        "$(join(map(repr, (_INFLECTIONS..., _DURATIONS..., :Δ)), ", ")); got $names."))
end

Base.broadcastable(θ::WaveParams) = Ref(θ)

"""
    inflections(θ::WaveParams)

Return the inflection times `(T_peak, T_zero, T_trough, T)` on the wave clock: the rate peak, the zero
crossing (the incidence peak), the rate trough and the end of the wave. The second derivative of the log
incidence (``r'``) changes sign at `T_peak` and `T_trough`, and that of the growth rate at `T_zero`
(for `κ ≠ 0`); at `κ = 1`, the model of [1] in [`WaveParams`](@ref), both are zero there.
"""
function inflections(θ::WaveParams)
    Δ1, Δ2, Δ3, Δ4 = θ.Δ
    return (T_peak = Δ1, T_zero = Δ1 + Δ2, T_trough = Δ1 + Δ2 + Δ3, T = Δ1 + Δ2 + Δ3 + Δ4)
end

# The timing as nested fractions, the coordinates of the prior: the zero crossing a fraction `p_zero` of
# the wave, the rate peak a fraction `p_peak` of the rise, the trough a fraction `p_trough` of the fall.
const _FRACTIONS = (:p_peak, :p_zero, :p_trough)

function _durations(T, p_peak, p_zero, p_trough)
    tz = p_zero * T
    return (p_peak * tz, (1 - p_peak) * tz, p_trough * (T - tz), (1 - p_trough) * (T - tz))
end

function _fractions(θ::WaveParams)
    k = inflections(θ)
    return (p_peak = k.T_peak / k.T_zero, p_zero = k.T_zero / k.T,
        p_trough = (k.T_trough - k.T_zero) / (k.T - k.T_zero))
end

"""
    duration(θ::WaveParams)

Return the duration `T` of the wave.
"""
duration(θ::WaveParams) = sum(θ.Δ)

"""
    rate_peak(θ::WaveParams)

Return the `(time, value)` of the maximum of the growth rate.
"""
rate_peak(θ::WaveParams) = (time = θ.Δ[1], value = θ.A_peak)

"""
    rate_trough(θ::WaveParams)

Return the `(time, value)` of the minimum of the growth rate.
"""
rate_trough(θ::WaveParams) = (time = inflections(θ).T_trough, value = -θ.A_trough)

function Base.show(io::IO, θ::WaveParams)
    k = inflections(θ)
    r(x) = round(x; sigdigits = 4)
    print(io, "WaveParams(A_peak = ", r(θ.A_peak),
        ", A_trough = ", r(θ.A_trough), ", T_peak = ",
        r(k.T_peak), ", T_zero = ", r(k.T_zero), ", T_trough = ", r(k.T_trough), ", T = ", r(k.T),
        ", κ = ", r(θ.κ), ")")
end
