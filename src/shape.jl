## Phase profile ##

"""
    KAPPA_RANGE

The interval `[-1, 1]` of curvatures `κ` for which the phase profile is monotone on ``[0, 1]``. The
profile interpolates quadratically in `κ` between the quarter sine ``S(u) = \\sin(πu/2)`` at `κ = 1`, the
line ``u`` at `κ = 0` and its point reflection ``C(u) = 1 - \\cos(πu/2) = 1 - S(1 - u)`` at `κ = -1`:

```math
g_κ(u) = u + \\frac{κ(1 + κ)}{2} (S(u) - u) + \\frac{κ(κ - 1)}{2} (C(u) - u),
```

so that ``g_{-κ}(u) = 1 - g_κ(1 - u)``.
"""
const KAPPA_RANGE = (-1.0, 1.0)

@inline _weights(κ) = (κ * (1 + κ) / 2, κ * (κ - 1) / 2)

@inline function _profile(u, κ)
    a, b = _weights(κ)
    return u + a * (sinpi(u / 2) - u) + b * (1 - cospi(u / 2) - u)
end

@inline function _profile_integral(u, κ)
    a, b = _weights(κ)
    h = u^2 / 2
    return h + a * (2 / π * (1 - cospi(u / 2)) - h) + b * (u - 2 / π * sinpi(u / 2) - h)
end

## Growth rate and its integral ##

# Phases I and III rise along g(u); phases II and IV fall along the reflection g(1 - u).
function _growth_rate(A_peak, A_trough, Δ, κ, t)
    Δ1, Δ2, Δ3, Δ4 = Δ
    t1 = Δ1
    t2 = t1 + Δ2
    t3 = t2 + Δ3
    t4 = t3 + Δ4
    z = zero(promote_type(typeof(A_peak), typeof(t), typeof(κ)))
    t < 0 && return z
    t ≤ t1 && return A_peak * _profile(t / Δ1, κ)
    t ≤ t2 && return A_peak * _profile(1 - (t - t1) / Δ2, κ)
    t ≤ t3 && return -A_trough * _profile((t - t2) / Δ3, κ)
    t ≤ t4 && return -A_trough * _profile(1 - (t - t3) / Δ4, κ)
    return z
end

function _logincidence(A_peak, A_trough, Δ, κ, t)
    Δ1, Δ2, Δ3, Δ4 = Δ
    G1 = _profile_integral(one(κ), κ)
    t1 = Δ1
    t2 = t1 + Δ2
    t3 = t2 + Δ3
    t4 = t3 + Δ4
    R1 = A_peak * Δ1 * G1
    R2 = R1 + A_peak * Δ2 * G1
    R3 = R2 - A_trough * Δ3 * G1
    z = zero(promote_type(typeof(A_peak), typeof(t), typeof(κ)))
    t ≤ 0 && return z
    t ≤ t1 && return A_peak * Δ1 * _profile_integral(t / Δ1, κ)
    t ≤ t2 && return R1 + A_peak * Δ2 * (G1 - _profile_integral(1 - (t - t1) / Δ2, κ))
    t ≤ t3 && return R2 - A_trough * Δ3 * _profile_integral((t - t2) / Δ3, κ)
    t ≤ t4 && return R3 - A_trough * Δ4 * (G1 - _profile_integral(1 - (t - t3) / Δ4, κ))
    return R3 - A_trough * Δ4 * G1
end

"""
    growth_rate(θ::WaveParams, t::Real)

Return the growth rate ``r(t)`` of the wave at time `t` on the wave clock (`t = 0` at the wave start).
The rate is zero outside ``[0, T]``: the wave model does not extend past its own end.
"""
growth_rate(θ::WaveParams, t::Real) = _growth_rate(θ.A_peak, θ.A_trough, θ.Δ, θ.κ, t)

"""
    logincidence(θ::WaveParams, t::Real)

Return ``\\int_0^t r(s)\\,ds``, the log incidence relative to the wave start, in closed form.
"""
logincidence(θ::WaveParams, t::Real) = _logincidence(θ.A_peak, θ.A_trough, θ.Δ, θ.κ, t)

"""
    incidence(θ::WaveParams, t::Real; anchor = (0, 1))

Return the incidence ``x(t) = x_a \\exp(R(t) - R(t_a))`` that passes through `anchor = (t_a, x_a)`.
"""
function incidence(θ::WaveParams, t::Real; anchor = (0, 1))
    t_a, x_a = anchor
    return x_a * exp(logincidence(θ, t) - logincidence(θ, t_a))
end

"""
    incidence_peak(θ::WaveParams; anchor = (0, 1))

Return the `(time, value)` of the incidence peak, which is at the zero crossing `T_zero` of the rate.
"""
function incidence_peak(θ::WaveParams; anchor = (0, 1))
    t = inflections(θ).T_zero
    return (time = t, value = incidence(θ, t; anchor))
end

## Cumulative incidence ##

# 8-point Gauss–Legendre nodes and weights on [0, 1]. The log incidence is smooth within each phase, so 8
# nodes per phase integrate exp(R) to about 1e-12 (test/test_shape.jl); the kinks at the inflections fall
# on the phase boundaries.
const _GL_NODES = (0.019855071751231912, 0.10166676129318664, 0.2372337950418355,
    0.40828267875217505, 0.591717321247825, 0.7627662049581645, 0.8983332387068134,
    0.9801449282487681)
const _GL_WEIGHTS = (0.05061426814518814, 0.11119051722668728, 0.15685332293894366,
    0.18134189168918094, 0.18134189168918094, 0.15685332293894366, 0.11119051722668728,
    0.05061426814518814)

# log ∫₀ᵗ exp(R(s)) ds, with R(0) = 0, by quadrature on each phase up to `t`; past the end of the wave the
# rate is zero and the incidence stays at its final value. In logs, to keep large waves finite.
function _log_cumulative(A_peak, A_trough, Δ, κ, t)
    z = zero(promote_type(
        typeof(A_peak), typeof(A_trough), eltype(Δ), typeof(κ), typeof(t)))
    acc = oftype(z, -Inf)
    a = z
    for d in Δ
        b = min(a + d, t)
        if b > a
            h = b - a
            for k in eachindex(_GL_NODES)
                acc = logaddexp(acc,
                    log(h * _GL_WEIGHTS[k]) +
                    _logincidence(A_peak, A_trough, Δ, κ, a + h * _GL_NODES[k]))
            end
        end
        a += d
    end
    t > a && (acc = logaddexp(acc, log(t - a) + _logincidence(A_peak, A_trough, Δ, κ, a)))
    return acc
end

"""
    cumulative_incidence(θ::WaveParams, t::Real; anchor = (0, 1))

Return the incidence summed from the wave start to `t`, ``\\int_0^t x(s)\\,ds``, for the incidence
[`incidence`](@ref) through `anchor`; at `t = duration(θ)` it is the size of the wave, the observable
proxy for its attack rate. Past the end of the wave the incidence stays at its final value.
"""
function cumulative_incidence(θ::WaveParams, t::Real; anchor = (0, 1))
    t ≥ 0 ||
        throw(DomainError(t, "the cumulative incidence starts at the wave start, t = 0."))
    t_a, x_a = anchor
    return x_a *
           exp(_log_cumulative(θ.A_peak, θ.A_trough, θ.Δ, θ.κ, t) - logincidence(θ, t_a))
end

## Shape specification ##

"""
    AbstractShapeSpec

How a [`WaveModel`](@ref) treats the curvature `κ` of the phase profile: [`FixedShape`](@ref),
[`DiscreteShape`](@ref) or [`ContinuousShape`](@ref).
"""
abstract type AbstractShapeSpec end

"""
    FixedShape(κ)

Fix the curvature at `κ`; `FixedShape(1.0)` is the quarter sine of the original model.
"""
struct FixedShape <: AbstractShapeSpec
    κ::Float64
    function FixedShape(κ::Real)
        first(KAPPA_RANGE) ≤ κ ≤ last(KAPPA_RANGE) ||
            throw(DomainError(κ, "κ must lie in $KAPPA_RANGE."))
        return new(κ)
    end
end

"""
    DiscreteShape(κ = -1:0.5:1)

Let `κ` take one of the given values, summed out of the likelihood, which keeps the target smooth for
NUTS and gives the posterior weight of each value ([`shape_weights`](@ref)).
"""
struct DiscreteShape <: AbstractShapeSpec
    κ::Vector{Float64}
    function DiscreteShape(κ = -1:0.5:1)
        isempty(κ) && throw(ArgumentError("give at least one κ."))
        allunique(κ) || throw(ArgumentError("the κ values are repeated."))
        all(k -> first(KAPPA_RANGE) ≤ k ≤ last(KAPPA_RANGE), κ) ||
            throw(DomainError(κ, "every κ must lie in $KAPPA_RANGE."))
        return new(collect(Float64, κ))
    end
end

"""
    ContinuousShape(lower = -1, upper = 1)

Sample `κ` as a continuous parameter on `[lower, upper]`; the default of [`WaveModel`](@ref).
"""
struct ContinuousShape <: AbstractShapeSpec
    lower::Float64
    upper::Float64
    function ContinuousShape(lower::Real = -1, upper::Real = 1)
        first(KAPPA_RANGE) ≤ lower < upper ≤ last(KAPPA_RANGE) ||
            throw(DomainError((lower, upper), "need $(first(KAPPA_RANGE)) ≤ lower < upper ≤ 1."))
        return new(lower, upper)
    end
end

_shapespec(s::AbstractShapeSpec) = s
_shapespec(κ::Real) = FixedShape(κ)

## Amplitude parametrisations ##

"""
    AbstractAmplitudeParametrisation

The coordinates in which the prior on the wave's magnitude is placed: [`Amplitudes`](@ref) or
[`Areas`](@ref).
"""
abstract type AbstractAmplitudeParametrisation end

"""
    Amplitudes()

Place the prior on the rate amplitudes `A_peak` and `A_trough`.
"""
struct Amplitudes <: AbstractAmplitudeParametrisation end

"""
    Areas()

Place the prior on the log growth of the incidence, `rise = log(x_peak/x₀)` and
`fall = log(x_peak/x_end)`, instead of on the rate amplitudes.
"""
struct Areas <: AbstractAmplitudeParametrisation end

coord_names(::Amplitudes) = (:A_peak, :A_trough)
coord_names(::Areas) = (:rise, :fall)

coords(::Amplitudes, θ::WaveParams) = (A_peak = θ.A_peak, A_trough = θ.A_trough)
function coords(::Areas, θ::WaveParams)
    k = inflections(θ)
    R_zero = logincidence(θ, k.T_zero)
    return (rise = R_zero, fall = R_zero - logincidence(θ, k.T))
end

_amplitudes(::Amplitudes, a, _, _) = (a.A_peak, a.A_trough)
function _amplitudes(::Areas, a, Δ, κ)
    G1 = _profile_integral(one(κ), κ)
    return (a.rise / ((Δ[1] + Δ[2]) * G1), a.fall / ((Δ[3] + Δ[4]) * G1))
end
