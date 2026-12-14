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

# The durations are the four active phases (Δ1, …, Δ4), or with the padding before and after them,
# (pre, Δ1, …, Δ4, post). The padding `lv = (A_onset, A_end, ramp)`: phase I rises from the rate A_onset at
# the onset and phase IV returns to -A_end at the end. With `ramp = nothing` the padding holds those rates
# (zero levels give zero padding); otherwise it ramps from a zero rate at the wave's start to A_onset, and
# from -A_end back to zero at its end. The ramps follow the shape: for the κ shapes, `ramp = (κ_onset,
# κ_end)` along the profile g_κ, mirrored so that κ = 1 is the cosine-like ramp (slow to fast into the
# onset, fast to slow out of the end) and κ = 0 a line; for the smooth shape, `ramp = (s_edge, s_onset,
# s_end)`, the cubics with those relative slopes at their ends (see `Slopes`), all 1 a line. Four durations
# give the four-phase wave.
# The curvature of phase `i`: one κ for all phases, or one per phase.
@inline _k(κ::Real, i) = κ
@inline _k(κ::Tuple, i) = κ[i]
_ktype(κ::Real) = typeof(κ)
_ktype(κ::Tuple) = promote_type(map(typeof, κ)...)

@inline _active(Δ::NTuple{4, Any}) = (zero(Δ[1]), Δ, zero(Δ[1]))
@inline _active(Δ::NTuple{6, Any}) = (Δ[1], (Δ[2], Δ[3], Δ[4], Δ[5]), Δ[6])
const _NOLEVELS = (false, false, nothing)

# The padding before the onset at time t ∈ [0, pre] and after the end at time s ∈ [0, post] since T_end, and
# their integrals from 0; the relative slope g_κ'(0) of a ramp where it meets the phases.
@inline _pad_onset(a0, pre, ::Nothing, t) = a0
@inline _pad_onset(a0, pre, rp::NTuple{2, Any}, t) = a0 * (1 - _profile(1 - t / pre, rp[1]))
@inline _pad_onset(a0, pre, rp::NTuple{3, Any}, t) = a0 * _cubic(t / pre, rp[1], rp[2])
@inline _pad_onset_int(a0, pre, ::Nothing, t) = a0 * t
@inline _pad_onset_int(a0, pre, rp::NTuple{3, Any}, t) = a0 * pre * _cubic_int(t / pre, rp[1], rp[2])
@inline function _pad_onset_int(a0, pre, rp::NTuple{2, Any}, t)
    U = t / pre
    return a0 * pre * (U - _profile_integral(one(U), rp[1]) + _profile_integral(1 - U, rp[1]))
end
@inline _pad_end(a1, post, ::Nothing, s) = -a1
@inline _pad_end(a1, post, rp::NTuple{2, Any}, s) = -a1 * (1 - _profile(s / post, rp[2]))
@inline _pad_end(a1, post, rp::NTuple{3, Any}, s) = -a1 + a1 * _cubic(s / post, rp[3], rp[1])
@inline _pad_end_int(a1, post, ::Nothing, s) = -a1 * s
@inline _pad_end_int(a1, post, rp::NTuple{2, Any}, s) = -a1 * post * (s / post - _profile_integral(s / post, rp[2]))
@inline _pad_end_int(a1, post, rp::NTuple{3, Any}, s) = -a1 * s + a1 * post * _cubic_int(s / post, rp[3], rp[1])

# The cubic Hermite from 0 to 1 with relative slopes d0 and d1 at its ends, and its integral from 0 to U;
# monotone for d0² + d1² ≤ 9, so for slopes in [0, _SMAX].
@inline _cubic(u, d0, d1) = (3 - 2u) * u^2 + (u - 1)^2 * u * d0 + (u - 1) * u^2 * d1
@inline _cubic_int(U, d0, d1) = U^3 - U^4 / 2 + d0 * (U^4 / 4 - 2U^3 / 3 + U^2 / 2) + d1 * (U^4 / 4 - U^3 / 3)
const _SMAX = 2.1
@inline function _profile_slope0(κ)
    a, b = _weights(κ)
    return 1 + a * (π / 2 - 1) - b
end

function _growth_rate(A_peak, A_trough, Δ, κ, t, lv = _NOLEVELS)
    pre, d, post = _active(Δ)
    a0, a1, rp = lv
    z = zero(promote_type(typeof(A_peak), typeof(t), _ktype(κ), typeof(a0), typeof(pre)))
    t < 0 && return z
    t < pre && return z + _pad_onset(a0, pre, rp, t)
    s = t - pre
    D = d[1] + d[2] + d[3] + d[4]
    s ≤ D && return z + _growth_rate4(A_peak, A_trough, d, κ, s, a0, a1)
    s - D ≤ post && post > 0 && return z + _pad_end(a1, post, rp, s - D)
    return z
end

function _logincidence(A_peak, A_trough, Δ, κ, t, lv = _NOLEVELS)
    pre, d, post = _active(Δ)
    a0, a1, rp = lv
    z = zero(promote_type(typeof(A_peak), typeof(t), _ktype(κ), typeof(a0), typeof(pre)))
    t ≤ 0 && return z
    t ≤ pre && return z + _pad_onset_int(a0, pre, rp, t)
    R0 = pre > 0 ? _pad_onset_int(a0, pre, rp, pre) : z
    s = t - pre
    D = d[1] + d[2] + d[3] + d[4]
    s ≤ D && return z + R0 + _logincidence4(A_peak, A_trough, d, κ, s, a0, a1)
    R4 = z + R0 + _logincidence4(A_peak, A_trough, d, κ, D, a0, a1)
    post > 0 || return R4
    return R4 + _pad_end_int(a1, post, rp, min(s - D, post))
end

# Phases I and III rise along g(u); phases II and IV fall along the reflection g(1 - u).
function _growth_rate4(A_peak, A_trough, Δ, κ, t, a0 = false, a1 = false)
    Δ1, Δ2, Δ3, Δ4 = Δ
    t1 = Δ1
    t2 = t1 + Δ2
    t3 = t2 + Δ3
    t4 = t3 + Δ4
    z = zero(promote_type(typeof(A_peak), typeof(t), _ktype(κ)))
    t < 0 && return z
    t ≤ t1 && return a0 + (A_peak - a0) * _profile(t / Δ1, _k(κ, 1))
    t ≤ t2 && return A_peak * _profile(1 - (t - t1) / Δ2, _k(κ, 2))
    t ≤ t3 && return -A_trough * _profile((t - t2) / Δ3, _k(κ, 3))
    t ≤ t4 && return -a1 - (A_trough - a1) * _profile(1 - (t - t3) / Δ4, _k(κ, 4))
    return z
end

function _logincidence4(A_peak, A_trough, Δ, κ, t, a0 = false, a1 = false)
    Δ1, Δ2, Δ3, Δ4 = Δ
    G(i) = _profile_integral(one(_ktype(κ)), _k(κ, i))
    t1 = Δ1
    t2 = t1 + Δ2
    t3 = t2 + Δ3
    t4 = t3 + Δ4
    R1 = a0 * Δ1 + (A_peak - a0) * Δ1 * G(1)
    R2 = R1 + A_peak * Δ2 * G(2)
    R3 = R2 - A_trough * Δ3 * G(3)
    z = zero(promote_type(typeof(A_peak), typeof(t), _ktype(κ)))
    t ≤ 0 && return z
    t ≤ t1 && return a0 * t + (A_peak - a0) * Δ1 * _profile_integral(t / Δ1, _k(κ, 1))
    t ≤ t2 && return R1 + A_peak * Δ2 * (G(2) - _profile_integral(1 - (t - t1) / Δ2, _k(κ, 2)))
    t ≤ t3 && return R2 - A_trough * Δ3 * _profile_integral((t - t2) / Δ3, _k(κ, 3))
    t ≤ t4 && return R3 - a1 * (t - t3) - (A_trough - a1) * Δ4 * (G(4) - _profile_integral(1 - (t - t3) / Δ4, _k(κ, 4)))
    return R3 - a1 * Δ4 - (A_trough - a1) * Δ4 * G(4)
end

## Smooth profile ##

# The shape of a wave under `SmoothShape`: every phase an S-curve, flat at the rate peak and trough, with one
# slope at each other joint, shared by the pieces on both sides, so that the rate has no kinks. Slopes are
# relative to the mean slope of their piece. `s_zero` is the slope at the zero crossing relative to the mean
# slope from the peak to the trough. With padding, the slopes at the onset and end are those of the padding:
# zero for held rates, and for ramps their slopes `s_onset` and `s_end` (relative to the ramp), carried
# across. Without padding, phase I leaves a zero rate with relative slope `s_onset` and phase IV returns to it
# with `s_end`, in [0, _SMAX], stored here.
struct Slopes{T <: Real}
    s_onset::T
    s_zero::T
    s_end::T
end
Slopes(s_onset, s_zero, s_end) = Slopes(promote(s_onset, s_zero, s_end)...)
_ktype(κ::Slopes{T}) where {T} = T
Base.map(f, κ::Slopes) = Slopes(f(κ.s_onset), f(κ.s_zero), f(κ.s_end))

# The profile h_s(u) from 0 to 1 with relative slope s at u = 0 and zero slope at u = 1:
# h_s(u) = 1 - (1 - u)^p (1 + a u), p = max(2, s - 1), a = p - s; the cubic Hermite for s ≤ 3 (s = 0 the
# smoothstep), the power 1 - (1 - u)^s above; monotone for every s ≥ 0. And its integral H_s(U) from 0 to U.
@inline function _hpa(s)
    p = max(2 * one(s), s - 1)
    return p, p - s
end
@inline function _hprof(u, s)
    p, a = _hpa(s)
    v = 1 - u
    v > 0 || return one(promote_type(typeof(u), typeof(p)))
    return 1 - v^p * (1 + a * u)
end
@inline function _hint(U, s)
    p, a = _hpa(s)
    v = 1 - U
    v > 0 || return U - (1 + a) / (p + 1) + a / (p + 2)    # 0^(p + 1) has a NaN derivative in p
    return U - (1 + a) * (1 - v^(p + 1)) / (p + 1) + a * (1 - v^(p + 2)) / (p + 2)
end
@inline _hint1(s) = _hint(one(s), s)

# The relative slopes of phases I and IV at the onset and end (those of the padding, carried across), and of
# phases II and III at the zero crossing (the common slope).
_pad_slope(::Nothing, _, a, len, Δ, A) = zero(a / len)
_pad_slope(rp::NTuple{2, Any}, i, a, len, Δ, A) = _profile_slope0(rp[i]) * a / len * Δ / (A - a)
_pad_slope(rp::NTuple{3, Any}, i, a, len, Δ, A) = rp[i == 1 ? 2 : 3] * a / len * Δ / (A - a)
function _phase_slopes(A_peak, A_trough, pre, d, post, (a0, a1, rp), κ::Slopes)
    s1 = pre > 0 ? _pad_slope(rp, 1, a0, pre, d[1], A_peak) : κ.s_onset
    s4 = post > 0 ? _pad_slope(rp, 2, a1, post, d[4], A_trough) : κ.s_end
    m = κ.s_zero * (A_peak + A_trough) / (d[2] + d[3])
    return s1, m * d[2] / A_peak, m * d[3] / A_trough, s4
end

function _growth_rate(A_peak, A_trough, Δ, κ::Slopes, t, lv = _NOLEVELS)
    pre, d, post = _active(Δ)
    Δ1, Δ2, Δ3, Δ4 = d
    a0, a1, rp = lv
    s1, s2, s3, s4 = _phase_slopes(A_peak, A_trough, pre, d, post, lv, κ)
    z = zero(promote_type(typeof(A_peak), typeof(t), typeof(a0), typeof(s2)))
    t < 0 && return z
    t < pre && return z + _pad_onset(a0, pre, rp, t)
    s = t - pre
    s < Δ1 && return z + a0 + (A_peak - a0) * _hprof(s / Δ1, s1)
    s -= Δ1
    s < Δ2 && return z + A_peak * _hprof(1 - s / Δ2, s2)
    s -= Δ2
    s < Δ3 && return z - A_trough * _hprof(s / Δ3, s3)
    s -= Δ3
    s < Δ4 && return z - a1 - (A_trough - a1) * _hprof(1 - s / Δ4, s4)
    s -= Δ4
    s ≤ post && post > 0 && return z + _pad_end(a1, post, rp, s)
    return z
end

function _logincidence(A_peak, A_trough, Δ, κ::Slopes, t, lv = _NOLEVELS)
    pre, d, post = _active(Δ)
    Δ1, Δ2, Δ3, Δ4 = d
    a0, a1, rp = lv
    s1, s2, s3, s4 = _phase_slopes(A_peak, A_trough, pre, d, post, lv, κ)
    z = zero(promote_type(typeof(A_peak), typeof(t), typeof(a0), typeof(s2)))
    t ≤ 0 && return z
    t < pre && return z + _pad_onset_int(a0, pre, rp, t)
    R0 = z + (pre > 0 ? _pad_onset_int(a0, pre, rp, pre) : z)
    s = t - pre
    s < Δ1 && return R0 + a0 * s + (A_peak - a0) * Δ1 * _hint(s / Δ1, s1)
    R1 = R0 + a0 * Δ1 + (A_peak - a0) * Δ1 * _hint1(s1)
    s -= Δ1
    s < Δ2 && return R1 + A_peak * Δ2 * (_hint1(s2) - _hint(1 - s / Δ2, s2))
    R2 = R1 + A_peak * Δ2 * _hint1(s2)
    s -= Δ2
    s < Δ3 && return R2 - A_trough * Δ3 * _hint(s / Δ3, s3)
    R3 = R2 - A_trough * Δ3 * _hint1(s3)
    s -= Δ3
    s < Δ4 && return R3 - a1 * s - (A_trough - a1) * Δ4 * (_hint1(s4) - _hint(1 - s / Δ4, s4))
    R4 = R3 - a1 * Δ4 - (A_trough - a1) * Δ4 * _hint1(s4)
    s -= Δ4
    post > 0 || return R4
    return R4 + _pad_end_int(a1, post, rp, min(s, post))
end

"""
    growth_rate(θ::WaveParams, t::Real)

Return the growth rate ``r(t)`` of the wave at time `t` on the wave clock (`t = 0` at the wave start).
The rate is zero outside ``[0, T]``: the wave model does not extend past its own end.
"""
growth_rate(θ::WaveParams, t::Real) = _growth_rate(θ.A_peak, θ.A_trough, _Δ(θ), θ.κ, t, _lv(θ))

"""
    logincidence(θ::WaveParams, t::Real)

Return ``\\int_0^t r(s)\\,ds``, the log incidence relative to the wave start, in closed form.
"""
logincidence(θ::WaveParams, t::Real) = _logincidence(θ.A_peak, θ.A_trough, _Δ(θ), θ.κ, t, _lv(θ))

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

# log ∫₀ᵗ exp(R(s)) ds, with R(0) = 0, by quadrature on each padding and phase up to `t`; past the end of
# the wave the rate is zero and the incidence stays at its final value. In logs, to keep large waves finite.
function _log_cumulative(A_peak, A_trough, Δ, κ, t, lv = _NOLEVELS)
    pre, d, post = _active(Δ)
    z = zero(promote_type(typeof(A_peak), typeof(A_trough), typeof(pre), _ktype(κ), typeof(t), typeof(lv[1])))
    acc = oftype(z, -Inf)
    a = z
    for len in (pre, d..., post)
        b = min(a + len, t)
        if b > a
            h = b - a
            for k in eachindex(_GL_NODES)
                acc = logaddexp(acc,
                    log(h * _GL_WEIGHTS[k]) + _logincidence(A_peak, A_trough, Δ, κ, a + h * _GL_NODES[k], lv))
            end
        end
        a += len
    end
    t > a && (acc = logaddexp(acc, log(t - a) + _logincidence(A_peak, A_trough, Δ, κ, a, lv)))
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
           exp(_log_cumulative(θ.A_peak, θ.A_trough, _Δ(θ), θ.κ, t, _lv(θ)) - logincidence(θ, t_a))
end

## Shape specification ##

"""
    AbstractShapeSpec

How a [`WaveModel`](@ref) treats the curvature `κ` of the phase profile: [`FixedShape`](@ref) or
[`ContinuousShape`](@ref).
"""
abstract type AbstractShapeSpec end

"""
    FixedShape(κ)

Fix the curvature at `κ`, one number for all four phases or four, one per phase; `FixedShape(1.0)` is the
quarter sine of the original model.
"""
struct FixedShape <: AbstractShapeSpec
    κ::NTuple{4, Float64}
    function FixedShape(κ)
        κ4 = κ isa Real ? ntuple(_ -> κ, 4) : Tuple(κ)
        length(κ4) == 4 || throw(ArgumentError("κ is one number or four, one per phase."))
        all(k -> first(KAPPA_RANGE) ≤ k ≤ last(KAPPA_RANGE), κ4) ||
            throw(DomainError(κ, "κ must lie in $KAPPA_RANGE."))
        return new(map(Float64, κ4))
    end
end

"""
    ContinuousShape(lower = -1, upper = 1; shared = false)

Sample the curvatures as continuous parameters on `[lower, upper]`, the default of [`WaveModel`](@ref): one
per phase, `κ1`, …, `κ4`, or with `shared = true` one `κ` for all four phases.
"""
struct ContinuousShape <: AbstractShapeSpec
    lower::Float64
    upper::Float64
    shared::Bool
    function ContinuousShape(lower::Real = -1, upper::Real = 1; shared::Bool = false)
        first(KAPPA_RANGE) ≤ lower < upper ≤ last(KAPPA_RANGE) ||
            throw(DomainError((lower, upper), "need $(first(KAPPA_RANGE)) ≤ lower < upper ≤ 1."))
        return new(lower, upper, shared)
    end
end

"""
    SmoothShape()

Every phase an S-curve, flat at the rate peak and trough, with one slope at each other joint, shared by the
pieces on both sides, so that the rate has no kinks; the shape within a phase follows from the slopes at its
ends. The slope at the zero crossing `s_zero` is sampled, relative to the mean slope from the peak to the
trough: `π/2` is a sine-like crossing, below it a flat crossing that lingers near zero, above it a sharp one.
The slopes at the onset and end are those of the padding (see [`AbstractPadding`](@ref)); with
[`NoPadding`](@ref) they are sampled, `s_onset` and `s_end`, relative to the mean slope of phases I and IV.
"""
struct SmoothShape <: AbstractShapeSpec end

const _KAPPAS = (:κ1, :κ2, :κ3, :κ4)

# The sampled curvatures of a shape, as prior coordinates, with padding or without.
_shape_keys(::FixedShape, _) = ()
_shape_keys(s::ContinuousShape, _) = s.shared ? (:κ,) : _KAPPAS
_shape_keys(::SmoothShape, padded::Bool) = padded ? (:s_zero,) : (:μ_onset, :s_zero, :μ_end)

_shapespec(s::AbstractShapeSpec) = s
_shapespec(κ::Union{Real, NTuple{4, Real}}) = FixedShape(κ)
