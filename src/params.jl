## Wave parameters ##

"""
    WaveParams(; A_peak, A_trough, T_peak, T_zero, T_trough, T, κ = 1.0, T_onset = 0, T_end = T,
               A_onset = 0, A_end = 0, ramp = nothing)
    WaveParams(; A_peak, A_trough, Δ, κ = 1.0, A_onset = 0, A_end = 0, ramp = nothing)
    WaveParams(A_peak, A_trough, Δ::NTuple{4}, κ)
    WaveParams(A_peak, A_trough, Δ::NTuple{6}, κ, (A_onset, A_end), ramp = nothing)

Shape of one wave of the growth rate on the wave clock, `t = 0` at the wave's start and `T` its end. Four
phases run from the onset `T_onset` to `T_end`: the rate rises from `A_onset` to its peak `A_peak` at
`T_peak`, falls to zero at `T_zero` (the incidence peak), falls to its trough `-A_trough` at `T_trough` and
returns to `-A_end` at `T_end`. Before the onset and after the end is the padding, the wave outside the
epidemic: with `ramp = nothing` the rate holds at `A_onset` and `-A_end`; otherwise it ramps from zero at
the wave's start to `A_onset`, and from `-A_end` back to zero at the wave's end, in the family of the
phases (see [`CurvedPadding`](@ref)). With a curvature `κ`, `ramp = (κ_onset, κ_end)` (or one number for
both) in [`KAPPA_RANGE`](@ref), along the profile ``g_κ`` mirrored so that `κ = 1` is the cosine-like ramp
and `κ = 0` a line. With the slopes of a [`SmoothShape`](@ref), `ramp = (s_edge, s_onset, s_end)` (or one
number for all three) in `[0, 2.1]`: cubics with relative slope `s_edge` at the wave's start and end,
`s_onset` at the onset and `s_end` at the end, all 1 a line. With `T_onset = 0`, `T_end = T` and zero
levels, the four phases span the wave, the model of [1].

Give either the times or the durations `Δ`: the four phases `(T_peak - T_onset, T_zero - T_peak,
T_trough - T_zero, T_end - T_trough)`, or six with the padding before and after,
`(T_onset, …, T - T_end)`. The times are increasing by construction; `0 ≤ A_onset ≤ A_peak` and
`0 ≤ A_end ≤ A_trough`.

Each phase follows the profile ``g_κ`` of [`KAPPA_RANGE`](@ref) with its own curvature: `κ` is one number
for all four phases or four, one per phase. `κ = 1` is the quarter sine of [1], `κ = 0` is linear and
`κ = -1` is the quarter sine reflected through the midpoint of the phase.

[1] - M. J. Y. Shin, J. Paireau, S. Cauchemez. "Leveraging regularity in COVID-19 growth rate dynamics
for epidemic wave forecasting". Epidemics 55, 100908. 2026.

# Examples

```jldoctest
julia> θ = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54, T = 65);

julia> inflections(θ)
(T_onset = 0.0, T_peak = 21.0, T_zero = 39.0, T_trough = 54.0, T_end = 65.0, T = 65.0)
```
"""
struct WaveParams{T <: Real, K, P}
    A_peak::T
    A_trough::T
    A_onset::T
    A_end::T
    Δ::NTuple{4, T}     # the four phases
    pre::T              # the padding before the onset, T_onset
    post::T             # and after the end, T - T_end
    κ::K                # a curvature per phase, NTuple{4, T}, or the slopes of a SmoothShape
    ramp::P             # nothing for held rates, or ramps from zero: (κ_onset, κ_end) or (s_edge, s_onset, s_end)
    function WaveParams{T}(A_peak, A_trough, Δ, κ, pre = zero(T), post = zero(T),
            A_onset = zero(T), A_end = zero(T), ramp = nothing) where {T <: Real}
        A_peak > 0 || throw(DomainError(A_peak, "A_peak must be positive."))
        A_trough > 0 || throw(DomainError(A_trough, "A_trough must be positive."))
        0 ≤ A_onset ≤ A_peak ||
            throw(DomainError(A_onset, "A_onset must lie in [0, A_peak]."))
        0 ≤ A_end ≤ A_trough || throw(DomainError(A_end, "A_end must lie in [0, A_trough]."))
        all(>(0), Δ) || throw(DomainError(Δ, "phase durations must be positive."))
        pre ≥ 0 && post ≥ 0 ||
            throw(DomainError((pre, post), "the padding before and after must be ≥ 0."))
        inrange(k) = first(KAPPA_RANGE) ≤ k ≤ last(KAPPA_RANGE)
        n = κ isa Slopes ? 3 : 2                    # the ramps' slopes, or their curvatures
        rp = isnothing(ramp) ? nothing : map(T, ramp isa Real ? ntuple(_ -> ramp, n) : Tuple(ramp))
        isnothing(rp) || length(rp) == n && all(κ isa Slopes ? (s -> 0 ≤ s ≤ _SMAX) : inrange, rp) ||
            throw(DomainError(ramp, κ isa Slopes ?
                                    "the ramps of the smooth shape are three slopes (or one) in [0, $_SMAX]." :
                                    "the ramps are two curvatures (or one) in $KAPPA_RANGE."))
        P = typeof(rp)
        if κ isa Slopes
            κT = map(T, κ)
            0 ≤ κT.s_onset ≤ _SMAX && 0 ≤ κT.s_end ≤ _SMAX && κT.s_zero > 0 ||
                throw(DomainError(κ, "s_onset and s_end must lie in [0, $_SMAX] and s_zero be positive."))
            return new{T, Slopes{T}, P}(A_peak, A_trough, A_onset, A_end, Δ, pre, post, κT, rp)
        end
        κ4 = κ isa Real ? ntuple(_ -> κ, 4) : Tuple(κ)
        all(inrange, κ4) ||
            throw(DomainError(κ, "κ must lie in $KAPPA_RANGE, where the profile is monotone."))
        return new{T, NTuple{4, T}, P}(A_peak, A_trough, A_onset, A_end, Δ, pre, post, map(T, κ4), rp)
    end
end

# The same wave with its numbers stored as `T`. Rounding is monotone, so the checks still hold.
function WaveParams{T}(θ::WaveParams) where {T <: Real}
    return WaveParams{T}(T(θ.A_peak), T(θ.A_trough), map(T, θ.Δ), θ.κ, T(θ.pre), T(θ.post), T(θ.A_onset),
        T(θ.A_end), θ.ramp)
end

# A stored draw in Float64, for computing with: posteriors may store their draws in Float32.
_f64(θ::WaveParams{Float64}) = θ
_f64(θ::WaveParams) = WaveParams{Float64}(θ)

function WaveParams(A_peak::Real, A_trough::Real, Δ::NTuple{4, Real}, κ)
    T = float(promote_type(typeof(A_peak), typeof(A_trough), map(typeof, Δ)..., _ktype(κ)))
    return WaveParams{T}(A_peak, A_trough, map(T, Δ), κ)
end
function WaveParams(A_peak::Real, A_trough::Real, Δ::NTuple{6, Real}, κ, (A_onset, A_end) = (0, 0),
        ramp = nothing)
    T = float(promote_type(typeof(A_peak), typeof(A_trough), map(typeof, Δ)..., _ktype(κ),
        typeof(A_onset), typeof(A_end), _ktype(something(ramp, false))))
    return WaveParams{T}(A_peak, A_trough, map(T, Δ[2:5]), κ, T(Δ[1]), T(Δ[6]), T(A_onset), T(A_end),
        ramp)
end

# The six durations (the padding before the onset, the four phases, the padding after) and the padding
# `(A_onset, A_end, ramp)`, as the internal functions of the shape take them.
_Δ(θ::WaveParams) = (θ.pre, θ.Δ..., θ.post)
_lv(θ::WaveParams) = (θ.A_onset, θ.A_end, θ.ramp)

function WaveParams(; A_peak, A_trough, κ = 1.0, Δ = nothing, T_peak = nothing,
        T_zero = nothing, T_trough = nothing, T = nothing, T_onset = 0, T_end = T,
        A_onset = 0, A_end = 0, ramp = nothing)
    times = (T_peak, T_zero, T_trough, T)
    if isnothing(Δ)
        any(isnothing, times) &&
            throw(ArgumentError("give either Δ or all of T_peak, T_zero, T_trough, T."))
        Δ = (T_onset, T_peak - T_onset, T_zero - T_peak, T_trough - T_zero, T_end - T_trough,
            T - T_end)
    elseif any(!isnothing, times)
        throw(ArgumentError("give either Δ or the inflection times, not both."))
    end
    Δ = Tuple(Δ)
    length(Δ) == 4 && (Δ = (0, Δ..., 0))
    length(Δ) == 6 || throw(ArgumentError("Δ has four phases, or six with the padding."))
    return WaveParams(A_peak, A_trough, Δ, κ, (A_onset, A_end), ramp)
end

const _INFLECTIONS = (:T_onset, :T_peak, :T_zero, :T_trough, :T_end, :T)
const _DURATIONS = (:Δ1, :Δ2, :Δ3, :Δ4)

"""
    WaveParams(θ::WaveParams; kwargs...)

Copy `θ` with the given fields replaced. Accept `A_peak`, `A_trough`, `A_onset`, `A_end`, `κ` and `ramp`,
together with either inflection times (`T_onset`, `T_peak`, `T_zero`, `T_trough`, `T_end`, `T`) or
durations (`Δ1`, …, `Δ4` of the four phases, or `Δ`, four or six as in [`WaveParams`](@ref)), not both.
Replaced times leave the others in place; replaced durations leave the others, and with four the padding
before and after, in place.

# Examples

```jldoctest
julia> θ = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54, T = 65);

julia> WaveParams(θ; T_zero = 42, κ = 0)
WaveParams(A_peak = 0.045, A_trough = 0.043, T_peak = 21.0, T_zero = 42.0, T_trough = 54.0, T = 65.0, κ = 0.0)

julia> inflections(WaveParams(θ; Δ1 = 25)).T_zero
43.0
```
"""
function WaveParams(θ::WaveParams; A_peak = θ.A_peak, A_trough = θ.A_trough,
        A_onset = θ.A_onset, A_end = θ.A_end, κ = θ.κ, ramp = θ.ramp, kwargs...)
    names = keys(kwargs)
    lv = (A_onset, A_end)
    isempty(names) && return WaveParams(A_peak, A_trough, _Δ(θ), κ, lv, ramp)
    if names == (:Δ,)
        Δ = Tuple(kwargs[:Δ])
        length(Δ) == 4 && (Δ = (θ.pre, Δ..., θ.post))
        return WaveParams(A_peak, A_trough, Δ, κ, lv, ramp)
    elseif all(in(_INFLECTIONS), names)
        k = merge(inflections(θ), values(kwargs))
        return WaveParams(; A_peak, A_trough, A_onset, A_end, κ, ramp, k...)
    elseif all(in(_DURATIONS), names)
        Δ = Tuple(merge(NamedTuple{_DURATIONS}(θ.Δ), values(kwargs)))
        return WaveParams(A_peak, A_trough, (θ.pre, Δ..., θ.post), κ, lv, ramp)
    end
    throw(ArgumentError("replace inflection times or durations, not both, from " *
                        "$(join(map(repr, (_INFLECTIONS..., _DURATIONS..., :Δ)), ", ")); got $names."))
end

Base.broadcastable(θ::WaveParams) = Ref(θ)

"""
    inflections(θ::WaveParams)

Return the times `(T_onset, T_peak, T_zero, T_trough, T_end, T)` on the wave clock: the onset, the rate
peak, the zero crossing (the incidence peak), the rate trough, the end of the four phases and the end of the
wave. The second derivative of the log incidence (``r'``) changes sign at `T_peak` and `T_trough`, and that
of the growth rate at `T_zero` (for `κ ≠ 0`); at `κ = 1`, the model of [1] in [`WaveParams`](@ref), both
are zero there.
"""
function inflections(θ::WaveParams)
    Δ1, Δ2, Δ3, Δ4 = θ.Δ
    a = θ.pre
    return (T_onset = a, T_peak = a + Δ1, T_zero = a + Δ1 + Δ2, T_trough = a + Δ1 + Δ2 + Δ3,
        T_end = a + Δ1 + Δ2 + Δ3 + Δ4, T = a + Δ1 + Δ2 + Δ3 + Δ4 + θ.post)
end

# The timing as nested fractions, the coordinates of the prior: the onset a fraction `p_onset` of the wave,
# the four phases a fraction `p_end` of the rest, and within them the zero crossing a fraction `p_zero`, the
# rate peak a fraction `p_peak` of the rise and the trough a fraction `p_trough` of the fall. The levels are
# fractions of the amplitudes, `q_onset = A_onset / A_peak` and `q_end = A_end / A_trough`.
const _FRACTIONS = (:p_onset, :p_end, :p_peak, :p_zero, :p_trough)
const _PHASE_FRACTIONS = (:p_peak, :p_zero, :p_trough)
const _LEVEL_FRACTIONS = (:q_onset, :q_end)

function _durations(T, p_peak, p_zero, p_trough)
    tz = p_zero * T
    return (p_peak * tz, (1 - p_peak) * tz, p_trough * (T - tz), (1 - p_trough) * (T - tz))
end
function _durations(T, p_onset, p_end, p_peak, p_zero, p_trough)
    pre = p_onset * T
    D = p_end * (T - pre)
    return (pre, _durations(D, p_peak, p_zero, p_trough)..., T - pre - D)
end

function _fractions(θ::WaveParams)
    Δ1, Δ2, Δ3, Δ4 = θ.Δ
    D = Δ1 + Δ2 + Δ3 + Δ4
    return (p_onset = θ.pre / duration(θ), p_end = D / (D + θ.post), p_peak = Δ1 / (Δ1 + Δ2),
        p_zero = (Δ1 + Δ2) / D, p_trough = Δ3 / (Δ3 + Δ4), q_onset = θ.A_onset / θ.A_peak,
        q_end = θ.A_end / θ.A_trough)
end

"""
    duration(θ::WaveParams)

Return the duration `T` of the wave.
"""
duration(θ::WaveParams) = θ.pre + sum(θ.Δ) + θ.post

"""
    rate_peak(θ::WaveParams)

Return the `(time, value)` of the maximum of the growth rate.
"""
rate_peak(θ::WaveParams) = (time = θ.pre + θ.Δ[1], value = θ.A_peak)

"""
    rate_trough(θ::WaveParams)

Return the `(time, value)` of the minimum of the growth rate.
"""
rate_trough(θ::WaveParams) = (time = inflections(θ).T_trough, value = -θ.A_trough)

function Base.show(io::IO, θ::WaveParams)
    k = inflections(θ)
    r(x) = round(x; sigdigits = 4)
    κ = θ.κ isa Slopes ? "(" * join([(θ.pre > 0 ? () : ("s_onset = $(r(θ.κ.s_onset))",))...,
                                      "s_zero = $(r(θ.κ.s_zero))",
                                      (θ.post > 0 ? () : ("s_end = $(r(θ.κ.s_end))",))...], ", ") * ")" :
        allequal(θ.κ) ? r(first(θ.κ)) : map(r, θ.κ)
    pad = isnothing(θ.ramp) ? () :
          θ.ramp == (θ.κ isa Slopes ? (1, 1, 1) : (0, 0)) ? (", ramp = linear",) : (", ramp = ", map(r, θ.ramp))
    print(io, "WaveParams(A_peak = ", r(θ.A_peak), ", A_trough = ", r(θ.A_trough),
        (θ.A_onset > 0 ? (", A_onset = ", r(θ.A_onset)) : ())...,
        (θ.A_end > 0 ? (", A_end = ", r(θ.A_end)) : ())...,
        (θ.pre > 0 ? (", T_onset = ", r(k.T_onset)) : ())..., ", T_peak = ",
        r(k.T_peak), ", T_zero = ", r(k.T_zero), ", T_trough = ", r(k.T_trough),
        (θ.post > 0 ? (", T_end = ", r(k.T_end)) : ())..., ", T = ", r(k.T), ", κ = ", κ, pad..., ")")
end
