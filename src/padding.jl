## Padding ##

"""
    AbstractPadding

What a [`WaveModel`](@ref) puts before the onset and after the end of the four phases: [`NoPadding`](@ref),
[`ZeroPadding`](@ref), [`ConstantPadding`](@ref), [`LinearPadding`](@ref) (the default) or
[`CurvedPadding`](@ref). Any padding works with any shape.
"""
abstract type AbstractPadding end

"""
    NoPadding()

No padding: the four phases span the wave, from a zero rate at its start to a zero rate at its end. Under
[`SmoothShape`](@ref) the slopes `s_onset` and `s_end` with which phase I leaves zero and phase IV returns
to it are sampled.
"""
struct NoPadding <: AbstractPadding end

"""
    ZeroPadding()

A zero rate before the onset and after the end, for a sampled time. Under [`SmoothShape`](@ref) phase I
then leaves zero flat, and phase IV returns to it flat.
"""
struct ZeroPadding <: AbstractPadding end

"""
    ConstantPadding()

A constant rate before the onset, `A_onset = q_onset A_peak`, and after the end, `-A_end = -q_end A_trough`,
with sampled levels and times. Under [`SmoothShape`](@ref) phase I then leaves the level flat, and phase IV
returns to it flat.
"""
struct ConstantPadding <: AbstractPadding end

"""
    LinearPadding()

Straight ramps, from a zero rate at the wave's start to `A_onset = q_onset A_peak` at the onset, and from
`-A_end = -q_end A_trough` at the end back to zero at the wave's end, with sampled levels and times; the
default of [`WaveModel`](@ref). Under [`SmoothShape`](@ref) the phases continue the ramps with their slope.
"""
struct LinearPadding <: AbstractPadding end

"""
    CurvedPadding()

Ramps as [`LinearPadding`](@ref), curved in the family of the phases. Under [`SmoothShape`](@ref) each ramp
is a cubic between sampled slopes, relative to its straight line: `s_edge` where the ramps leave and return
to zero at the wave's start and end, `s_onset` at the onset and `s_end` at the end, carried into phases I
and IV; all 1 is straight. Under the κ shapes each ramp follows the profile ``g_κ`` of
[`KAPPA_RANGE`](@ref) with a sampled curvature, `κ_onset` and `κ_end`: `κ = 1` is the cosine-like ramp, slow
to fast into the onset and fast to slow out of the end, `κ = 0` is straight and `κ = -1` the reverse of
`κ = 1`.
"""
struct CurvedPadding <: AbstractPadding end

# Whether the padding has sampled times, sampled levels, and ramps from zero (fixed straight or curved).
_padded(::AbstractPadding) = true
_padded(::NoPadding) = false
_leveled(::AbstractPadding) = true
_leveled(::Union{NoPadding, ZeroPadding}) = false
_ramped(::Union{LinearPadding, CurvedPadding}) = true
_ramped(::AbstractPadding) = false

# The prior coordinates of the padding's timing, and of curved ramps: their curvatures under the κ shapes,
# their slopes as fractions of _SMAX under the smooth shape; and the quantities of curved ramps.
const _PADDING_FRACTIONS = (:p_onset, :p_end)
const _RAMP_KAPPAS = (:κ_onset, :κ_end)
const _RAMP_SLOPES = (:s_edge, :s_onset, :s_end)
_ramp_keys(::AbstractPadding, _) = ()
_ramp_keys(::CurvedPadding, shape) = shape isa SmoothShape ? (:μ_edge, :μ_onset, :μ_end) : _RAMP_KAPPAS
# The ramps of linear padding: straight in either family.
_linear_ramp(shape) = shape isa SmoothShape ? (1.0, 1.0, 1.0) : (0.0, 0.0)
