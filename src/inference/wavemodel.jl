## Prior interface ##

"""
    AbstractWavePrior

A prior over the coordinates of a [`WaveModel`](@ref). A subtype implements
`marginals(prior, model, wave)`, which returns a `NamedTuple` of distributions keyed by `:A_peak`,
`:A_trough`, `:T`, `:p_peak`, `:p_zero`, `:p_trough`, those of the padding (`:p_onset`, `:p_end`,
`:q_onset`, `:q_end`, `:κ_onset`, `:κ_end`, as it has them), then `:ϵ`, `:l` (for a sampled lengthscale),
those of the shape (`:κ1`, …, `:κ4`, or `:κ` for a shared one; `:s_zero`, with `:μ_onset` and `:μ_end`
without padding) and optionally `:wave_size`.
"""
abstract type AbstractWavePrior end

"""
    marginals(prior::AbstractWavePrior, model::WaveModel, wave::AbstractWave)

Return the prior's distributions for fitting `wave` with `model`, a `NamedTuple` keyed as in
[`AbstractWavePrior`](@ref EpidemicRates.AbstractWavePrior): what a new prior type implements.
"""
function marginals end

## Model ##

"""
    WaveModel(; shape = SmoothShape(), padding = LinearPadding(), residual = GPResidual(),
              prior = DefaultPrior())
    WaveModel(model::WaveModel; kwargs...)

A growth-rate wave with its prior, fitted to a wave with `fit(model, wave)`: the four phases of [1], rise to
the rate peak, fall to the zero crossing, fall to the trough and return, with padding before the onset and
after the end (see [`WaveParams`](@ref)). The second form copies `model` and replaces the given fields.

The prior is placed on the rate amplitudes `A_peak` and `A_trough`, the duration `T` and the timing as
nested fractions, so that every phase scales with `T`: the onset at `T_onset = p_onset T`, the end of the
four phases at `T_end = T_onset + p_end (T - T_onset)`, and within them the zero crossing a fraction
`p_zero` of the way, the rate peak a fraction `p_peak` of the rise and the trough a fraction `p_trough` of
the fall. The rates at the onset and end are fractions of the amplitudes, `A_onset = q_onset A_peak` and
`A_end = q_end A_trough`.

- `shape`: the shape of the phases: a [`SmoothShape`](@ref), S-curves joined without kinks (the
  default), or the profile ``g_κ`` of [`KAPPA_RANGE`](@ref) with its curvature sampled
  ([`ContinuousShape`](@ref)) or fixed (a number, four numbers or a [`FixedShape`](@ref)).
- `padding`: before the onset and after the end: straight ramps from and to a zero rate
  ([`LinearPadding`](@ref), the default), curved ramps ([`CurvedPadding`](@ref)), held rates
  ([`ConstantPadding`](@ref)), a zero rate ([`ZeroPadding`](@ref)) or none ([`NoPadding`](@ref)), the
  four phases spanning the wave, the model of [1] with `shape = 1`.
- `residual`: the misfit of the rates around the wave: smooth ([`GPResidual`](@ref), the default, with
  its lengthscale sampled) or independent ([`WhiteResidual`](@ref)).
- `prior`: a [`DefaultPrior`](@ref), or an [`IndependentPrior`](@ref) fitted to past waves.

The sampler and the number of draws are settings of [`fit`](@ref), not of the model.

[1] - M. J. Y. Shin, J. Paireau, S. Cauchemez. Epidemics 55, 100908. 2026.
"""
struct WaveModel{K <: AbstractShapeSpec, R <: AbstractResidual, P <: AbstractWavePrior,
        D <: AbstractPadding}
    shape::K
    residual::R
    prior::P
    padding::D
    function WaveModel(; shape = SmoothShape(), padding::AbstractPadding = LinearPadding(),
            residual::AbstractResidual = GPResidual(), prior::AbstractWavePrior = DefaultPrior())
        shape = _shapespec(shape)
        _check_likelihood(prior, (; shape, padding, residual), "this model has")
        return new{typeof(shape), typeof(residual), typeof(prior), typeof(padding)}(
            shape, residual, prior, padding)
    end
end

Base.broadcastable(m::WaveModel) = Ref(m)

function WaveModel(m::WaveModel; shape = m.shape, padding = m.padding, residual = m.residual,
        prior = m.prior)
    return WaveModel(; shape, padding, residual, prior)
end

_padded(m::WaveModel) = _padded(m.padding)
_leveled(m::WaveModel) = _leveled(m.padding)

# The prior coordinates of the timing and levels, and of the shape with the curvatures of curved ramps.
_fraction_keys(m::WaveModel) = ((_padded(m) ? _PADDING_FRACTIONS : ())..., _PHASE_FRACTIONS...,
    (_leveled(m) ? _LEVEL_FRACTIONS : ())...)
_shape_keys(m::WaveModel) = (_shape_keys(m.shape, _padded(m))..., _ramp_keys(m.padding, m.shape)...)

# The quantities of a posterior, which follow from the model's type: the amplitudes, the levels with them,
# the inflection times, the fractions, the curvatures or slopes of curved ramps, the shape, ϵ and a sampled
# lengthscale.
function _quantities(M::Type{<:WaveModel{K, R, <:Any, D}}) where {K, R, D}
    padded, leveled = D !== NoPadding, !(D <: Union{NoPadding, ZeroPadding})
    q = (:A_peak, :A_trough, (leveled ? (:A_onset, :A_end) : ())...,
        (padded ? _INFLECTIONS : filter(∉((:T_onset, :T_end)), _INFLECTIONS))...,
        (padded ? _PADDING_FRACTIONS : ())..., _PHASE_FRACTIONS..., (leveled ? _LEVEL_FRACTIONS : ())...,
        (D === CurvedPadding ? (K === SmoothShape ? _RAMP_SLOPES : _RAMP_KAPPAS) : ())...,
        (K === SmoothShape ? (padded ? (:s_zero,) : (:s_onset, :s_zero, :s_end)) : _KAPPAS)..., :ϵ)
    return R <: GPResidual ? (q..., :l) : q
end
