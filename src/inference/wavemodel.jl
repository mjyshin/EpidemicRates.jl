## Prior interface ##

"""
    AbstractWavePrior

A prior over the coordinates of a [`WaveModel`](@ref). A subtype implements
`marginals(prior, model, wave)`, which returns a `NamedTuple` of distributions keyed by `:A_peak`,
`:A_trough`, `:T`, `:p_peak`, `:p_zero`, `:p_trough`, `:ϵ`, `:l` (for a sampled lengthscale), `:κ` (unless `κ` is fixed) and
optionally `:wave_size`.
"""
abstract type AbstractWavePrior end

## Model ##

"""
    WaveModel(; shape = ContinuousShape(), residual = GPResidual(), prior = DefaultPrior())
    WaveModel(model::WaveModel; kwargs...)

The four-phase growth-rate wave of [1] with its prior, fitted to a wave with `fit(model, wave)`: rise to the rate peak, fall to the zero crossing, fall to the trough, and return to
zero. The second form copies `model` and replaces the given fields. The prior is placed on the rate
amplitudes `A_peak` and `A_trough`, the duration `T` and the timing as nested fractions: the zero
crossing at `T_zero = p_zero T`, the rate peak at `T_peak = p_peak T_zero` and the trough at
`T_trough = T_zero + p_trough (T - T_zero)`, so that every phase scales with `T`.

- `shape`: the curvature `κ`: a number to fix it, a [`FixedShape`](@ref) or a [`ContinuousShape`](@ref).
- `residual`: the misfit of the rates around the wave: smooth ([`GPResidual`](@ref), the default, with
  its lengthscale sampled) or independent ([`WhiteResidual`](@ref)).
- `prior`: a [`DefaultPrior`](@ref), or an [`IndependentPrior`](@ref) fitted to past waves.

The sampler and the number of draws are settings of [`fit`](@ref), not of the model.

[1] - M. J. Y. Shin, J. Paireau, S. Cauchemez. Epidemics 55, 100908. 2026.
"""
struct WaveModel{K <: AbstractShapeSpec, R <: AbstractResidual, P <: AbstractWavePrior}
    shape::K
    residual::R
    prior::P
    function WaveModel(; shape = ContinuousShape(),
            residual::AbstractResidual = GPResidual(), prior::AbstractWavePrior = DefaultPrior())
        shape = _shapespec(shape)
        return new{typeof(shape), typeof(residual), typeof(prior)}(shape, residual, prior)
    end
end

Base.broadcastable(m::WaveModel) = Ref(m)

function WaveModel(m::WaveModel; shape = m.shape, residual = m.residual, prior = m.prior)
    return WaveModel(; shape, residual, prior)
end

# The quantities of a posterior: those of every wave, and the lengthscale of a GP residual.
_quantities(::Type) = _QUANTITIES
_quantities(::Type{<:WaveModel{<:Any, <:GPResidual}}) = (_QUANTITIES..., :l)
