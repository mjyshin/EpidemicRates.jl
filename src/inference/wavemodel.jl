## Prior interface ##

"""
    AbstractWavePrior

A prior over the coordinates of a [`WaveModel`](@ref). A subtype implements
`marginals(prior, model, wave)`, which returns a `NamedTuple` of distributions keyed by the amplitude
coordinates, the time coordinates, `:ϵ`, and `:κ` (unless `κ` is fixed).
"""
abstract type AbstractWavePrior end

## Model ##

"""
    WaveModel(; shape = ContinuousShape(), times = Durations(), amplitudes = Amplitudes(),
              residual = WhiteResidual(), prior = DefaultPrior(), sampler = NUTS(0.8), ndraws = 1000,
              nchains = 4)
    WaveModel(model::WaveModel; kwargs...)

The four-phase growth-rate wave of [1] with its prior and sampler settings, fitted to a wave with
`fit(model, wave)`: rise to the rate peak, fall to the zero crossing, fall to the trough, and return to
zero. The second form copies `model` and replaces the given fields.

- `shape`: the curvature `κ`: a number to fix it, a [`FixedShape`](@ref), a [`DiscreteShape`](@ref) or
  a [`ContinuousShape`](@ref).
- `times`: the coordinates of the prior on the timing ([`Durations`](@ref), [`InflectionTimes`](@ref),
  [`Fractions`](@ref)).
- `amplitudes`: the coordinates of the prior on the magnitude ([`Amplitudes`](@ref), [`Areas`](@ref)).
- `residual`: the misfit of the rates around the wave: independent ([`WhiteResidual`](@ref)) or smooth
  ([`GPResidual`](@ref)).
- `prior`: a [`DefaultPrior`](@ref), or an [`IndependentPrior`](@ref) fitted to past waves.
- `sampler`, `ndraws`, `nchains`: the Turing sampler, and the draws per chain and number of chains.

[1] - M. J. Y. Shin, J. Paireau, S. Cauchemez. Epidemics 55, 100908. 2026.
"""
struct WaveModel{K <: AbstractShapeSpec, T <: AbstractTimeParametrisation,
    A <: AbstractAmplitudeParametrisation, R <: AbstractResidual, P <: AbstractWavePrior, S}
    shape::K
    times::T
    amplitudes::A
    residual::R
    prior::P
    sampler::S
    ndraws::Int
    nchains::Int
    function WaveModel(;
            shape = ContinuousShape(), times::AbstractTimeParametrisation = Durations(),
            amplitudes::AbstractAmplitudeParametrisation = Amplitudes(),
            residual::AbstractResidual = WhiteResidual(), prior::AbstractWavePrior = DefaultPrior(),
            sampler = NUTS(0.8), ndraws::Integer = 1000, nchains::Integer = 4)
        ndraws > 0 || throw(DomainError(ndraws, "ndraws must be positive."))
        nchains > 0 || throw(DomainError(nchains, "nchains must be positive."))
        shape = _shapespec(shape)
        return new{typeof(shape), typeof(times), typeof(amplitudes),
            typeof(residual), typeof(prior),
            typeof(sampler)}(
            shape, times, amplitudes, residual, prior, sampler, ndraws, nchains)
    end
end

Base.broadcastable(m::WaveModel) = Ref(m)

function WaveModel(
        m::WaveModel; shape = m.shape, times = m.times, amplitudes = m.amplitudes,
        residual = m.residual, prior = m.prior, sampler = m.sampler, ndraws = m.ndraws,
        nchains = m.nchains)
    return WaveModel(; shape, times, amplitudes, residual, prior, sampler, ndraws, nchains)
end

# The quantities of a posterior: those of every wave, and the lengthscale of a GP residual.
_quantities(::Type) = _QUANTITIES
_quantities(::Type{<:WaveModel{<:Any, <:Any, <:Any, <:GPResidual}}) = (_QUANTITIES..., :l)
