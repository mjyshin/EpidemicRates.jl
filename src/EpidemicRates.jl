module EpidemicRates

## Dependencies ##

using Distributions: Beta, Categorical, ContinuousUnivariateDistribution, Dirichlet,
                     LogNormal, Normal, Uniform,
                     logccdf, logcdf, logdiffcdf, logpdf, ncategories, probs, truncated
using DynamicPPL: @addlogprob!, @model, InitFromParams, logjoint, returned, to_submodel
using KernelFunctions: ExponentialKernel, Kernel, Matern32Kernel, Matern52Kernel,
                       WhiteKernel, kernelmatrix,
                       with_lengthscale
using LinearAlgebra: I, Symmetric, cholesky, diag, eigen, issuccess
using LogExpFunctions: log1mexp, logaddexp, logit, logsumexp, softmax
using MCMCDiagnosticTools: MCMCDiagnosticTools, ess, rhat
using Optim: Optim, NelderMead, optimize
using Peaks: peakproms
using Random: Random, AbstractRNG
using RecipesBase: @recipe, @series
using SciMLPublic: @public
using StaticArrays: @SMatrix, SMatrix, SVector
using Statistics: Statistics, mean, median, quantile, std
using StatsBase: StatsBase, summarystats
using Turing: MCMCSerial, MCMCThreads, NUTS, sample
using StatsAPI: StatsAPI, predict
import StatsAPI: fit

## Source ##

include("params.jl")
include("shape.jl")
include("data/waves.jl")
include("data/segment.jl")

include("inference/timeparams.jl")
include("inference/posterior.jl")
include("inference/statespace.jl")
include("inference/residual.jl")
include("inference/wavemodel.jl")
include("inference/priors.jl")
include("inference/models.jl")
include("inference/fit.jl")

include("forecast.jl")
include("plotting.jl")

## Exports ##

export fit, predict, mean, median, quantile, rhat, ess, summarystats
export WaveParams, KAPPA_RANGE, inflections, duration, rate_peak, rate_trough,
       incidence_peak
export growth_rate, logincidence, incidence, cumulative_incidence
export FixedShape, DiscreteShape, ContinuousShape
export Durations, InflectionTimes, Fractions, Amplitudes, Areas
export PastWave, CurrentWave, Waves, segment
export DefaultPrior, IndependentPrior
export WhiteResidual, GPResidual
export WaveModel, WavePosterior, turing_model, shape_weights
export WaveForecast
export NUTS

@public AbstractShapeSpec,
AbstractAmplitudeParametrisation, AbstractTimeParametrisation, AbstractResidual,
AbstractWave, AbstractWavePrior
@public marginals, coords, coord_names

end # module EpidemicRates
