module EpiRates

## Dependencies ##

using Distributions: Categorical, Dirichlet, LogNormal, Uniform, logccdf, logcdf, logdiffcdf, logpdf,
                     ncategories, probs, truncated
using DynamicPPL: @addlogprob!, @model, returned, to_submodel
using LogExpFunctions: logsumexp, softmax
using MCMCDiagnosticTools: ess, rhat
using Random: Random, AbstractRNG
using SciMLPublic: @public
using Statistics: Statistics, mean, median, quantile
using Turing: MCMCSerial, MCMCThreads, NUTS, sample
import StatsAPI: fit

## Source ##

include("params.jl")
include("shape.jl")
include("data/waves.jl")

include("inference/timeparams.jl")
include("inference/posterior.jl")
include("inference/priors.jl")
include("inference/models.jl")
include("inference/fit.jl")

## Exports ##

export fit, median
export WaveParams, KAPPA_RANGE, knots, duration, ratepeak, ratetrough, incidencepeak
export growthrate, logincidence, incidence
export FourPhase, FixedShape, ShapeGrid, ContinuousShape
export Durations, KnotTimes, Fractions, Amplitudes, Areas
export CompleteWave, OngoingWave
export DefaultPrior, IndependentPrior
export WaveModel, WavePosterior, turingmodel, fitinfo, shapeweights
export NUTS

@public AbstractShapeSpec, AbstractAmplitudeParametrisation, AbstractTimeParametrisation,
AbstractWave, AbstractWavePrior
@public marginals, coords, coordnames

end # module EpiRates
