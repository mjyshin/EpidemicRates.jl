module EpiRates

using Parameters
using Statistics
using Turing

include("params.jl")
export TimeParam
export DeltaParam

include("models.jl")
export r̂
export x̂
export R̂
export ϵ_model
export ϵ_smooth

include("data.jl")
export descale
export rescale

include("mcmc.jl")
export rate_mean
export get_prior
export get_sampler

include("stats.jl")

end
