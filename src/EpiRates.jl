module EpiRates

using Distributions
using KernelDensity
using Parameters
using Random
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

include("proc.jl")

include("kde.jl")

include("mcmc.jl")
export sample_past
export sample_current

include("legacy.jl")
export legacy_past
export legacy_current

include("stats.jl")

end
