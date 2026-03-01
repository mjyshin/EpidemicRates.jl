#==================#
#= Point estimate =#
#==================#

Statistics.mean(θ_::Union{Vector{TimeParam}, Vector{DeltaParam}}) = begin
    θ̄ = mean(Vector.(θ_))
    θ̄[7:10] .= round.(Int, θ̄[7:10])
    eltype(θ_)(θ̄)
end
Statistics.median(θ_::Union{Vector{TimeParam}, Vector{DeltaParam}}) = eltype(θ_)(median(hcat(Vector.(θ_)...), dims=2)[:])
