#==================#
#= Point estimate =#
#==================#

Statistics.mean(θ::Union{Array{TimeParam}, Array{DeltaParam}}) = begin
    θ̄ = mean(Vector.(θ[:]))
    θ̄[7:10] .= round.(Int, θ̄[7:10])
    eltype(θ)(θ̄)
end
Statistics.median(θ::Union{Array{TimeParam}, Array{DeltaParam}}) = begin
    θ̄ = median(hcat(Vector.(θ[:])...), dims=2)[:]
    θ̄[7:10] .= round.(Int, θ̄[7:10])
    eltype(θ)(θ̄)
end
Statistics.std(θ::Union{Array{TimeParam}, Array{DeltaParam}}) = begin
    s_θ = std(Vector.(θ[:]))
    (; (fieldnames(eltype(θ)) .=> s_θ)...)
end


#=========================#
#= Trajectory statistics =#
#=========================#

function get_stats(x::Vector{<:Vector{<:Real}}, sig::AbstractVector{<:Real}=[0.5, 0.9])
    X = hcat(x...)
    μ = mean(X, dims=2)[:]
    σ = std(X, dims=2)[:]
    m = median(X, dims=2)[:]
    l = [quantile.(eachrow(X), (1 - β)/2) for β ∈ sig]
    u = [quantile.(eachrow(X), 1 - (1 - β)/2) for β ∈ sig]

    (μ=μ, σ=σ, m=m, l=l, u=u, sig=sig)
end
