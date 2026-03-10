#===============#
#= Prior types =#
#===============#

struct TimePrior
    A_peak::Distribution
    A_trough::Distribution
    T_peak::Distribution
    T_zero::Distribution
    T_trough::Distribution
    T::Distribution
    c1::Distribution
    c2::Distribution
    c3::Distribution
    c4::Distribution
    ϵ1::Distribution
    ϵ2::Distribution
    ϵ3::Distribution
    ϵ4::Distribution
    l::Distribution
end

struct DeltaPrior
    A_peak::Distribution
    A_trough::Distribution
    ΔT1::Distribution
    ΔT2::Distribution
    ΔT3::Distribution
    ΔT4::Distribution
    c1::Distribution
    c2::Distribution
    c3::Distribution
    c4::Distribution
    ϵ1::Distribution
    ϵ2::Distribution
    ϵ3::Distribution
    ϵ4::Distribution
    l::Distribution
end


#=================#
#= Turing models =#
#=================#

@model function rate_mean(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    ρ::TimePrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0, T_fixed::Real=NaN,
    ϵ1_min::Real=0, ϵ1_max::Real=Inf,
    ϵ2_min::Real=0, ϵ2_max::Real=Inf,
    ϵ3_min::Real=0, ϵ3_max::Real=Inf,
    ϵ4_min::Real=0, ϵ4_max::Real=Inf
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end

    T_max = isnan(T_fixed) ? Inf : T_fixed
    T_peak ~ truncated(ρ.T_peak, 0, T_max)
    if !(0 < T_peak < T_max) Turing.@addlogprob!(-Inf); return nothing end
    T_zero ~ truncated(ρ.T_zero, T_peak, T_max)
    if !(T_peak < T_zero < T_max) Turing.@addlogprob!(-Inf); return nothing end
    T_trough ~ truncated(ρ.T_trough, T_zero, T_max)
    if !(T_zero < T_trough < T_max) Turing.@addlogprob!(-Inf); return nothing end
    if isnan(T_fixed)
        T_min = max(T_min, T_trough)
        T ~ truncated(ρ.T, lower=T_min)
        if T ≤ T_min Turing.@addlogprob!(-Inf); return nothing end
    else T = T_fixed end

    c1 ~ truncated(ρ.c1, 1, 3)
    if !(1 ≤ c1 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 1, 3)
    if !(1 ≤ c2 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 1, 3)
    if !(1 ≤ c3 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 1, 3)
    if !(1 ≤ c4 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end

    ϵ1_min, ϵ1_max = max(ϵ1_min, 0), max(ϵ1_max, 0)
    ϵ1 ~ truncated(ρ.ϵ1, ϵ1_min, ϵ1_max)
    if !(ϵ1_min < ϵ1 ≤ ϵ1_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ2_min, ϵ2_max = max(ϵ2_min, 0), max(ϵ2_max, 0)
    ϵ2 ~ truncated(ρ.ϵ2, ϵ2_min, ϵ2_max)
    if !(ϵ2_min < ϵ2 ≤ ϵ2_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ3_min, ϵ3_max = max(ϵ3_min, 0), max(ϵ3_max, 0)
    ϵ3 ~ truncated(ρ.ϵ3, ϵ3_min, ϵ3_max)
    if !(ϵ3_min < ϵ3 ≤ ϵ3_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ4_min, ϵ4_max = max(ϵ4_min, 0), max(ϵ4_max, 0)
    ϵ4 ~ truncated(ρ.ϵ4, ϵ4_min, ϵ4_max)
    if !(ϵ4_min < ϵ4 ≤ ϵ4_max) Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c1=c1-2, c2=c2-2, c3=c3-2, c4=c4-2, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end

@model function rate_mean(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    ρ::DeltaPrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0, T_fixed::Real=NaN,
    ϵ1_min::Real=0, ϵ1_max::Real=Inf,
    ϵ2_min::Real=0, ϵ2_max::Real=Inf,
    ϵ3_min::Real=0, ϵ3_max::Real=Inf,
    ϵ4_min::Real=0, ϵ4_max::Real=Inf
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end

    T_max = isnan(T_fixed) ? Inf : T_fixed
    ΔT1 ~ truncated(ρ.ΔT1, 0, T_max)
    if !(0 < ΔT1 < T_max) Turing.@addlogprob!(-Inf); return nothing end
    T_peak = ΔT1
    ΔT2_max = T_max - T_peak
    ΔT2 ~ truncated(ρ.ΔT2, 0, ΔT2_max)
    if !(0 < ΔT2 < ΔT2_max) Turing.@addlogprob!(-Inf); return nothing end
    T_zero = T_peak + ΔT2
    ΔT3_max = T_max - T_zero
    ΔT3 ~ truncated(ρ.ΔT3, 0, ΔT3_max)
    if !(0 < ΔT3 < ΔT3_max) Turing.@addlogprob!(-Inf); return nothing end
    T_trough = T_zero + ΔT3
    if isnan(T_fixed)
        ΔT4_min = max(T_min - T_trough, 0)
        ΔT4 ~ truncated(ρ.ΔT4, lower=ΔT4_min)
        if ΔT4 ≤ ΔT4_min Turing.@addlogprob!(-Inf); return nothing end
    else ΔT4 = T_fixed - T_trough end

    c1 ~ truncated(ρ.c1, 1, 3)
    if !(1 ≤ c1 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 1, 3)
    if !(1 ≤ c2 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 1, 3)
    if !(1 ≤ c3 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 1, 3)
    if !(1 ≤ c4 ≤ 3) Turing.@addlogprob!(-Inf); return nothing end

    ϵ1_min, ϵ1_max = max(ϵ1_min, 0), max(ϵ1_max, 0)
    ϵ1 ~ truncated(ρ.ϵ1, ϵ1_min, ϵ1_max)
    if !(ϵ1_min < ϵ1 ≤ ϵ1_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ2_min, ϵ2_max = max(ϵ2_min, 0), max(ϵ2_max, 0)
    ϵ2 ~ truncated(ρ.ϵ2, ϵ2_min, ϵ2_max)
    if !(ϵ2_min < ϵ2 ≤ ϵ2_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ3_min, ϵ3_max = max(ϵ3_min, 0), max(ϵ3_max, 0)
    ϵ3 ~ truncated(ρ.ϵ3, ϵ3_min, ϵ3_max)
    if !(ϵ3_min < ϵ3 ≤ ϵ3_max) Turing.@addlogprob!(-Inf); return nothing end
    ϵ4_min, ϵ4_max = max(ϵ4_min, 0), max(ϵ4_max, 0)
    ϵ4 ~ truncated(ρ.ϵ4, ϵ4_min, ϵ4_max)
    if !(ϵ4_min < ϵ4 ≤ ϵ4_max) Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c1=c1-2, c2=c2-2, c3=c3-2, c4=c4-2, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end


#=====================#
#= Utility functions =#
#=====================#

function get_distribution(θ::Union{Array{TimeParam}, Array{DeltaParam}}; kde::Bool=true,
    A_peak::UnionAll=LogNormal, A_trough::UnionAll=LogNormal,
    T_peak::UnionAll=LogNormal, T_zero::UnionAll=LogNormal, T_trough::UnionAll=LogNormal, T::UnionAll=LogNormal,
    ΔT1::UnionAll=LogNormal, ΔT2::UnionAll=LogNormal, ΔT3::UnionAll=LogNormal, ΔT4::UnionAll=LogNormal,
    c1::UnionAll=Categorical, c2::UnionAll=Categorical, c3::UnionAll=Categorical, c4::UnionAll=Categorical,
    ϵ1::UnionAll=LogNormal, ϵ2::UnionAll=LogNormal, ϵ3::UnionAll=LogNormal, ϵ4::UnionAll=LogNormal
)
    Param = eltype(θ)
    prior = []
    data = getindex.(θ, :A_peak); push!(prior, :A_peak => kde ? fit_kde(data) : fit(A_peak, data))
    data = getindex.(θ, :A_trough); push!(prior, :A_trough => kde ? fit_kde(data) : fit(A_trough, data))
    if Param == TimeParam
        data = getindex.(θ, :T_peak); push!(prior, :T_peak => kde ? fit_kde(data) : fit(T_peak, data))
        data = getindex.(θ, :T_zero); push!(prior, :T_zero => kde ? fit_kde(data) : fit(T_zero, data))
        data = getindex.(θ, :T_trough); push!(prior, :T_trough => kde ? fit_kde(data) : fit(T_trough, data))
        data = getindex.(θ, :T); push!(prior, :T => kde ? fit_kde(data) : fit(T, data))
    elseif Param == DeltaParam
        data = getindex.(θ, :ΔT1); push!(prior, :ΔT1 => kde ? fit_kde(data) : fit(ΔT1, data))
        data = getindex.(θ, :ΔT2); push!(prior, :ΔT2 => kde ? fit_kde(data) : fit(ΔT2, data))
        data = getindex.(θ, :ΔT3); push!(prior, :ΔT3 => kde ? fit_kde(data) : fit(ΔT3, data))
        data = getindex.(θ, :ΔT4); push!(prior, :ΔT4 => kde ? fit_kde(data) : fit(ΔT4, data))
    end
    data = [[-1, 0, 1]; getindex.(θ, :c1)] .+ 2; push!(prior, :c1 => fit(c1, data))
    data = [[-1, 0, 1]; getindex.(θ, :c2)] .+ 2; push!(prior, :c2 => fit(c2, data))
    data = [[-1, 0, 1]; getindex.(θ, :c3)] .+ 2; push!(prior, :c3 => fit(c3, data))
    data = [[-1, 0, 1]; getindex.(θ, :c4)] .+ 2; push!(prior, :c4 => fit(c4, data))
    data = getindex.(θ, :ϵ1); push!(prior, :ϵ1 => kde ? fit_kde(data) : fit(ϵ1, data))
    data = getindex.(θ, :ϵ2); push!(prior, :ϵ2 => kde ? fit_kde(data) : fit(ϵ2, data))
    data = getindex.(θ, :ϵ3); push!(prior, :ϵ3 => kde ? fit_kde(data) : fit(ϵ3, data))
    data = getindex.(θ, :ϵ4); push!(prior, :ϵ4 => kde ? fit_kde(data) : fit(ϵ4, data))

    (; prior...)
end

default_prior = (
    A_peak=Normal(0.5, 0.1), A_trough=Normal(0.5, 0.1),
    T_peak=Normal(0.25, 0.05), T_zero=Normal(0.5, 0.1), T_trough=Normal(0.75, 0.15), T=Normal(1, 0.2),
    ΔT1=Normal(0.25, 0.05), ΔT2=Normal(0.25, 0.05), ΔT3=Normal(0.25, 0.05), ΔT4=Normal(0.25, 0.05),
    c1=Categorical([1/exp(1), 1, exp(1)]/sum([1/exp(1), 1, exp(1)])),
    c2=Categorical([1/exp(1), 1, exp(1)]/sum([1/exp(1), 1, exp(1)])),
    c3=Categorical([1/exp(1), 1, exp(1)]/sum([1/exp(1), 1, exp(1)])),
    c4=Categorical([1/exp(1), 1, exp(1)]/sum([1/exp(1), 1, exp(1)])),
    ϵ1=Normal(0.05, 0.01), ϵ2=Normal(0.05, 0.01), ϵ3=Normal(0.05, 0.01), ϵ4=Normal(0.05, 0.01),
    l=Normal(0.1, 0.02)
)

function get_prior(Param::Type;
    A_peak::Distribution=default_prior.A_peak, A_trough::Distribution=default_prior.A_trough,
    T_peak::Distribution=default_prior.T_peak, T_zero::Distribution=default_prior.T_zero, T_trough::Distribution=default_prior.T_trough, T::Distribution=default_prior.T,
    ΔT1::Distribution=default_prior.ΔT1, ΔT2::Distribution=default_prior.ΔT2, ΔT3::Distribution=default_prior.ΔT3, ΔT4::Distribution=default_prior.ΔT4,
    c1::Distribution=default_prior.c1, c2::Distribution=default_prior.c2, c3::Distribution=default_prior.c3, c4::Distribution=default_prior.c4,
    ϵ1::Distribution=default_prior.ϵ1, ϵ2::Distribution=default_prior.ϵ2, ϵ3::Distribution=default_prior.ϵ3, ϵ4::Distribution=default_prior.ϵ4,
    l::Distribution=default_prior.l
)
    if Param == TimeParam TimePrior(A_peak, A_trough, T_peak, T_zero, T_trough, T, c1, c2, c3, c4, ϵ1, ϵ2, ϵ3, ϵ4, l)
    elseif Param == DeltaParam DeltaPrior(A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4, c1, c2, c3, c4, ϵ1, ϵ2, ϵ3, ϵ4, l) end
end

default_proposal = (
    A_peak=0.1, A_trough=0.1,
    T_peak=0.05, T_zero=0.1, T_trough=0.125, T=0.2,
    ΔT1=0.05, ΔT2=0.05, ΔT3=0.05, ΔT4=0.05,
    c1=0.1, c2=0.1, c3=0.1, c4=0.1,
    ϵ1=0.01, ϵ2=0.01, ϵ3=0.01, ϵ4=0.01
)

function get_sampler(
    Param::Type;
    A_peak::Real=NaN, A_trough::Real=NaN,
    T_peak::Real=NaN, T_zero::Real=NaN, T_trough::Real=NaN, T::Real=NaN,
    ΔT1::Real=NaN, ΔT2::Real=NaN, ΔT3::Real=NaN, ΔT4::Real=NaN,
    c1::Real=NaN, c2::Real=NaN, c3::Real=NaN, c4::Real=NaN,
    ϵ1::Real=NaN, ϵ2::Real=NaN, ϵ3::Real=NaN, ϵ4::Real=NaN
)
    sampler = []
    if !isnan(A_peak) push!(sampler, :A_peak => MH(:A_peak => x -> Normal(x, A_peak))) end
    if !isnan(A_trough) push!(sampler, :A_trough => MH(:A_trough => x -> Normal(x, A_trough))) end
    if Param == TimeParam
        if !isnan(T_peak) push!(sampler, :T_peak => MH(:T_peak => x -> Normal(x, T_peak))) end
        if !isnan(T_zero) push!(sampler, :T_zero => MH(:T_zero => x -> Normal(x, T_zero))) end
        if !isnan(T_trough) push!(sampler, :T_trough => MH(:T_trough => x -> Normal(x, T_trough))) end
        if !isnan(T) push!(sampler, :T => MH(:T => x -> Normal(x, T))) end
    elseif Param == DeltaParam
        if !isnan(ΔT1) push!(sampler, :ΔT1 => MH(:ΔT1 => x -> Normal(x, ΔT1))) end
        if !isnan(ΔT2) push!(sampler, :ΔT2 => MH(:ΔT2 => x -> Normal(x, ΔT2))) end
        if !isnan(ΔT3) push!(sampler, :ΔT3 => MH(:ΔT3 => x -> Normal(x, ΔT3))) end
        if !isnan(ΔT4) push!(sampler, :ΔT4 => MH(:ΔT4 => x -> Normal(x, ΔT4))) end
    end
    RandomWalk(x, p) = DiscreteNonParametric(x .+ [-1, 0, 1], [p, 1-2p, p])
    if !isnan(c1) push!(sampler, :c1 => MH(:c1 => x -> RandomWalk(x, c1))) end
    if !isnan(c2) push!(sampler, :c2 => MH(:c2 => x -> RandomWalk(x, c2))) end
    if !isnan(c3) push!(sampler, :c3 => MH(:c3 => x -> RandomWalk(x, c3))) end
    if !isnan(c4) push!(sampler, :c4 => MH(:c4 => x -> RandomWalk(x, c4))) end
    if !isnan(ϵ1) push!(sampler, :ϵ1 => MH(:ϵ1 => x -> Normal(x, ϵ1))) end
    if !isnan(ϵ2) push!(sampler, :ϵ2 => MH(:ϵ2 => x -> Normal(x, ϵ2))) end
    if !isnan(ϵ3) push!(sampler, :ϵ3 => MH(:ϵ3 => x -> Normal(x, ϵ3))) end
    if !isnan(ϵ4) push!(sampler, :ϵ4 => MH(:ϵ4 => x -> Normal(x, ϵ4))) end

    Gibbs(sampler...)
end


#======================#
#= Sampling functions =#
#======================#

function sample_past(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    T::Real;
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6,
    fix_T::Bool=true,
    Param::Type=TimeParam,
    prior::NamedTuple=default_prior,
    proposal::NamedTuple=default_proposal,
    n_samples::Int=1_000,
    n_chains::Int=1,
    kwargs...
)
    # checks
    n = length(t)
    @assert length(r) == n

    # preprocess data
    proc = descale(r)
    Δr = proc.Δr

    # get prior
    ρ = get_prior(Param; (; default_prior..., prior...)...)

    # sample MCMC chain
    model = rate_mean(
        t/T, proc.r, ρ, EpiRates.ϵ_smooth(ϵ_smooth/Δr, n),
        T_min=fix_T ? 0 : 1, T_fixed=fix_T ? 1 : NaN
    )
    proposal = (; default_proposal..., proposal...)
    proposal = (; proposal..., T=fix_T ? NaN : proposal.T, ΔT4=fix_T ? NaN : proposal.ΔT4)
    sampler = get_sampler(Param; proposal...)
    chain = begin n_chains > 1 ?
        sample(model, sampler, MCMCThreads(), n_samples, n_chains; kwargs...) :
        sample(model, sampler, n_samples; kwargs...)
    end

    # undo preprocessing
    θ_samp = rescale.(returned(model, chain), Δr, T)
    θ̂ = median(θ_samp)

    # output results
    (point=θ̂, samples=θ_samp)
end

function sample_current(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    θ_past::Vector{<:Array{<:Union{TimeParam, DeltaParam}}};
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6,
    w::Vector{<:Real}=ones(Int, length(θ_past)),
    Param::Type=TimeParam,
    kde::Bool=false,
    proposal::NamedTuple=default_proposal,
    n_samples::Int=1_000,
    n_chains::Int=1,
    kwargs...
)
    # checks
    n = length(t)
    @assert length(r) == n
    @assert length(θ_past) == length(w)
    @assert all(length.(θ_past) .≥ 200)

    # preprocess data
    M = round.(Int, w/sum(w)*200)
    θ = Param.(vcat([θ[randperm(length(θ))][1:m] for (θ, m) ∈ zip(θ_past, M)]...))
    θ̄ = mean(TimeParam.(θ))
    Δr = θ̄.A_peak + θ̄.A_trough
    T = θ̄.T
    θ = descale.(θ, Δr, T)

    # get priors
    prior = get_distribution(θ, kde=kde)
    ρ = get_prior(Param; prior...)

    # sample MCMC chain
    θ̄ = mean(θ)
    s_θ = std(θ)
    model = rate_mean(
        t/T, r/Δr, ρ, EpiRates.ϵ_smooth(ϵ_smooth/Δr, n), T_min=t[end]/T,
        ϵ1_min=θ̄.ϵ1 - s_θ.ϵ1, ϵ2_min=θ̄.ϵ2 - s_θ.ϵ2, ϵ3_min=θ̄.ϵ3 - s_θ.ϵ3, ϵ4_min=θ̄.ϵ4 - s_θ.ϵ4,
        ϵ1_max=θ̄.ϵ1 + s_θ.ϵ1, ϵ2_max=θ̄.ϵ2 + s_θ.ϵ2, ϵ3_max=θ̄.ϵ3 + s_θ.ϵ3, ϵ4_max=θ̄.ϵ4 + s_θ.ϵ4
    )
    sampler = get_sampler(Param; (; default_proposal..., proposal...)...)
    chain = begin n_chains > 1 ?
        sample(model, sampler, MCMCThreads(), n_samples, n_chains; kwargs...) :
        sample(model, sampler, n_samples; kwargs...)
    end

    # undo preprocessing
    θ_samp = rescale.(returned(model, chain), Δr, T)
    θ̂ = median(θ_samp)

    # output results
    (prior=ρ, point=θ̂, samples=θ_samp)
end
