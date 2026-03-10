#=================#
#= Turing models =#
#=================#

@model function legacy(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    ρ::TimePrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0, T_fixed::Real=NaN,
    ϵ_model_min::Real=0, ϵ_model_max::Real=Inf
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

    ϵ_model_min, ϵ_model_max = max(ϵ_model_min, 0), max(ϵ_model_max, 0)
    ϵ1 ~ truncated(ρ.ϵ1, ϵ_model_min, ϵ_model_max)
    if !(ϵ_model_min < ϵ1 ≤ ϵ_model_max) Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c=1, ϵ=ϵ1
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end

@model function legacy(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    ρ::DeltaPrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0, T_fixed::Real=NaN,
    ϵ_model_min::Real=0, ϵ_model_max::Real=Inf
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

    ϵ_model_min, ϵ_model_max = max(ϵ_model_min, 0), max(ϵ_model_max, 0)
    ϵ1 ~ truncated(ρ.ϵ1, ϵ_model_min, ϵ_model_max)
    if !(ϵ_model_min < ϵ1 ≤ ϵ_model_max) Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c=1, ϵ=ϵ1
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end


#======================#
#= Sampling functions =#
#======================#

function legacy_past(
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
    model = legacy(
        t/T, proc.r, ρ, EpiRates.ϵ_smooth(ϵ_smooth/Δr, n),
        T_min=fix_T ? 0 : 1, T_fixed=fix_T ? 1 : NaN
    )
    proposal = (; default_proposal..., proposal...)
    proposal = (; proposal..., T=fix_T ? NaN : proposal.T, ΔT4=fix_T ? NaN : proposal.ΔT4,
        c1=NaN, c2=NaN, c3=NaN, c4=NaN, ϵ2=NaN, ϵ3=NaN, ϵ4=NaN
    )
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

function legacy_current(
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
    model = legacy(
        t/T, r/Δr, ρ, EpiRates.ϵ_smooth(ϵ_smooth/Δr, n), T_min=t[end]/T,
        ϵ_model_min=θ̄.ϵ1 - s_θ.ϵ1, ϵ_model_max=θ̄.ϵ1 + s_θ.ϵ1
    )
    sampler = get_sampler(Param; (; default_proposal..., proposal...,
        c1=NaN, c2=NaN, c3=NaN, c4=NaN, ϵ2=NaN, ϵ3=NaN, ϵ4=NaN
    )...)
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
