#===============#
#= Prior types =#
#===============#

@with_kw struct TimePrior
    A_peak::Distribution=Normal(0.5, 0.1)
    A_trough::Distribution=Normal(0.5, 0.1)
    T_peak::Distribution=Normal(0.25, 0.05)
    T_zero::Distribution=Normal(0.5, 0.1)
    T_trough::Distribution=Normal(0.75, 0.15)
    T::Distribution=Normal(1, 0.2)
    c1::Distribution=Beta(2, 1)
    c2::Distribution=Beta(2, 1)
    c3::Distribution=Beta(2, 1)
    c4::Distribution=Beta(2, 1)
    ϵ1::Distribution=Normal(0.05, 0.01)
    ϵ2::Distribution=Normal(0.05, 0.01)
    ϵ3::Distribution=Normal(0.05, 0.01)
    ϵ4::Distribution=Normal(0.05, 0.01)
    l::Distribution=Normal(0.1, 0.02)
end

@with_kw struct DeltaPrior
    A_peak::Distribution=Normal(0.5, 0.1)
    A_trough::Distribution=Normal(0.5, 0.1)
    ΔT1::Distribution=Normal(0.25, 0.05)
    ΔT2::Distribution=Normal(0.25, 0.05)
    ΔT3::Distribution=Normal(0.25, 0.05)
    ΔT4::Distribution=Normal(0.25, 0.05)
    c1::Distribution=Beta(2, 1)
    c2::Distribution=Beta(2, 1)
    c3::Distribution=Beta(2, 1)
    c4::Distribution=Beta(2, 1)
    ϵ1::Distribution=Normal(0.05, 0.01)
    ϵ2::Distribution=Normal(0.05, 0.01)
    ϵ3::Distribution=Normal(0.05, 0.01)
    ϵ4::Distribution=Normal(0.05, 0.01)
    l::Distribution=Normal(0.1, 0.02)
end


#=================#
#= Turing models =#
#=================#

@model function rate_mean(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    ρ::TimePrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0,
    ϵ1_min::Real=0,
    ϵ2_min::Real=0,
    ϵ3_min::Real=0,
    ϵ4_min::Real=0
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_peak ~ truncated(ρ.T_peak, lower=0)
    if T_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_zero ~ truncated(ρ.T_zero, lower=T_peak)
    if T_zero ≤ T_peak Turing.@addlogprob!(-Inf); return nothing end
    T_trough ~ truncated(ρ.T_trough, lower=T_zero)
    if T_trough ≤ T_zero Turing.@addlogprob!(-Inf); return nothing end
    T ~ truncated(ρ.T, lower=max(T_trough, T_min))
    if T < max(T_trough, T_min) Turing.@addlogprob!(-Inf); return nothing end
    c1 ~ truncated(ρ.c1, 0, 1)
    if !(0 < c1 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 0, 1)
    if !(0 < c2 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 0, 1)
    if !(0 < c3 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 0, 1)
    if !(0 < c4 < 1) Turing.@addlogprob!(-Inf); return nothing end
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    c1′ = round(Int, 3*c1 - 1.5)
    c2′ = round(Int, 3*c2 - 1.5)
    c3′ = round(Int, 3*c3 - 1.5)
    c4′ = round(Int, 3*c4 - 1.5)
    θ = TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c1=c1′, c2=c2′, c3=c3′, c4=c4′, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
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
    T_min::Real=0,
    ϵ1_min::Real=0,
    ϵ2_min::Real=0,
    ϵ3_min::Real=0,
    ϵ4_min::Real=0
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT1 ~ truncated(ρ.ΔT1, lower=0)
    if ΔT1 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT2 ~ truncated(ρ.ΔT2, lower=0)
    if ΔT2 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT3 ~ truncated(ρ.ΔT3, lower=0)
    if ΔT3 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_trough = ΔT1 + ΔT2 + ΔT3
    ΔT4_min = max(T_min - T_trough, 0)
    ΔT4 ~ truncated(ρ.ΔT4, lower=ΔT4_min)
    if ΔT4 ≤ ΔT4_min Turing.@addlogprob!(-Inf); return nothing end
    c1 ~ truncated(ρ.c1, 0, 1)
    if !(0 ≤ c1 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 0, 1)
    if !(0 ≤ c2 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 0, 1)
    if !(0 ≤ c3 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 0, 1)
    if !(0 ≤ c4 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    c1′ = round(Int, 3*c1 - 1.5)
    c2′ = round(Int, 3*c2 - 1.5)
    c3′ = round(Int, 3*c3 - 1.5)
    c4′ = round(Int, 3*c4 - 1.5)
    θ = DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c1=c1′, c2=c2′, c3=c3′, c4=c4′, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end

@model function rate_mean(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    logx::Vector{<:Real},
    ρ::TimePrior,
    ϵ_r::Union{Vector{<:Real}, Real}=1e-6,
    ϵ_logx::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0,
    ϵ1_min::Real=0,
    ϵ2_min::Real=0,
    ϵ3_min::Real=0,
    ϵ4_min::Real=0
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_peak ~ truncated(ρ.T_peak, lower=0)
    if T_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_zero ~ truncated(ρ.T_zero, lower=T_peak)
    if T_zero ≤ T_peak Turing.@addlogprob!(-Inf); return nothing end
    T_trough ~ truncated(ρ.T_trough, lower=T_zero)
    if T_trough ≤ T_zero Turing.@addlogprob!(-Inf); return nothing end
    T ~ truncated(ρ.T, lower=max(T_trough, T_min))
    if T < max(T_trough, T_min) Turing.@addlogprob!(-Inf); return nothing end
    c1 ~ truncated(ρ.c1, 0, 1)
    if !(0 < c1 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 0, 1)
    if !(0 < c2 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 0, 1)
    if !(0 < c3 < 1) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 0, 1)
    if !(0 < c4 < 1) Turing.@addlogprob!(-Inf); return nothing end
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    c1′ = round(Int, 3*c1 - 1.5)
    c2′ = round(Int, 3*c2 - 1.5)
    c3′ = round(Int, 3*c3 - 1.5)
    c4′ = round(Int, 3*c4 - 1.5)
    θ = TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c1=c1′, c2=c2′, c3=c3′, c4=c4′, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_r.^2))
    logx ~ MvNormal(R̂(t, θ), sqrt.(1e-6 .+ ϵ_logx.^2))

    return θ
end

@model function rate_mean(
    t::AbstractVector{<:Real},
    r::Vector{<:Real},
    logx::Vector{<:Real},
    ρ::DeltaPrior,
    ϵ_r::Union{Vector{<:Real}, Real}=1e-6,
    ϵ_logx::Union{Vector{<:Real}, Real}=1e-6;
    T_min::Real=0,
    ϵ1_min::Real=0,
    ϵ2_min::Real=0,
    ϵ3_min::Real=0,
    ϵ4_min::Real=0
)
    # priors
    A_peak ~ truncated(ρ.A_peak, lower=0)
    if A_peak ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    A_trough ~ truncated(ρ.A_trough, lower=0)
    if A_trough ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT1 ~ truncated(ρ.ΔT1, lower=0)
    if ΔT1 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT2 ~ truncated(ρ.ΔT2, lower=0)
    if ΔT2 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    ΔT3 ~ truncated(ρ.ΔT3, lower=0)
    if ΔT3 ≤ 0 Turing.@addlogprob!(-Inf); return nothing end
    T_trough = ΔT1 + ΔT2 + ΔT3
    ΔT4_min = max(T_min - T_trough, 0)
    ΔT4 ~ truncated(ρ.ΔT4, lower=ΔT4_min)
    if ΔT4 ≤ ΔT4_min Turing.@addlogprob!(-Inf); return nothing end
    c1 ~ truncated(ρ.c1, 0, 1)
    if !(0 ≤ c1 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c2 ~ truncated(ρ.c2, 0, 1)
    if !(0 ≤ c2 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c3 ~ truncated(ρ.c3, 0, 1)
    if !(0 ≤ c3 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    c4 ~ truncated(ρ.c4, 0, 1)
    if !(0 ≤ c4 ≤ 1) Turing.@addlogprob!(-Inf); return nothing end
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    c1′ = round(Int, 3*c1 - 1.5)
    c2′ = round(Int, 3*c2 - 1.5)
    c3′ = round(Int, 3*c3 - 1.5)
    c4′ = round(Int, 3*c4 - 1.5)
    θ = DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c1=c1′, c2=c2′, c3=c3′, c4=c4′, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_r.^2))
    logx ~ MvNormal(R̂(t, θ), sqrt.(1e-6 .+ ϵ_logx.^2))

    return θ
end

function get_prior(Param::Type; kwargs...)
    if Param == TimeParam TimePrior(; kwargs...)
    elseif Param == DeltaParam DeltaPrior(; kwargs...) end
end

function get_sampler(
    Param::Type;
    A_peak::Real=0.1, A_trough::Real=0.1,
    T_peak::Real=0.05, T_zero::Real=0.1, T_trough::Real=0.125, T::Real=0.2,
    ΔT1::Real=0.05, ΔT2::Real=0.05, ΔT3::Real=0.05, ΔT4::Real=0.05,
    c1::Real=0.1, c2::Real=0.1, c3::Real=0.1, c4::Real=0.1,
    ϵ1::Real=0.01, ϵ2::Real=0.01, ϵ3::Real=0.01, ϵ4::Real=0.01
)
    if Param == TimeParam
        Gibbs(
            :A_peak => MH(:A_peak => x -> Normal(x, A_peak)),
            :A_trough => MH(:A_trough => x -> Normal(x, A_trough)),
            :T_peak => MH(:T_peak => x -> Normal(x, T_peak)),
            :T_zero => MH(:T_zero => x -> Normal(x, T_zero)),
            :T_trough => MH(:T_trough => x -> Normal(x, T_trough)),
            :T => MH(:T => x -> Normal(x, T)),
            :c1 => MH(:c1 => x -> Normal(x, c1)),
            :c2 => MH(:c2 => x -> Normal(x, c2)),
            :c3 => MH(:c3 => x -> Normal(x, c3)),
            :c4 => MH(:c4 => x -> Normal(x, c4)),
            :ϵ1 => MH(:ϵ1 => x -> Normal(x, ϵ1)),
            :ϵ2 => MH(:ϵ2 => x -> Normal(x, ϵ2)),
            :ϵ3 => MH(:ϵ3 => x -> Normal(x, ϵ3)),
            :ϵ4 => MH(:ϵ4 => x -> Normal(x, ϵ4))
        )
    elseif Param == DeltaParam
        Gibbs(
            :A_peak => MH(:A_peak => x -> Normal(x, A_peak)),
            :A_trough => MH(:A_trough => x -> Normal(x, A_trough)),
            :ΔT1 => MH(:ΔT1 => x -> Normal(x, ΔT1)),
            :ΔT2 => MH(:ΔT2 => x -> Normal(x, ΔT2)),
            :ΔT3 => MH(:ΔT3 => x -> Normal(x, ΔT3)),
            :ΔT4 => MH(:ΔT4 => x -> Normal(x, ΔT4)),
            :c1 => MH(:c1 => x -> Normal(x, c1)),
            :c2 => MH(:c2 => x -> Normal(x, c2)),
            :c3 => MH(:c3 => x -> Normal(x, c3)),
            :c4 => MH(:c4 => x -> Normal(x, c4)),
            :ϵ1 => MH(:ϵ1 => x -> Normal(x, ϵ1)),
            :ϵ2 => MH(:ϵ2 => x -> Normal(x, ϵ2)),
            :ϵ3 => MH(:ϵ3 => x -> Normal(x, ϵ3)),
            :ϵ4 => MH(:ϵ4 => x -> Normal(x, ϵ4))
        )
    end
end
