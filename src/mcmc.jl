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
    c1::Distribution=Uniform(-1, 1)
    c2::Distribution=Uniform(-1, 1)
    c3::Distribution=Uniform(-1, 1)
    c4::Distribution=Uniform(-1, 1)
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
    c1::Distribution=Uniform(-1, 1)
    c2::Distribution=Uniform(-1, 1)
    c3::Distribution=Uniform(-1, 1)
    c4::Distribution=Uniform(-1, 1)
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
    r::Vector{<:Real},
    t::AbstractVector{<:Real},
    ρ::TimePrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=0;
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
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c=1, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end

@model function rate_mean(
    r::Vector{<:Real},
    t::AbstractVector{<:Real},
    ρ::DeltaPrior,
    ϵ_smooth::Union{Vector{<:Real}, Real}=0;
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
    ϵ1 ~ truncated(ρ.ϵ1, lower=ϵ1_min)
    if ϵ1 ≤ ϵ1_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ2 ~ truncated(ρ.ϵ2, lower=ϵ2_min)
    if ϵ2 ≤ ϵ2_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ3 ~ truncated(ρ.ϵ3, lower=ϵ3_min)
    if ϵ3 ≤ ϵ3_min Turing.@addlogprob!(-Inf); return nothing end
    ϵ4 ~ truncated(ρ.ϵ4, lower=ϵ4_min)
    if ϵ4 ≤ ϵ4_min Turing.@addlogprob!(-Inf); return nothing end

    # model
    θ = DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c=1, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4
    )

    # likelihood
    r ~ MvNormal(r̂(t, θ), sqrt.(ϵ_model(t, θ).^2 .+ ϵ_smooth.^2))

    return θ
end

function get_prior(Param::Type)
    if Param == TimeParam TimePrior()
    elseif Param == DeltaParam DeltaPrior() end
end

function get_sampler(
    Param::Type;
    A_peak::Real=0.05, A_trough::Real=0.05,
    T_peak::Real=0.025, T_zero::Real=0.05, T_trough::Real=0.075, T::Real=0.1,
    ΔT1::Real=0.025, ΔT2::Real=0.025, ΔT3::Real=0.025, ΔT4::Real=0.025,
    ϵ1::Real=0.005, ϵ2::Real=0.005, ϵ3::Real=0.005, ϵ4::Real=0.005
    # ignore_A_peak::Bool=false, ignore_A_trough::Bool=false,
    # ignore_T_peak::Bool=false, ignore_T_zero::Bool=false, ignore_T_trough::Bool=false, ignore_T::Bool=false,
    # ignore_ΔT1::Bool=false, ignore_ΔT2::Bool=false, ignore_ΔT3::Bool=false, ignore_ΔT4::Bool=false,
    # ignore_ϵ1::Bool=false, ignore_ϵ2::Bool=false, ignore_ϵ3::Bool=false, ignore_ϵ4::Bool=false
)
    if Param == TimeParam
        Gibbs(
            :A_peak => MH(:A_peak => x -> Normal(x, A_peak)),
            :A_trough => MH(:A_trough => x -> Normal(x, A_trough)),
            :T_peak => MH(:T_peak => x -> Normal(x, T_peak)),
            :T_zero => MH(:T_zero => x -> Normal(x, T_zero)),
            :T_trough => MH(:T_trough => x -> Normal(x, T_trough)),
            :T => MH(:T => x -> Normal(x, T)),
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
            :ϵ1 => MH(:ϵ1 => x -> Normal(x, ϵ1)),
            :ϵ2 => MH(:ϵ2 => x -> Normal(x, ϵ2)),
            :ϵ3 => MH(:ϵ3 => x -> Normal(x, ϵ3)),
            :ϵ4 => MH(:ϵ4 => x -> Normal(x, ϵ4))
        )
    end
end
