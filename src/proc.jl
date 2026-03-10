#=========================#
#= Min-max normalisation =#
#=========================#

rescale(θ::TimeParam, Δr, T) = begin
    TimeParam((θ...,
        A_peak=θ.A_peak*Δr, A_trough=θ.A_trough*Δr, ϵ1=θ.ϵ1*Δr, ϵ2=θ.ϵ2*Δr, ϵ3=θ.ϵ3*Δr, ϵ4=θ.ϵ4*Δr,
        T_peak=θ.T_peak*T, T_zero=θ.T_zero*T, T_trough=θ.T_trough*T, T=θ.T*T, l=θ.l*T)
    )
end
rescale(θ::DeltaParam, Δr, T) = begin
    DeltaParam((θ...,
        A_peak=θ.A_peak*Δr, A_trough=θ.A_trough*Δr, ϵ1=θ.ϵ1*Δr, ϵ2=θ.ϵ2*Δr, ϵ3=θ.ϵ3*Δr, ϵ4=θ.ϵ4*Δr,
        ΔT1=θ.ΔT1*T, ΔT2=θ.ΔT2*T, ΔT3=θ.ΔT3*T, ΔT4=θ.ΔT4*T, l=θ.l*T)
    )
end

function descale(r::Vector{<:Real})
    r_min, r_max = extrema(r)
    @assert r_max > 0 && r_min < 0
    Δr = r_max - r_min
    (r=r / Δr, Δr=Δr)
end
descale(θ::Union{TimeParam, DeltaParam}, Δr, T) = rescale(θ, 1/Δr, 1/T)
