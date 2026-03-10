#=========================#
#= Parameter definitions =#
#=========================#

@with_kw struct TimeParam
    A_peak::Real; @assert A_peak > 0
    A_trough::Real; @assert A_trough > 0
    T_peak::Real
    T_zero::Real
    T_trough::Real
    T::Real
    @assert 0 < T_peak < T_zero < T_trough < T
    c1::Int=1; @assert c1 ∈ [-1, 0, 1]
    c2::Int=1; @assert c2 ∈ [-1, 0, 1]
    c3::Int=1; @assert c3 ∈ [-1, 0, 1]
    c4::Int=1; @assert c4 ∈ [-1, 0, 1]
    ϵ1::Real=0; @assert ϵ1 ≥ 0
    ϵ2::Real=0; @assert ϵ2 ≥ 0
    ϵ3::Real=0; @assert ϵ3 ≥ 0
    ϵ4::Real=0; @assert ϵ4 ≥ 0
    l::Real=0; @assert l ≥ 0
end

@with_kw struct DeltaParam
    A_peak::Real; @assert A_peak > 0
    A_trough::Real; @assert A_trough > 0
    ΔT1::Real; @assert ΔT1 > 0
    ΔT2::Real; @assert ΔT2 > 0
    ΔT3::Real; @assert ΔT3 > 0
    ΔT4::Real; @assert ΔT4 > 0
    c1::Int=1; @assert c1 ∈ [-1, 0, 1]
    c2::Int=1; @assert c2 ∈ [-1, 0, 1]
    c3::Int=1; @assert c3 ∈ [-1, 0, 1]
    c4::Int=1; @assert c4 ∈ [-1, 0, 1]
    ϵ1::Real=0; @assert ϵ1 ≥ 0
    ϵ2::Real=0; @assert ϵ2 ≥ 0
    ϵ3::Real=0; @assert ϵ3 ≥ 0
    ϵ4::Real=0; @assert ϵ4 ≥ 0
    l::Real=0; @assert l ≥ 0
end


#===============#
#= Conversions =#
#===============#

TimeParam(A_peak, A_trough, T_peak, T_zero, T_trough, T; c::Union{Int, Nothing}=nothing, ϵ::Union{Real, Nothing}=nothing, kwargs...) = begin
    if !isnothing(c) kwargs = (kwargs..., c1=c, c2=c, c3=c, c4=c) end
    if !isnothing(ϵ) kwargs = (kwargs..., ϵ1=ϵ, ϵ2=ϵ, ϵ3=ϵ, ϵ4=ϵ) end
    TimeParam(A_peak=A_peak, A_trough=A_trough, T_peak=T_peak, T_zero=T_zero, T_trough=T_trough, T=T; kwargs...)
end
TimeParam(θ::DeltaParam) = begin
    @unpack_DeltaParam θ

    # Conversions
    T_peak = ΔT1
    T_zero = T_peak + ΔT2
    T_trough = T_zero + ΔT3
    T = T_trough + ΔT4

    TimeParam(
        A_peak, A_trough, T_peak, T_zero, T_trough, T,
        c1=c1, c2=c2, c3=c3, c4=c4, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4, l=l
    )
end
TimeParam(θ::NamedTuple) = TimeParam(θ...)
TimeParam(θ::Vector) = TimeParam((; (fieldnames(TimeParam) .=> θ)...))

DeltaParam(A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4; c::Union{Int, Nothing}=nothing, ϵ::Union{Real, Nothing}=nothing, kwargs...) = begin
    if !isnothing(c) kwargs = (kwargs..., c1=c, c2=c, c3=c, c4=c) end
    if !isnothing(ϵ) kwargs = (kwargs..., ϵ1=ϵ, ϵ2=ϵ, ϵ3=ϵ, ϵ4=ϵ) end
    DeltaParam(A_peak=A_peak, A_trough=A_trough, ΔT1=ΔT1, ΔT2=ΔT2, ΔT3=ΔT3, ΔT4=ΔT4; kwargs...)
end
DeltaParam(θ::TimeParam) = begin
    @unpack_TimeParam θ

    # Conversions
    ΔT1 = T_peak
    ΔT2 = T_zero - T_peak
    ΔT3 = T_trough - T_zero
    ΔT4 = T - T_trough

    DeltaParam(
        A_peak, A_trough, ΔT1, ΔT2, ΔT3, ΔT4,
        c1=c1, c2=c2, c3=c3, c4=c4, ϵ1=ϵ1, ϵ2=ϵ2, ϵ3=ϵ3, ϵ4=ϵ4, l=l
    )
end
DeltaParam(θ::NamedTuple) = DeltaParam(θ...)
DeltaParam(θ::Vector) = DeltaParam((; (fieldnames(DeltaParam) .=> θ)...))


#=========================#
#= Convenience functions =#
#=========================#

Base.keys(x::Union{TimeParam, DeltaParam}) = fieldnames(typeof(x))
Base.values(x::Union{TimeParam, DeltaParam}) = getfield.(Ref(x), fieldnames(typeof(x)))
Base.Vector(x::Union{TimeParam, DeltaParam}) = collect(values(x))
Base.NamedTuple(x::Union{TimeParam, DeltaParam}) = (; (keys(x) .=> values(x))...)
Base.getindex(x::Union{TimeParam, DeltaParam}, i::Int) = Vector(x)[i]
Base.getindex(x::Union{TimeParam, DeltaParam}, i::Symbol) = NamedTuple(x)[i]
Base.length(x::Union{TimeParam, DeltaParam}) = length(keys(x))
Base.iterate(x::Union{TimeParam, DeltaParam}) = (keys(x)[1] => x[1], 2)
Base.iterate(x::Union{TimeParam, DeltaParam}, i::Int) = i > length(x) ? nothing : (keys(x)[i] => x[i], i+1)
