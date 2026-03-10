#===================#
#= Smoothing error =#
#===================#

ϵ_smooth(ϵ::Vector{<:Real}, n::Int) = n ≤ length(ϵ) ? ϵ[end-(n-1):end] : [fill(ϵ[1], n-length(ϵ)); ϵ]
ϵ_smooth(ϵ::Real, n::Int) = ϵ_smooth([ϵ], n)


#===================#
#= Modelling error =#
#===================#

function ϵ_model(t::Real, θ::TimeParam)
    @unpack_TimeParam θ
    t = mod(t, θ.T)
    0 ≤ t < T_peak ? ϵ1 : T_peak ≤ t < T_zero ? ϵ2 : T_zero ≤ t < T_trough ? ϵ3 : ϵ4
end
ϵ_model(t::Real, θ::DeltaParam) = ϵ_model(t, TimeParam(θ))
ϵ_model(t::AbstractArray{<:Real}, θ::Union{TimeParam, DeltaParam}) = ϵ_model.(t, Ref(θ))


#====================#
#= Growth rate mean =#
#====================#

function r̂1(t::Real, θ::TimeParam)
    # phase I
    @unpack_TimeParam θ

    A_peak*(
        c1 > 0 ? sin(π/2*t/T_peak) :    # convex
        c1 < 0 ? 1 - cos(π/2*t/T_peak) :    # concave
        t/T_peak    # linear
    ) * (t ≤ T_peak)
end
function r̂2(t::Real, θ::TimeParam)
    # phase II
    @unpack_TimeParam θ

    A_peak*(
        c2 > 0 ? cos(π/2*(t - T_peak)/(T_zero - T_peak)) :    # convex
        c2 < 0 ? 1 - sin(π/2*(t - T_peak)/(T_zero - T_peak)) :    # concave
        1 - (t - T_peak)/(T_zero - T_peak)    # linear
    ) * (T_peak < t ≤ T_zero)
end
function r̂3(t::Real, θ::TimeParam)
    # phase III
    @unpack_TimeParam θ

    A_trough*(
        c3 > 0 ? -sin(π/2*(t - T_zero)/(T_trough - T_zero)) :    # convex
        c3 < 0 ? cos(π/2*(t - T_zero)/(T_trough - T_zero)) - 1 :    # concave
        (T_zero - t)/(T_trough - T_zero)    # linear
    ) * (T_zero < t ≤ T_trough)
end
function r̂4(t::Real, θ::TimeParam)
    # phase IV
    @unpack_TimeParam θ

    A_trough*(
        c4 > 0 ? -cos(π/2*(t - T_trough)/(T - T_trough)) :    # convex
        c4 < 0 ? sin(π/2*(t - T_trough)/(T - T_trough)) - 1 :    # concave
        (t - T_trough)/(T - T_trough) - 1    # linear
    ) * (t > T_trough)
end

function r̂(t::Real, θ::TimeParam)
    t = mod(t, θ.T)
    r̂1(t, θ) + r̂2(t, θ) + r̂3(t, θ) + r̂4(t, θ)
end
r̂(t::Real, θ::DeltaParam) = r̂(t, TimeParam(θ))
r̂(t::AbstractArray{<:Real}, θ::Union{TimeParam, DeltaParam}) = r̂.(t, Ref(θ))
r̂(θ::TimeParam; t0::Real=0, dt::Real=1) = begin
    t = max(t0, 0):abs(dt):θ.T
    r = r̂(t, θ)
    ϵ = ϵ_model(t, θ)
    (x=t, y=r, kwargs=(ribbon=ϵ,))
end
r̂(θ::DeltaParam; t0::Real=0, dt::Real=1) = r̂(TimeParam(θ), t0=t0, dt=dt)


#=========================#
#= Logged incidence mean =#
#=========================#

function R̂1(t::Real, θ::TimeParam, n::Int)
    # area under phase I
    @unpack_TimeParam θ

    A_peak*((
        c1 > 0 ? 2/π*T_peak*(t < T_peak ? 1 - cos(π/2*t/T_peak) : 1) :    # convex
        c1 < 0 ? t < T_peak ? t - 2/π*T_peak*sin(π/2*t/T_peak) : T_peak*(1 - 2/π) :    # concave
        t < T_peak ? t^2/T_peak/2 : T_peak/2) +    # linear
        n*(c1 > 0 ? 2/π*T_peak : c1 < 0 ? T_peak*(1 - 2/π) : T_peak/2)
    )
end
function R̂2(t::Real, θ::TimeParam, n::Int)
    # area under phase II
    @unpack_TimeParam θ
    ΔT2 = T_zero - T_peak

    A_peak*((t ≥ T_peak ?
        c2 > 0 ? 2/π*ΔT2*(t < T_zero ? sin(π/2*(t - T_peak)/ΔT2) : 1) :    # convex
        c2 < 0 ? t < T_zero ? (t - T_peak) + 2/π*ΔT2*(cos(π/2*(t - T_peak)/ΔT2) - 1) : ΔT2*(1 - 2/π) :    # concave
        t < T_zero ? t - (t - T_peak)^2/ΔT2/2 - T_peak : ΔT2/2 : 0) +    #linear
        n*(c2 > 0 ? 2/π*ΔT2 : c2 < 0 ? ΔT2*(1 - 2/π) : ΔT2/2)
    )
end
function R̂3(t::Real, θ::TimeParam, n::Int)
    # area under phase III
    @unpack_TimeParam θ
    ΔT3 = T_trough - T_zero

    A_trough*((t ≥ T_zero ?
        c3 > 0 ? 2/π*ΔT3*(t < T_trough ? 1 - cos(π/2*(t - T_zero)/ΔT3) : 1) :    # convex
        c3 < 0 ? t < T_trough ? (t - T_zero) - 2/π*ΔT3*sin(π/2*(t - T_zero)/ΔT3) : ΔT3*(1 - 2/π) :    # concave
        t < T_trough ? (t - T_zero)^2/ΔT3/2 : ΔT3/2 : 0) +    # linear
        n*(c3 > 0 ? 2/π*ΔT3 : c3 < 0 ? ΔT3*(1 - 2/π) : ΔT3/2)
    )
end
function R̂4(t::Real, θ::TimeParam, n::Int)
    # area under phase IV
    @unpack_TimeParam θ
    ΔT4 = T - T_trough

    A_trough*((t ≥ T_trough ?
        c4 > 0 ? 2/π*ΔT4*sin(π/2*(t - T_trough)/ΔT4) :    # convex
        c4 < 0 ? (t - T_trough) - 2/π*ΔT4*(1 - cos(π/2*(t - T_trough)/ΔT4)) :    #concave
        t - (t - T_trough)^2/ΔT4/2 - T_trough : 0) +    # linear
        n*(c4 > 0 ? 2/π*ΔT4 : c4 < 0 ? ΔT4*(1 - 2/π) : ΔT4/2)
    )
end

function R̂(t::Real, θ::TimeParam)
    n = floor(Int, t/θ.T)
    t = mod(t, θ.T)
    R̂1(t, θ, n) + R̂2(t, θ, n) - R̂3(t, θ, n) - R̂4(t, θ, n)
end
R̂(t::Real, θ::DeltaParam) = R̂(t, TimeParam(θ))
R̂(t::AbstractArray{<:Real}, θ::Union{TimeParam, DeltaParam}) = R̂.(t, Ref(θ))
R̂(t::Union{Real, AbstractArray{<:Real}}, θ::Union{TimeParam, DeltaParam}, R0::Real=0; t0::Real=0) = begin
    R̂(t, θ) .- R̂(t0, θ) .+ R0
end
R̂(θ::TimeParam, R0::Real=0; t0::Real=0, dt::Real=1) = begin
    t = max(t0, 0):abs(dt):θ.T
    R = R̂(t, θ, R0; t0=t0)
    (x=t, y=R)
end
R̂(θ::DeltaParam, R0::Real=0; t0::Real=0, dt::Real=1) = R̂(TimeParam(θ), R0; t0=t0, dt=dt)


#==================#
#= Incidence mean =#
#==================#

x̂(t::Union{Real, AbstractArray{<:Real}}, θ::Union{TimeParam, DeltaParam}, x0::Real=1; t0::Real=0) = begin
    exp.(R̂(t, θ, log(x0); t0=t0))
end
x̂(θ::TimeParam, x0::Real=1; t0::Real=0, dt::Real=1) = begin
    t = max(t0, 0):abs(dt):θ.T
    x = x̂(t, θ, x0; t0=t0)
    (x=t, y=x)
end
x̂(θ::DeltaParam, x0::Real=1; t0::Real=0, dt::Real=1) = x̂(TimeParam(θ), x0; t0=t0, dt=dt)
