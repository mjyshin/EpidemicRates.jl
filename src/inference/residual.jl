## Residual ##

"""
    AbstractResidual

How a [`WaveModel`](@ref) treats the misfit of the rates around the four-phase wave: [`WhiteResidual`](@ref)
or [`GPResidual`](@ref). Both have the amplitude `ϵ`.
"""
abstract type AbstractResidual end

"""
    WhiteResidual()

Independent misfit with standard deviation `ϵ`, sampled with the wave: the rates are
`rate_mean_i ~ Normal(r(t_i; θ) + rate_bias_i, ϵ² + rate_std_i²)`. The default.
"""
struct WhiteResidual <: AbstractResidual end

"""
    GPResidual(kernel = Matern52Kernel(); ϵ = nothing, l = nothing, jitter = 1e-6)

Smooth misfit, a Gaussian process with amplitude `ϵ` and lengthscale `l`:
`rate_mean = r(t; θ) + f(t) + e`, with `f ~ GP(0, ϵ² k(t / l))` and the real-time error
`e ~ Normal(rate_bias, rate_std²)`. `ϵ` and `l` are fixed in a fit, which then samples the wave only, so
the covariance is factorised once per wave; estimate them from past waves with
`fit(GPResidual(), posteriors)`. The rates of a smoother leave no white misfit, so there is none; `jitter`,
relative to `ϵ²`, keeps the covariance positive definite.

The white residual is the limit `l → 0`, with the same `ϵ`.

!!! note
    The rates must be smooth, as a smoother's are, or carry their noise in `rate_std`: the GP cannot
    explain independent noise and would interpolate it.
"""
struct GPResidual{K} <: AbstractResidual
    kernel::K
    ϵ::Union{Nothing, Float64}
    l::Union{Nothing, Float64}
    jitter::Float64
    function GPResidual(kernel::Kernel = Matern52Kernel(); ϵ::Union{Nothing, Real} = nothing,
            l::Union{Nothing, Real} = nothing, jitter::Real = 1e-6)
        isnothing(ϵ) || ϵ > 0 || throw(DomainError(ϵ, "ϵ must be positive."))
        isnothing(l) || l > 0 || throw(DomainError(l, "l must be positive."))
        jitter > 0 || throw(DomainError(jitter, "jitter must be positive."))
        return new{typeof(kernel)}(kernel, ϵ, l, jitter)
    end
end

_isfitted(r::GPResidual) = !isnothing(r.ϵ) && !isnothing(r.l)

function Base.show(io::IO, r::GPResidual)
    print(io, "GPResidual(", r.kernel, "; ϵ = ", _round(r.ϵ), ", l = ", _round(r.l), ")")
end
_round(::Nothing) = nothing
_round(x) = round(x; sigdigits = 4)

_scaled(r::GPResidual, ϵ = r.ϵ, l = r.l) = ϵ^2 * with_lengthscale(r.kernel, l)

# The covariance of a wave's rates around the mean: the GP plus the real-time error.
function _covariance(r::GPResidual, w::AbstractWave, ϵ = r.ϵ, l = r.l)
    K = kernelmatrix(_scaled(r, ϵ, l), w.t)
    return Symmetric(K + Diagonal(w.rate_std .^ 2 .+ r.jitter * ϵ^2))
end

# The lower Cholesky factor that a fit with this residual needs, or nothing.
_factor(::WhiteResidual, _) = nothing
function _factor(r::GPResidual, w::AbstractWave)
    _isfitted(r) || throw(ArgumentError("the GPResidual has no ϵ and l: estimate them from past waves \
        with fit(GPResidual(), posteriors), or give them."))
    return LowerTriangular(Matrix(cholesky(_covariance(r, w)).L))
end

"""
    fit(residual::GPResidual, posteriors; ϵ = nothing, l = nothing)

Estimate the amplitude `ϵ` and lengthscale `l` by maximum marginal likelihood (type II), pooled over the
waves of `posteriors` at their posterior median shapes, and return the fitted `GPResidual`. The
posteriors may come from a white or a GP residual; refitting the waves with the result and estimating
again refines it. `ϵ` and `l` give the starting values.
"""
function fit(r::GPResidual, posts::AbstractVector{<:WavePosterior}; ϵ::Real = NaN, l::Real = NaN)
    isempty(posts) && throw(ArgumentError("no posteriors to fit the residual to."))
    waves = [post.wave for post in posts]
    res = [_residuals(post.wave, WaveParams(median(post))) for post in posts]
    ϵ0 = isnan(ϵ) ? max(std(reduce(vcat, res)), eps()) : ϵ
    l0 = isnan(l) ? median(diff(first(waves).t)) * 5 : l
    nlml(x) = -sum(zip(waves, res)) do (w, e)
        C = cholesky(_covariance(r, w, exp(x[1]), exp(x[2])); check = false)
        issuccess(C) || return -Inf
        -sum(abs2, C.L \ e) / 2 - logdet(C) / 2 - length(e) * log(2π) / 2
    end
    opt = optimize(nlml, log.([ϵ0, l0]), NelderMead())
    Optim.converged(opt) || @warn "The GP hyperparameters did not converge." opt
    ϵ̂, l̂ = exp.(Optim.minimizer(opt))
    return GPResidual(r.kernel; ϵ = ϵ̂, l = l̂, jitter = r.jitter)
end

_residuals(w::AbstractWave, θ::WaveParams) = w.rate_mean .- w.rate_bias .- growth_rate.(θ, w.t)

# Draws of the residual at times `g`, given each posterior draw's residuals on its wave: a matrix of
# draws × times, or nothing for a white residual.
_residual_paths(_, ::WhiteResidual, _, _) = nothing
function _residual_paths(rng, r::GPResidual, post, g)
    w = post.wave
    k = _scaled(r)
    C = cholesky(_covariance(r, w))
    Kgw = kernelmatrix(k, g, w.t)
    A = (C \ Kgw')'
    Lv = _psd_factor(Symmetric(kernelmatrix(k, g) - A * Kgw'), r.ϵ^2)
    E = reduce(hcat, [_residuals(w, θ) for θ in vec(post.draws)])
    return (A * E)' .+ randn(rng, length(post), length(g)) * Lv'
end

# A lower factor of a covariance that may be singular to working precision.
function _psd_factor(V, scale)
    for δ in (1e-12, 1e-10, 1e-8, 1e-6)
        C = cholesky(V + δ * scale * I; check = false)
        issuccess(C) && return C.L
    end
    throw(ArgumentError("the conditional covariance of the residual is not positive definite."))
end
