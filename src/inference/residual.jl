## Residual ##

"""
    AbstractResidual

The misfit `f` of the rates around the four-phase wave: `rate_mean = r(t; θ) + f(t) + e`, with
`f ~ GP(0, ϵ² k)` and the real-time error `e ~ Normal(rate_bias, rate_std²)`. The amplitude `ϵ` is
sampled with the wave; the kernel `k` is white ([`WhiteResidual`](@ref)) or smooth ([`GPResidual`](@ref)).
"""
abstract type AbstractResidual end

"""
    WhiteResidual()

Independent misfit, the white kernel: `f(t_i) ~ Normal(0, ϵ²)` independently. The default, and the limit
`l → 0` of [`GPResidual`](@ref).
"""
struct WhiteResidual <: AbstractResidual end

"""
    GPResidual(kernel = Matern52Kernel(); l = nothing)

Smooth misfit, a Gaussian process with the stationary `kernel` at lengthscale `l`. The lengthscale is fixed
in a fit; estimate it from past waves with `fit(GPResidual(), posteriors)`.

!!! note
    The rates must be smooth, as a smoother's are, or carry their noise in `rate_std`: the GP cannot
    explain independent noise and would interpolate it.
"""
struct GPResidual{K} <: AbstractResidual
    kernel::K
    l::Union{Nothing, Float64}
    function GPResidual(kernel::Kernel = Matern52Kernel(); l::Union{Nothing, Real} = nothing)
        isnothing(l) || l > 0 || throw(DomainError(l, "l must be positive."))
        return new{typeof(kernel)}(kernel, l)
    end
end

Base.show(io::IO, r::GPResidual) = print(io, "GPResidual(", r.kernel, "; l = ", _round(r.l), ")")
_round(::Nothing) = nothing
_round(x) = round(x; sigdigits = 4)

# The kernel at unit amplitude.
_kernel(::WhiteResidual) = WhiteKernel()
function _kernel(r::GPResidual)
    isnothing(r.l) && throw(ArgumentError("the GPResidual has no lengthscale: estimate it from past waves \
        with fit(GPResidual(), posteriors), or give l."))
    return with_lengthscale(r.kernel, r.l)
end

# The variance of the real-time error, with a floor relative to the rates so that it can be inverted.
_error_variance(w) = w.rate_std .^ 2 .+ 1e-12 * max(maximum(abs2, w.rate_mean), eps())

# The covariance `ϵ² K + D` of a wave's residuals, `D` the real-time error variance, through the
# eigenvectors `Q` and eigenvalues `λ` of `D^(-1/2) K D^(-1/2)`: it is `D^(1/2) Q (ϵ² Λ + I) Qᵀ D^(1/2)` for
# every `ϵ`, so a fit that samples `ϵ` evaluates it in O(n²). `W = Qᵀ D^(-1/2)`.
struct _Spectral
    W::Matrix{Float64}
    λ::Vector{Float64}
    logdetD::Float64
end

function _spectral(r::AbstractResidual, w::AbstractWave)
    d = _error_variance(w)
    s = 1 ./ sqrt.(d)
    K = kernelmatrix(_kernel(r), w.t)
    E = eigen(Symmetric(s .* K .* s'))
    return _Spectral(E.vectors' .* s', max.(E.values, 0), sum(log, d))
end

# The log density of the residuals `e` with amplitude `ϵ`.
function _logdensity(S::_Spectral, e, ϵ)
    z = S.W * e
    v = ϵ^2 .* S.λ .+ 1
    return -(sum(z .^ 2 ./ v) + sum(log, v) + S.logdetD + length(e) * log(2π)) / 2
end

# (ϵ² K + D)⁻¹ e
_solve(S::_Spectral, e, ϵ) = S.W' * ((S.W * e) ./ (ϵ^2 .* S.λ .+ 1))

"""
    fit(residual::GPResidual, posteriors; l = nothing)

Estimate the lengthscale `l` by maximum marginal likelihood (type II), pooled over the waves of
`posteriors` at their posterior median shapes and amplitudes `ϵ`, and return the fitted `GPResidual`. The
posteriors may come from a white or a GP residual; refitting the waves with the result and estimating again
refines it. `l` gives the starting value.
"""
function fit(r::GPResidual, posts::AbstractVector{<:WavePosterior}; l::Union{Nothing, Real} = nothing)
    isempty(posts) && throw(ArgumentError("no posteriors to fit the residual to."))
    data = map(posts) do post
        m = median(post)
        (post.wave, _residuals(post.wave, WaveParams(m)), m.ϵ)
    end
    l0 = something(l, 5 * median(diff(first(data)[1].t)))
    nlml(x) = -sum(data) do (w, e, ϵ)
        _logdensity(_spectral(GPResidual(r.kernel; l = exp(only(x))), w), e, ϵ)
    end
    opt = optimize(nlml, [log(l0)], NelderMead())
    Optim.converged(opt) || @warn "The lengthscale did not converge." opt
    return GPResidual(r.kernel; l = exp(only(Optim.minimizer(opt))))
end

_residuals(w::AbstractWave, θ::WaveParams) = w.rate_mean .- w.rate_bias .- growth_rate.(θ, w.t)

# Draws of the residual at times `g`, conditioned for each posterior draw on its residuals and amplitude, by
# pathwise conditioning: a joint prior draw at the wave's times and `g`, corrected by the data. A matrix of
# draws × times.
function _residual_paths(rng, r::AbstractResidual, post, g)
    w = post.wave
    n = length(w.t)
    k = _kernel(r)
    S = _spectral(r, w)
    sd = sqrt.(_error_variance(w))
    L = _psd_factor(Symmetric(kernelmatrix(k, [w.t; g])))
    Kgo = kernelmatrix(k, g, w.t)
    F = Matrix{Float64}(undef, length(post), length(g))
    for (d, (θ, ϵ)) in enumerate(zip(vec(post.draws), vec(post.ϵ)))
        u = ϵ .* (L * randn(rng, size(L, 1)))
        e = _residuals(w, θ) .- u[1:n] .- sd .* randn(rng, n)
        F[d, :] = u[(n + 1):end] .+ ϵ^2 .* (Kgo * _solve(S, e, ϵ))
    end
    return F
end

# A lower factor of a covariance that may be singular to working precision.
function _psd_factor(V)
    scale = max(maximum(diag(V)), eps())
    for δ in (1e-12, 1e-10, 1e-8, 1e-6)
        C = cholesky(V + δ * scale * I; check = false)
        issuccess(C) && return C.L
    end
    throw(ArgumentError("the covariance of the residual is not positive definite."))
end
