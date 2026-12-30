## Residual ##

"""
    AbstractResidual

The misfit `f` of the rates around the four-phase wave: `growth_rate_mean = r(t; θ) + f(t) + e`, with
`f ~ GP(0, ϵ² k)` and the real-time error `e ~ Normal(growth_rate_bias, growth_rate_std²)`. The amplitude `ϵ` is
sampled with the wave; the kernel `k` is white ([`WhiteResidual`](@ref)) or smooth ([`GPResidual`](@ref)).
"""
abstract type AbstractResidual end

"""
    WhiteResidual()

Independent misfit, the white kernel: `f(t_i) ~ Normal(0, ϵ²)` independently. The limit `l → 0` of
[`GPResidual`](@ref).
"""
struct WhiteResidual <: AbstractResidual end

"""
    GPResidual(kernel = Matern52Kernel(); l = nothing)

Smooth misfit, a Gaussian process with the stationary `kernel` at lengthscale `l`. The default.

- Without `l`, the lengthscale is sampled with the wave and `ϵ`, with a prior like theirs (scaled to the
  wave by [`DefaultPrior`](@ref), learned from past waves by [`IndependentPrior`](@ref)). The likelihood
  then comes from the state-space form of the kernel by a Kalman filter, in O(n), which needs a Matérn
  kernel of order 1/2, 3/2 or 5/2.
- With `l`, the lengthscale is fixed and any kernel works; `fit(GPResidual(), posteriors)` estimates it
  from past waves.

!!! note
    The rates must be smooth, as a smoother's are, or carry their noise in `growth_rate_std`: the GP cannot
    explain independent noise and would interpolate it.
"""
struct GPResidual{K} <: AbstractResidual
    kernel::K
    l::Union{Nothing, Float64}
    function GPResidual(kernel::Kernel = Matern52Kernel(); l::Union{Nothing, Real} = nothing)
        isnothing(l) || l > 0 || throw(DomainError(l, "l must be positive."))
        isnothing(l) && !_has_statespace(kernel) &&
            throw(ArgumentError("a sampled lengthscale needs a \
            Matérn kernel of order 1/2, 3/2 or 5/2; give l to fix it for $kernel."))
        return new{typeof(kernel)}(kernel, l)
    end
end

# Whether the lengthscale is sampled in a fit.
_sampled_l(r) = r isa GPResidual && isnothing(r.l)

function Base.show(io::IO, r::GPResidual)
    print(io, "GPResidual(", r.kernel, "; l = ", _round(r.l), ")")
end
_round(::Nothing) = nothing
_round(x) = round(x; sigdigits = 4)

# The kernel at unit amplitude, for a fixed lengthscale.
_kernel(::WhiteResidual) = WhiteKernel()
_kernel(r::GPResidual) = with_lengthscale(r.kernel, r.l)

# The variance of the real-time error, with a floor relative to the rates so that it can be inverted.
function _error_variance(w)
    w.growth_rate_std .^ 2 .+ 1e-12 * max(maximum(abs2, w.growth_rate_mean), eps())
end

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
    K = kernelmatrix(_kernel(r), w.τ)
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
`posteriors`, and return the fitted `GPResidual`. Each wave enters with its residuals summarised over the
draws, the median at each time of the residuals of each draw's wave, and the median of its amplitude `ϵ`. The
posteriors may come from a white or a GP residual; refitting the waves with the result and estimating again
refines it. `l`, or the residual's own, gives the starting value; give one for a kernel without a
state-space form, as `fit(GPResidual(SqExponentialKernel(); l = 5), posteriors)`.
"""
function fit(r::GPResidual, posts::AbstractVector{<:WavePosterior}; l::Union{Nothing, Real} = nothing)
    isempty(posts) && throw(ArgumentError("no posteriors to fit the residual to."))
    data = map(posts) do post
        E = reduce(hcat, [_residuals(post.wave, _f64(θ)) for θ in vec(post.wave_params)])
        (post.wave, vec(median(E; dims = 2)), Float64(median(vec(post[:ϵ]))))
    end
    l0 = something(l, r.l, 5 * median(diff(first(data)[1].τ)))
    nlml(x) = -sum(data) do (w, e, ϵ)
        _logdensity(_spectral(GPResidual(r.kernel; l = exp(only(x))), w), e, ϵ)
    end
    opt = optimize(nlml, [log(l0)], NelderMead())
    Optim.converged(opt) || @warn "The lengthscale did not converge." opt
    return GPResidual(r.kernel; l = exp(only(Optim.minimizer(opt))))
end

function _residuals(w::AbstractWave, θ::WaveParams)
    w.growth_rate_mean .- w.growth_rate_bias .- growth_rate.(θ, w.τ)
end

# Draws of the residual at times `g`, conditioned for each posterior draw on its residuals and its amplitude
# (and lengthscale): by forward filtering and backward sampling if the lengthscale is sampled, and otherwise
# by pathwise conditioning, a joint prior draw at the wave's times and `g` corrected by the data. A matrix of
# draws × times.
function _residual_paths(rng, r::AbstractResidual, post, g)
    _sampled_l(r) && return _kalman_paths(rng, r, post, g)
    w = post.wave
    n = length(w.τ)
    k = _kernel(r)
    S = _spectral(r, w)
    sd = sqrt.(_error_variance(w))
    L = _psd_factor(Symmetric(kernelmatrix(k, [w.τ; g])))
    Kgo = kernelmatrix(k, g, w.τ)
    F = Matrix{Float64}(undef, length(post), length(g))
    for (d, (θ, ϵ)) in enumerate(zip(vec(post.wave_params), vec(_ϵ(post))))
        ϵ = Float64(ϵ)
        u = ϵ .* (L * randn(rng, size(L, 1)))
        e = _residuals(w, _f64(θ)) .- u[1:n] .- sd .* randn(rng, n)
        F[d, :] = u[(n + 1):end] .+ ϵ^2 .* (Kgo * _solve(S, e, ϵ))
    end
    return F
end

function _kalman_paths(rng, r::GPResidual, post, g)
    w = post.wave
    s = sort!(unique!([w.τ; g]))
    obs = in(Set(w.τ)).(s)
    at = searchsortedfirst.(Ref(s), g)
    d = _error_variance(w)
    F = Matrix{Float64}(undef, length(post), length(g))
    for (k, (θ, ϵ, l)) in enumerate(zip(vec(post.wave_params), vec(_ϵ(post)), vec(_l(post))))
        F[k, :] = _kalman_path(rng, r.kernel, s, obs, _residuals(w, _f64(θ)), d, Float64(ϵ),
            Float64(l))[at]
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
