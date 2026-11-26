## State-space form of Matérn kernels ##

# A Matérn kernel of order ν = p - 1/2 is the stationary solution of a linear SDE in p states (the value and
# its first p - 1 derivatives), so its likelihood and conditional draws follow from a Kalman filter in O(n)
# for any amplitude ϵ and lengthscale l. With λ = √(2ν)/l, the drift F has the single eigenvalue -λ, so
# N = F + λI is nilpotent and exp(FΔ) = e^(-λΔ) Σ_{k<p} (NΔ)^k / k!.

_has_statespace(::Kernel) = false
_has_statespace(::Union{ExponentialKernel, Matern32Kernel, Matern52Kernel}) = true

function _sde(::ExponentialKernel, ϵ, l)
    λ = 1 / l
    return (@SMatrix [-λ]), (@SMatrix [ϵ^2]), λ
end
function _sde(::Matern32Kernel, ϵ, l)
    λ = sqrt(3) / l
    return (@SMatrix [0 1; -λ^2 -2λ]), ϵ^2 * (@SMatrix [1 0; 0 λ^2]), λ
end
function _sde(::Matern52Kernel, ϵ, l)
    λ = sqrt(5) / l
    F = @SMatrix [0 1 0; 0 0 1; -λ^3 -3λ^2 -3λ]
    κ = λ^2 / 3
    return F, ϵ^2 * (@SMatrix [1 0 -κ; 0 κ 0; -κ 0 λ^4]), λ
end

# The transition Φ and process noise Q over a step Δ, from the drift F, stationary covariance P∞ and rate λ.
function _transition(F::SMatrix{p, p}, P∞, λ, Δ) where {p}
    N = F + λ * I
    S = one(F)
    term = one(F)
    for k in 1:(p - 1)
        term = term * N * (Δ / k)
        S = S + term
    end
    Φ = exp(-λ * Δ) * S
    return Φ, P∞ - Φ * P∞ * Φ'
end

# One Kalman step: predict from the previous time if `Δ > 0`, then update with an observation `y` of
# variance `d` (none if `d` is infinite). Returns the predicted and filtered moments and the log density of
# `y`. The Joseph form of the update keeps the covariance positive semi-definite.
function _kalman_step(m, P, sde, Δ, y, d)
    F, P∞, λ = sde
    if Δ > 0
        Φ, Q = _transition(F, P∞, λ, Δ)
        m = Φ * m
        P = Φ * P * Φ' + Q
    end
    mp, Pp = m, P
    isinf(d) && return mp, Pp, m, P, zero(eltype(m))
    S = P[1, 1] + d
    S > 0 || return mp, Pp, m, P, oftype(S, -Inf)
    v = y - m[1]
    K = P[:, 1] / S
    A = one(P) - K * _unit(m)'
    m = m + K * v
    P = A * P * A' + (K * K') * d
    return mp, Pp, m, (P + P') / 2, -(v^2 / S + log(2π * S)) / 2
end

_unit(::SVector{p, T}) where {p, T} = SVector{p, T}(ntuple(i -> i == 1, p))

# The log density of residuals `e` at times `t` with real-time error variances `d`, under the residual with
# amplitude ϵ and lengthscale l.
function _kalman_logdensity(kernel, t, e, d, ϵ, l)
    sde = _sde(kernel, ϵ, l)
    T = promote_type(eltype(e), typeof(ϵ), typeof(l))
    p = size(sde[1], 1)
    m = zero(SVector{p, T})
    P = SMatrix{p, p, T}(sde[2])
    ll = zero(T)
    for i in eachindex(t)
        _, _, m, P, lli = _kalman_step(
            m, P, sde, i == 1 ? zero(T) : T(t[i] - t[i - 1]), e[i], d[i])
        ll += lli
    end
    return ll
end

# A draw of the residual at the sorted times `s`, given residuals `e` observed with variances `d` at the
# subset of `s` marked by `obs` (other times have none): forward filtering, backward sampling.
function _kalman_path(rng, kernel, s, obs, e, d, ϵ, l)
    sde = _sde(kernel, ϵ, l)
    p = size(sde[1], 1)
    n = length(s)
    ms = Vector{SVector{p, Float64}}(undef, n)
    Ps = Vector{SMatrix{p, p, Float64, p * p}}(undef, n)
    m = zero(SVector{p, Float64})
    P = SMatrix{p, p, Float64}(sde[2])
    j = 0
    for i in 1:n
        y, v = obs[i] ? (e[j += 1], d[j]) : (0.0, Inf)
        _, _, m, P, _ = _kalman_step(m, P, sde, i == 1 ? 0.0 : s[i] - s[i - 1], y, v)
        ms[i], Ps[i] = m, P
    end
    f = Vector{Float64}(undef, n)
    x = _gaussian(rng, ms[n], Ps[n])
    f[n] = x[1]
    for i in (n - 1):-1:1
        Φ, Q = _transition(sde[1], sde[2], sde[3], s[i + 1] - s[i])
        Pp = Φ * Ps[i] * Φ' + Q
        J = Ps[i] * Φ' / _regularise(Pp)
        x = _gaussian(rng, ms[i] + J * (x - Φ * ms[i]), Ps[i] - J * Pp * J')
        f[i] = x[1]
    end
    return f
end

_regularise(P) = P + 1e-12 * max(maximum(abs, P), floatmin()) * I

function _gaussian(rng, μ::SVector{p}, Σ) where {p}
    C = cholesky(Symmetric(Matrix(_regularise((Σ + Σ') / 2))); check = false)
    issuccess(C) || return μ
    return μ + SMatrix{p, p}(C.L) * SVector{p}(randn(rng, p))
end
