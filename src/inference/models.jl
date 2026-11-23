## Timing ##

# Each parametrisation draws its coordinates from their marginals truncated to the region that the order
# of the inflection times and the data allow, then adds back the truncated mass. The joint is then the
# product prior restricted to that region, and an current wave is censored at `tlast`. See
# test/test_inference.jl "censoring".

# Keep a truncation interval valid when a draw sits at its bound in floating point.
_below(x, hi) = min(x, prevfloat(float(hi)))
_gap(T, s) = max(T - s, floatmin(float(T)))

# Non-centred draw of `d` restricted to (L, ∞) from u ~ U(0, 1), with the log mass of (L, ∞). The
# censored coordinate is prior-dominated, and a centred draw pinned near a moving L diverges. A bound
# L ≤ 0 is no restriction, and `logccdf(d, 0)` has a NaN derivative.
# `quantile` rather than `invlogccdf`, which StatsFuns defines for Float64 only.
function _censored(d, L, u)
    L > 0 || return quantile(d, min(u, prevfloat(1.0))), zero(float(L))
    lS = logccdf(d, L)
    return quantile(d, min(-expm1(lS + log1p(-u)), prevfloat(1.0))), lS
end

@model function _timing(::Durations, p, w::PastWave)
    T = w.T
    Δ1 ~ truncated(p.Δ1; upper = T)
    Δ2 ~ truncated(p.Δ2; upper = _gap(T, Δ1))
    Δ3 ~ truncated(p.Δ3; upper = _gap(T, Δ1 + Δ2))
    Δ4 = T - Δ1 - Δ2 - Δ3
    @addlogprob! (; logprior = logcdf(p.Δ2, _gap(T, Δ1)) + logcdf(p.Δ3, _gap(T, Δ1 + Δ2)),
        loglikelihood = logpdf(p.Δ4, Δ4))
    return (Δ1, Δ2, Δ3, Δ4)
end

@model function _timing(::Durations, p, w::CurrentWave)
    Δ1 ~ p.Δ1
    Δ2 ~ p.Δ2
    Δ3 ~ p.Δ3
    u_Δ4 ~ Uniform(0, 1)
    Δ4, lS = _censored(p.Δ4, w.tlast - (Δ1 + Δ2 + Δ3), u_Δ4)
    @addlogprob! (; logprior = lS)
    return (Δ1, Δ2, Δ3, Δ4)
end

@model function _timing(::InflectionTimes, p, w::PastWave)
    T = w.T
    T_peak ~ truncated(p.T_peak; upper = T)
    lo_zero = _below(T_peak, T)
    T_zero ~ truncated(p.T_zero; lower = lo_zero, upper = T)
    lo_trough = _below(T_zero, T)
    T_trough ~ truncated(p.T_trough; lower = lo_trough, upper = T)
    @addlogprob! (; logprior = logdiffcdf(p.T_zero, T, lo_zero) + logdiffcdf(p.T_trough, T, lo_trough),
        loglikelihood = logpdf(p.T, T))
    return (T_peak, T_zero - T_peak, T_trough - T_zero, T - T_trough)
end

@model function _timing(::InflectionTimes, p, w::CurrentWave)
    T_peak ~ p.T_peak
    T_zero ~ truncated(p.T_zero; lower = T_peak)
    T_trough ~ truncated(p.T_trough; lower = T_zero)
    u_T ~ Uniform(0, 1)
    T, lS = _censored(p.T, max(T_trough, w.tlast), u_T)
    @addlogprob! (; logprior = logccdf(p.T_zero, T_peak) + logccdf(p.T_trough, T_zero) + lS)
    return (T_peak, T_zero - T_peak, T_trough - T_zero, T - T_trough)
end

@model function _timing(::Fractions, p, w::PastWave)
    fractions ~ p.fractions
    T = w.T
    @addlogprob! (; loglikelihood = logpdf(p.T, T))
    return (T * fractions[1], T * fractions[2], T * fractions[3], T * fractions[4])
end

@model function _timing(::Fractions, p, w::CurrentWave)
    fractions ~ p.fractions
    u_T ~ Uniform(0, 1)
    T, lS = _censored(p.T, w.tlast, u_T)
    @addlogprob! (; logprior = lS)
    return (T * fractions[1], T * fractions[2], T * fractions[3], T * fractions[4])
end

## Magnitude ##

@model function _magnitude(::Amplitudes, p)
    A_peak ~ p.A_peak
    A_trough ~ p.A_trough
    return (; A_peak, A_trough)
end

@model function _magnitude(::Areas, p)
    rise ~ p.rise
    fall ~ p.fall
    return (; rise, fall)
end

## Wave ##

# The log likelihood of the rates given the wave: independent with a white residual (`L` is nothing), or
# multivariate normal with the Cholesky factor `L` of a GP residual's covariance.
function _loglik(w::AbstractWave, amps, a, Δ, κ, ϵ, ::Nothing)
    A_peak, A_trough = _amplitudes(amps, a, Δ, κ)
    ϵ² = ϵ^2
    return sum(eachindex(w.t)) do i
        v = ϵ² + w.rate_std[i]^2
        e = w.rate_mean[i] - w.rate_bias[i] - _growth_rate(A_peak, A_trough, Δ, κ, w.t[i])
        -(e^2 / v + log(2π * v)) / 2
    end
end

function _loglik(w::AbstractWave, amps, a, Δ, κ, _, L::LowerTriangular)
    A_peak, A_trough = _amplitudes(amps, a, Δ, κ)
    e = [w.rate_mean[i] - w.rate_bias[i] - _growth_rate(A_peak, A_trough, Δ, κ, w.t[i])
         for i in eachindex(w.t)]
    return -sum(abs2, L \ e) / 2 - sum(log, diag(L)) - length(e) * log(2π) / 2
end

_discrete(s::FixedShape, _) = ([s.κ], [0.0])
_discrete(s::DiscreteShape, p) = (s.κ, log.(probs(p.κ)))

# The rates are rate_mean_i = r(t_i; θ) + residual_i + rate_bias_i + real-time error. A discrete κ is summed
# out; `lw` keeps the log posterior weight of each κ given the other parameters.
@model function _wavemodel(w::AbstractWave, m, p::NamedTuple, L)
    a ~ to_submodel(_magnitude(m.amplitudes, p), false)
    Δ ~ to_submodel(_timing(m.times, p, w), false)
    if m.residual isa WhiteResidual          # a GP residual's amplitude is fixed
        ϵ ~ p.ϵ
    else
        ϵ = m.residual.ϵ
    end
    if m.shape isa ContinuousShape
        κ ~ p.κ
        κs = [κ]
        lw = [_loglik(w, m.amplitudes, a, Δ, κ, ϵ, L)]
    else
        κs, lw0 = _discrete(m.shape, p)
        lw = map((κ, l0) -> l0 + _loglik(w, m.amplitudes, a, Δ, κ, ϵ, L), κs, lw0)
    end
    @addlogprob! (; loglikelihood = logsumexp(lw))
    return (; a, Δ, ϵ, κs, lw)
end
