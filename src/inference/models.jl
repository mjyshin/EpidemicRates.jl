## Timing ##

# The durations are drawn from their marginals truncated to the region that the data allow, then the
# truncated mass is added back. The joint is then the product prior restricted to that region, and a
# current wave is censored at `tlast`. See test/test_inference.jl "censoring".

# Keep a truncation interval valid when a draw sits at its bound in floating point.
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

@model function _timing(p, w::PastWave)
    T = w.T
    Δ1 ~ truncated(p.Δ1; upper = T)
    Δ2 ~ truncated(p.Δ2; upper = _gap(T, Δ1))
    Δ3 ~ truncated(p.Δ3; upper = _gap(T, Δ1 + Δ2))
    Δ4 = T - Δ1 - Δ2 - Δ3
    @addlogprob! (; logprior = logcdf(p.Δ2, _gap(T, Δ1)) + logcdf(p.Δ3, _gap(T, Δ1 + Δ2)),
        loglikelihood = logpdf(p.Δ4, Δ4))
    return (Δ1, Δ2, Δ3, Δ4)
end

@model function _timing(p, w::CurrentWave)
    Δ1 ~ p.Δ1
    Δ2 ~ p.Δ2
    Δ3 ~ p.Δ3
    u_Δ4 ~ Uniform(0, 1)
    Δ4, lS = _censored(p.Δ4, w.tlast - (Δ1 + Δ2 + Δ3), u_Δ4)
    @addlogprob! (; logprior = lS)
    return (Δ1, Δ2, Δ3, Δ4)
end

## Wave ##

# The log likelihood of the rates given the wave and the amplitude ϵ of the residual: a sum over independent
# rates for a white residual (`S` is nothing), or through the precomputed spectral form of a GP residual.
function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, _, ::Nothing)
    ϵ² = ϵ^2
    return sum(eachindex(w.t)) do i
        v = ϵ² + w.growth_rate_std[i]^2
        e = w.growth_rate_mean[i] - w.growth_rate_bias[i] -
            _growth_rate(A_peak, A_trough, Δ, κ, w.t[i])
        -(e^2 / v + log(2π * v)) / 2
    end
end

function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, _, S::_Spectral)
    e = [w.growth_rate_mean[i] - w.growth_rate_bias[i] -
         _growth_rate(A_peak, A_trough, Δ, κ, w.t[i])
         for i in eachindex(w.t)]
    return _logdensity(S, e, ϵ)
end

# A sampled lengthscale: the Kalman filter on the state-space form of the kernel.
struct _Kalman{K}
    kernel::K
    d::Vector{Float64}
end

function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, l, S::_Kalman)
    e = [w.growth_rate_mean[i] - w.growth_rate_bias[i] -
         _growth_rate(A_peak, A_trough, Δ, κ, w.t[i])
         for i in eachindex(w.t)]
    return _kalman_logdensity(S.kernel, w.t, e, S.d, ϵ, l)
end

## Wave size ##

# A current wave is fitted under the prior's `wave_size` when it has one and the wave's log incidence is
# known. Its size is then measured as `segment` measures a past wave's and as `predict` continues it: the
# observed incidence up to the last observation, a trapezoidal integral of the estimated log incidence, plus
# the model's incidence from there to the end of the wave, started from the log incidence at the last
# observation. That level is sampled from its trend uncertainty when that is positive.
_sized(w::CurrentWave, p) = haskey(p, :wave_size) && !isnothing(w.logincidence_mean)
_sized(::PastWave, _) = false

# log ∫₀^tlast x: the trapezoid over the observations, and the first observed level back to the start.
function _log_observed_size(w)
    t, x = w.t, exp.(w.logincidence_mean)
    s = first(t) * first(x)
    for i in 2:length(t)
        s += (t[i] - t[i - 1]) * (x[i] + x[i - 1]) / 2
    end
    return log(s)
end

# The log size of the wave: the observed part `logobs`, plus the model's incidence from the last observation,
# at log level `logxlast`, to the end of the wave.
function _log_wave_size(w, A_peak, A_trough, Δ, κ, logxlast, logobs)
    tl = last(w.t)
    lT = _log_cumulative(A_peak, A_trough, Δ, κ, sum(Δ))
    ll = _log_cumulative(A_peak, A_trough, Δ, κ, tl)
    lT > ll || return logobs
    return logaddexp(logobs,
        logxlast - _logincidence(A_peak, A_trough, Δ, κ, tl) + lT + log1mexp(ll - lT))
end

# The density of the log size under the marginal `d` of the size, logpdf(d, s) + log s: the density of the
# size itself would add the Jacobian 1/s, a pull towards small waves that the past waves do not show.
_size_logdensity(d, logs) = logpdf(d, exp(logs)) + logs

@model function _last_level(w)
    μ, σ = last(w.logincidence_mean), last(w.logincidence_std)
    σ > 0 || return μ
    logincidence_last_z ~ Normal()                  # non-centred: the data barely inform it
    return μ + σ * logincidence_last_z
end

## Wave ##

# The rates are growth_rate_mean = r(t; θ) + f(t) + e, the residual f ~ GP(0, ϵ² k) (with a lengthscale l if
# sampled) and the real-time error e ~ Normal(growth_rate_bias, growth_rate_std²).
@model function _wavemodel(w::AbstractWave, m, p::NamedTuple, S)
    A_peak ~ p.A_peak
    A_trough ~ p.A_trough
    Δ ~ to_submodel(_timing(p, w), false)
    ϵ ~ p.ϵ
    if _sampled_l(m.residual)
        l ~ p.l
    else
        l = nothing
    end
    if m.shape isa ContinuousShape
        κ ~ p.κ
    else
        κ = m.shape.κ
    end
    if _sized(w, p)
        logxlast ~ to_submodel(_last_level(w), false)
        @addlogprob! (;
            logprior = _size_logdensity(p.wave_size,
            _log_wave_size(w, A_peak, A_trough, Δ, κ, logxlast, _log_observed_size(w))))
    end
    @addlogprob! (; loglikelihood = _loglik(w, A_peak, A_trough, Δ, κ, ϵ, l, S))
    return (; A_peak, A_trough, Δ, ϵ, l, κ)
end
