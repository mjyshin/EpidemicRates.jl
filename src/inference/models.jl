## Timing ##

# The timing is the duration `T` and the nested fractions of `_durations`. A past wave observes `T`; a
# current wave draws it censored at its last observation. See test/test_statistical.jl "censoring".

# Non-centred draw of `d` restricted to (L, ∞) from u ~ U(0, 1), with the log mass of (L, ∞). The
# censored coordinate is prior-dominated, and a centred draw pinned near a moving L diverges. A bound
# L ≤ 0 is no restriction, and `logccdf(d, 0)` has a NaN derivative.
# `quantile` rather than `invlogccdf`, which StatsFuns defines for Float64 only.
function _censored(d, L, u)
    L > 0 || return quantile(d, min(u, prevfloat(1.0))), zero(float(L))
    lS = logccdf(d, L)
    return quantile(d, min(-expm1(lS + log1p(-u)), prevfloat(1.0))), lS
end

@model function _timing(p, w::PastWave, padded::Bool)
    p_peak ~ p.p_peak
    p_zero ~ p.p_zero
    p_trough ~ p.p_trough
    if padded
        p_onset ~ p.p_onset
        p_end ~ p.p_end
    end
    @addlogprob! (; loglikelihood = logpdf(p.T, w.T))
    return padded ? _durations(w.T, p_onset, p_end, p_peak, p_zero, p_trough) :
           _durations(w.T, p_peak, p_zero, p_trough)
end

@model function _timing(p, w::CurrentWave, padded::Bool)
    p_peak ~ p.p_peak
    p_zero ~ p.p_zero
    p_trough ~ p.p_trough
    if padded
        p_onset ~ p.p_onset
        p_end ~ p.p_end
    end
    u_T ~ Uniform(0, 1)
    T, lS = _censored(p.T, last(w.τ), u_T)
    @addlogprob! (; logprior = lS)
    return padded ? _durations(T, p_onset, p_end, p_peak, p_zero, p_trough) :
           _durations(T, p_peak, p_zero, p_trough)
end

## Curvature ##

# The curvature of each phase: fixed, one sampled κ for all four phases, or one sampled per phase.
@model _curvature(p, s::FixedShape, padded) = s.κ
@model function _curvature(p, s::ContinuousShape, padded)
    if s.shared
        κ ~ p.κ
        return (κ, κ, κ, κ)
    end
    κ1 ~ p.κ1
    κ2 ~ p.κ2
    κ3 ~ p.κ3
    κ4 ~ p.κ4
    return (κ1, κ2, κ3, κ4)
end
# A SmoothShape with padding takes its slopes at the onset and end from the padding (s_onset and s_end are
# then unused); without, they are sampled.
@model function _curvature(p, ::SmoothShape, padded::Bool)
    s_zero ~ p.s_zero
    padded && return Slopes(1, s_zero, 1)
    μ_onset ~ p.μ_onset
    μ_end ~ p.μ_end
    return Slopes(_SMAX * μ_onset, s_zero, _SMAX * μ_end)
end

## Padding ##

# The padding (A_onset, A_end, ramp): levels for held rates and ramps, zero otherwise; ramps fixed
# straight, or curved with sampled curvatures (κ shapes) or slopes (smooth shape).
@model function _padding(p, d::AbstractPadding, shape, A_peak, A_trough)
    if _leveled(d)
        q_onset ~ p.q_onset
        q_end ~ p.q_end
        a0, a1 = q_onset * A_peak, q_end * A_trough
    else
        a0, a1 = false, false
    end
    if d isa CurvedPadding && shape isa SmoothShape
        μ_edge ~ p.μ_edge
        μ_onset ~ p.μ_onset
        μ_end ~ p.μ_end
        rp = (_SMAX * μ_edge, _SMAX * μ_onset, _SMAX * μ_end)
    elseif d isa CurvedPadding
        κ_onset ~ p.κ_onset
        κ_end ~ p.κ_end
        rp = (κ_onset, κ_end)
    else
        rp = d isa LinearPadding ? _linear_ramp(shape) : nothing
    end
    return (a0, a1, rp)
end

## Wave ##

# The log likelihood of the rates given the wave and the amplitude ϵ of the residual: a sum over independent
# rates for a white residual (`S` is nothing), or through the precomputed spectral form of a GP residual.
function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, l, ::Nothing, lv = _NOLEVELS)   # `l` unused; named for Julia 1.10
    ϵ² = ϵ^2
    return sum(eachindex(w.τ)) do i
        v = ϵ² + w.growth_rate_std[i]^2
        e = w.growth_rate_mean[i] - w.growth_rate_bias[i] -
            _growth_rate(A_peak, A_trough, Δ, κ, w.τ[i], lv)
        -(e^2 / v + log(2π * v)) / 2
    end
end

function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, l, S::_Spectral, lv = _NOLEVELS)   # `l` unused; named for Julia 1.10
    e = [w.growth_rate_mean[i] - w.growth_rate_bias[i] -
         _growth_rate(A_peak, A_trough, Δ, κ, w.τ[i], lv)
         for i in eachindex(w.τ)]
    return _logdensity(S, e, ϵ)
end

# A sampled lengthscale: the Kalman filter on the state-space form of the kernel.
struct _Kalman{K}
    kernel::K
    d::Vector{Float64}
end

function _loglik(w::AbstractWave, A_peak, A_trough, Δ, κ, ϵ, l, S::_Kalman, lv = _NOLEVELS)
    e = [w.growth_rate_mean[i] - w.growth_rate_bias[i] -
         _growth_rate(A_peak, A_trough, Δ, κ, w.τ[i], lv)
         for i in eachindex(w.τ)]
    return _kalman_logdensity(S.kernel, w.τ, e, S.d, ϵ, l)
end

## Wave size ##

# A current wave is fitted under the prior's `wave_size` when it has one and the wave's log incidence is
# known. Its size is then measured as `segment` measures a past wave's and as `predict` continues it: the
# observed incidence up to the last observation, a trapezoidal integral of the estimated log incidence, plus
# the model's incidence from there to the end of the wave, started from the log incidence at the last
# observation. That level is sampled from its trend uncertainty when that is positive.
_sized(w::CurrentWave, p) = haskey(p, :wave_size) && !isnothing(w.logincidence_mean)
_sized(::PastWave, _) = false

# log ∫ x from the start to the last observation: the trapezoid over the observations, and the first
# observed level back to the start.
function _log_observed_size(w)
    t, x = w.τ, exp.(w.logincidence_mean)
    s = first(t) * first(x)
    for i in 2:length(t)
        s += (t[i] - t[i - 1]) * (x[i] + x[i - 1]) / 2
    end
    return log(s)
end

# The log size of the wave: the observed part `logobs`, plus the model's incidence from the last observation,
# at log level `logxlast`, to the end of the wave.
function _log_wave_size(w, A_peak, A_trough, Δ, κ, logxlast, logobs, lv = _NOLEVELS)
    tl = last(w.τ)
    lT = _log_cumulative(A_peak, A_trough, Δ, κ, sum(Δ), lv)
    ll = _log_cumulative(A_peak, A_trough, Δ, κ, tl, lv)
    lT > ll || return logobs
    return logaddexp(logobs,
        logxlast - _logincidence(A_peak, A_trough, Δ, κ, tl, lv) + lT + log1mexp(ll - lT))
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
    Δ ~ to_submodel(_timing(p, w, _padded(m)), false)
    ϵ ~ p.ϵ
    if _sampled_l(m.residual)
        l ~ p.l
    else
        l = nothing
    end
    κ ~ to_submodel(_curvature(p, m.shape, _padded(m)), false)
    lv ~ to_submodel(_padding(p, m.padding, m.shape, A_peak, A_trough), false)
    if _sized(w, p)
        logxlast ~ to_submodel(_last_level(w), false)
        @addlogprob! (;
            logprior = _size_logdensity(p.wave_size,
            _log_wave_size(w, A_peak, A_trough, Δ, κ, logxlast, _log_observed_size(w), lv)))
    end
    @addlogprob! (; loglikelihood = _loglik(w, A_peak, A_trough, Δ, κ, ϵ, l, S, lv))
    return (; A_peak, A_trough, Δ, ϵ, l, κ, lv)
end
