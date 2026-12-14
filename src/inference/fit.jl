## Turing model ##

"""
    turing_model(model::WaveModel, wave::AbstractWave)

Return the DynamicPPL model that `fit` samples, for use with `condition`, `fix`, `predict` or another
sampler.
"""
function turing_model(m::WaveModel, w::AbstractWave)
    S = m.residual isa WhiteResidual ? nothing :
        _sampled_l(m.residual) ? _Kalman(m.residual.kernel, _error_variance(w)) :
        _spectral(m.residual, w)
    return _wavemodel(w, m, marginals(m.prior, m, w), S)
end

## Fit ##

# The draws per chain by default: a past wave's only fit a prior, a current wave's make the forecast.
const _NDRAWS_PAST = 250
const _NDRAWS_CURRENT = 1000
_ndraws(::PastWave) = _NDRAWS_PAST
_ndraws(::CurrentWave) = _NDRAWS_CURRENT

"""
    fit(model::WaveModel, wave::AbstractWave; sampler = NUTS(0.9), ndraws, nchains = 4,
        rng = Random.default_rng(), progress = false)

Sample the posterior of the wave's shape with `nchains` chains of `ndraws` draws each, after the
sampler's warm-up, and return a [`WavePosterior`](@ref). The target acceptance of 0.9, above Turing's
0.65 and the 0.8 of Stan, takes smaller steps: on waves with little residual noise, 0.8 diverged and
let a chain stay in a poorer mode. The chains run in parallel when Julia has
several threads (`julia -t 4`), as Turing's `MCMCThreads`. `ndraws` defaults to $(_NDRAWS_PAST) for a
[`PastWave`](@ref), whose draws only fit a prior, and $(_NDRAWS_CURRENT) for a [`CurrentWave`](@ref),
whose draws make the forecast. With 250 draws per chain the R-hat of a past wave is noisy and often above
the 1.01 of `retcode = :Success`, while the prior fitted from the draws barely changes; pass a larger
`ndraws` to check a past wave's convergence.

Fit several waves by broadcasting, `fit.(model, waves.past)`; a model and a wave broadcast as scalars.
"""
function fit(m::WaveModel, w::AbstractWave; sampler = NUTS(0.9), ndraws::Integer = _ndraws(w),
        nchains::Integer = 4, rng::AbstractRNG = Random.default_rng(), progress::Bool = false)
    ndraws > 0 || throw(DomainError(ndraws, "ndraws must be positive."))
    nchains > 0 || throw(DomainError(nchains, "nchains must be positive."))
    tm = turing_model(m, w)
    ensemble = Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial()
    init = [_initial(rng, tm) for _ in 1:nchains]
    chain = sample(
        rng, tm, sampler, ensemble, ndraws, nchains; initial_params = init, progress,
        verbose = false)
    R = Array(returned(tm, chain))
    draws = _padded(m) ? map(r -> WaveParams(r.A_peak, r.A_trough, r.Δ, r.κ, r.lv[1:2], r.lv[3]), R) :
            map(r -> WaveParams(r.A_peak, r.A_trough, r.Δ, r.κ), R)
    retcode, divergences = _convergence(m, R, chain)
    stats = (; divergences, ndraws, nchains)
    residual_params = _sampled_l(m.residual) ? map(r -> (ϵ = r.ϵ, l = r.l), R) :
                      m.residual isa GPResidual ? map(r -> (ϵ = r.ϵ, l = m.residual.l), R) :
                      map(r -> (ϵ = r.ϵ,), R)
    return WavePosterior(m, w, retcode, stats, chain, draws, residual_params)
end

# Start a chain at the most probable of `k` prior draws. Turing's default, uniform(-2, 2) in the
# unconstrained space, puts the durations at days, and a single prior draw can land in a poor basin that a
# peaked (GP) likelihood does not let the chain leave. The padding before and after the four phases makes a
# second basin, the phases squeezed into part of the wave, that the best of 20 draws still reached.
function _initial(rng, tm; k = 100)
    draws = [rand(rng, tm) for _ in 1:k]
    lp = map(x -> logjoint(tm, x), draws)
    return InitFromParams(draws[argmax(replace(lp, NaN => -Inf))])
end

# Diagnose the sampled coordinates on an unbounded scale: logs, the logit of the levels as fractions of the
# amplitudes, and the logit of a sampled κ or slope fraction.
function _convergence(m::WaveModel, R::AbstractMatrix, chain)
    ls = _sampled_l(m.residual)
    q(r) = (log.((r.A_peak, r.A_trough, r.Δ..., r.ϵ, (ls ? (r.l,) : ())...))...,
        (_leveled(m) ? (logit(r.lv[1] / r.A_peak), logit(r.lv[2] / r.A_trough)) : ())...,
        (m.padding isa CurvedPadding ?
         map(k -> m.shape isa SmoothShape ? logit(k / _SMAX) : logit((k + 1) / 2), r.lv[3]) : ())...,
        _unit_logit(m.shape, _padded(m), r.κ)...)
    Q = Array{Float64}(undef, size(R)..., length(q(first(R))))
    for j in axes(R, 2), i in axes(R, 1)

        Q[i, j, :] .= q(R[i, j])
    end
    rh = rhat(Q)
    divergences = Int(sum(chain[:numerical_error]))
    retcode = divergences > 0 ? :Divergent : maximum(rh) > 1.01 ? :Unconverged : :Success
    retcode === :Success ||
        @debug "Wave fit did not converge cleanly" retcode divergences rh
    return retcode, divergences
end

_unit_logit(::FixedShape, _, _) = ()
_unit_logit(::SmoothShape, padded, κ) = padded ? (log(κ.s_zero),) :
                                         (logit(κ.s_onset / _SMAX), log(κ.s_zero), logit(κ.s_end / _SMAX))
function _unit_logit(s::ContinuousShape, _, κ)
    u = map(k -> logit((k - s.lower) / (s.upper - s.lower)), s.shared ? κ[1:1] : κ)
    return u
end
