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

"""
    fit(model::WaveModel, wave::AbstractWave; rng = Random.default_rng(), progress = false)

Sample the posterior of the wave's shape with `model.nchains` chains of `model.ndraws` draws (threaded
when Julia has several threads) and return a [`WavePosterior`](@ref).

Fit several waves by broadcasting, `fit.(model, waves.past)`; a model and a wave broadcast as scalars.
"""
function fit(m::WaveModel, w::AbstractWave; rng::AbstractRNG = Random.default_rng(),
        progress::Bool = false)
    tm = turing_model(m, w)
    ensemble = Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial()
    init = [_initial(rng, tm) for _ in 1:(m.nchains)]
    chain = sample(
        rng, tm, m.sampler, ensemble, m.ndraws, m.nchains; initial_params = init, progress,
        verbose = false)
    R = Array(returned(tm, chain))
    draws = map(r -> WaveParams(r.A_peak, r.A_trough, r.Δ, r.κ), R)
    retcode, divergences = _convergence(m, R, chain)
    stats = (; divergences, ndraws = m.ndraws, nchains = m.nchains)
    residual_params = _sampled_l(m.residual) ? map(r -> (ϵ = r.ϵ, l = r.l), R) :
                      m.residual isa GPResidual ? map(r -> (ϵ = r.ϵ, l = m.residual.l), R) :
                      map(r -> (ϵ = r.ϵ,), R)
    return WavePosterior(m, w, retcode, stats, chain, draws, residual_params)
end

# Start a chain at the most probable of `k` prior draws. Turing's default, uniform(-2, 2) in the
# unconstrained space, puts the durations at days, and a single prior draw can land in a poor basin that a
# peaked (GP) likelihood does not let the chain leave.
function _initial(rng, tm; k = 20)
    draws = [rand(rng, tm) for _ in 1:k]
    lp = map(x -> logjoint(tm, x), draws)
    return InitFromParams(draws[argmax(replace(lp, NaN => -Inf))])
end

# Diagnose the sampled coordinates on an unbounded scale: logs, and the logit of a continuous κ.
function _convergence(m::WaveModel, R::AbstractMatrix, chain)
    κs = m.shape isa ContinuousShape
    ls = _sampled_l(m.residual)
    Q = Array{Float64}(undef, size(R)..., 7 + ls + κs)
    for j in axes(R, 2), i in axes(R, 1)

        r = R[i, j]
        q = log.((r.A_peak, r.A_trough, r.Δ..., r.ϵ, (ls ? (r.l,) : ())...))
        Q[i, j, :] .= κs ? (q..., _unit_logit(m.shape, r.κ)) : q
    end
    rh = rhat(Q)
    divergences = Int(sum(chain[:numerical_error]))
    retcode = divergences > 0 ? :Divergent : maximum(rh) > 1.01 ? :Unconverged : :Success
    retcode === :Success ||
        @debug "Wave fit did not converge cleanly" retcode divergences rh
    return retcode, divergences
end

_unit_logit(s::ContinuousShape, κ) = logit((κ - s.lower) / (s.upper - s.lower))
