## Turing model ##

"""
    turing_model(model::WaveModel, wave::AbstractWave)

Return the DynamicPPL model that `fit` samples, for use with `condition`, `fix`, `predict` or another
sampler.
"""
function turing_model(m::WaveModel, w::AbstractWave)
    return _wavemodel(w, m, marginals(m.prior, m, w))
end

## Fit ##

"""
    fit(model::WaveModel, wave::AbstractWave; rng = Random.default_rng(), progress = false)

Sample the posterior of the wave's shape with `model.nchains` chains of `model.ndraws` draws (threaded
when Julia has several threads) and return a [`WavePosterior`](@ref). For a [`DiscreteShape`](@ref),
each draw's `κ` is drawn from its conditional weights.

Fit several waves by broadcasting, `fit.(model, waves.past)`; a model and a wave broadcast as scalars.
"""
function fit(m::WaveModel, w::AbstractWave; rng::AbstractRNG = Random.default_rng(),
        progress::Bool = false)
    tm = turing_model(m, w)
    ensemble = Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial()
    chain = sample(rng, tm, m.sampler, ensemble, m.ndraws, m.nchains; progress, verbose = false)
    R = Array(returned(tm, chain))
    draws = map(r -> _draw(rng, m.amplitudes, r), R)
    weights = m.shape isa DiscreteShape ? mean(softmax(r.lw) for r in R) : nothing
    retcode, divergences = _convergence(m, R, chain)
    stats = (; divergences, ndraws = m.ndraws, nchains = m.nchains)
    return WavePosterior(m, w, retcode, stats, chain, draws, map(r -> r.ϵ, R), weights)
end

function _draw(rng, amplitudes, r)
    k = length(r.lw) == 1 ? 1 : rand(rng, Categorical(softmax(r.lw)))
    κ = r.κs[k]
    A_peak, A_trough = _amplitudes(amplitudes, r.a, r.Δ, κ)
    return WaveParams(A_peak, A_trough, r.Δ, κ)
end

# Diagnose the sampled coordinates on an unbounded scale: logs, and the logit of a continuous κ.
function _convergence(m::WaveModel, R::AbstractMatrix, chain)
    κs = m.shape isa ContinuousShape
    Q = Array{Float64}(undef, size(R)..., length(coord_names(m.amplitudes)) + 5 + κs)
    for j in axes(R, 2), i in axes(R, 1)
        r = R[i, j]
        q = log.((values(r.a)..., r.Δ..., r.ϵ))
        Q[i, j, :] .= κs ? (q..., _unit_logit(m.shape, only(r.κs))) : q
    end
    rh = rhat(Q)
    divergences = Int(sum(chain[:numerical_error]))
    retcode = divergences > 0 ? :Divergent : maximum(rh) > 1.01 ? :Unconverged : :Success
    retcode === :Success || @debug "Wave fit did not converge cleanly" retcode divergences rh
    return retcode, divergences
end

_unit_logit(s::ContinuousShape, κ) = logit((κ - s.lower) / (s.upper - s.lower))
