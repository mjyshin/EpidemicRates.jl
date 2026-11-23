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
"""
function fit(m::WaveModel, w::AbstractWave; rng::AbstractRNG = Random.default_rng(),
        progress::Bool = false)
    tm = turing_model(m, w)
    ensemble = Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial()
    chain = sample(rng, tm, m.sampler, ensemble, m.ndraws, m.nchains; progress, verbose = false)
    R = Array(returned(tm, chain))
    draws = map(r -> _draw(rng, m.amplitudes, r), vec(R))
    weights = m.shape isa DiscreteShape ? mean(softmax(r.lw) for r in R) : nothing
    info = _diagnostics(m, R, chain)
    return WavePosterior(m, w, draws, [r.ϵ for r in vec(R)], weights, chain, info)
end

function _draw(rng, amplitudes, r)
    k = length(r.lw) == 1 ? 1 : rand(rng, Categorical(softmax(r.lw)))
    κ = r.κs[k]
    A_peak, A_trough = _amplitudes(amplitudes, r.a, r.Δ, κ)
    return WaveParams(A_peak, A_trough, r.Δ, κ)
end

# Diagnose the sampled coordinates on an unbounded scale: logs, and the logit of a continuous κ.
function _diagnostics(m::WaveModel, R::AbstractMatrix, chain)
    κname = m.shape isa ContinuousShape ? (:κ,) : ()
    names = (coord_names(m.amplitudes)..., _DURATIONS..., :ϵ, κname...)
    Q = Array{Float64}(undef, size(R)..., length(names))
    for j in axes(R, 2), i in axes(R, 1)
        r = R[i, j]
        q = log.((values(r.a)..., r.Δ..., r.ϵ))
        Q[i, j, :] .= isempty(κname) ? q : (q..., _unit_logit(m.shape, only(r.κs)))
    end
    rh = NamedTuple{names}(Tuple(rhat(Q)))
    es = NamedTuple{names}(Tuple(ess(Q; kind = :bulk)))
    divergences = Int(sum(chain[:numerical_error]))
    retcode = divergences > 0 ? :Divergent : maximum(rh) > 1.01 ? :Unconverged : :Success
    retcode === :Success || @debug "Wave fit did not converge cleanly" retcode divergences rh
    return (; retcode, rhat = rh, ess = es, divergences, ndraws = m.ndraws, nchains = m.nchains)
end

_unit_logit(s::ContinuousShape, κ) = logit((κ - s.lower) / (s.upper - s.lower))
