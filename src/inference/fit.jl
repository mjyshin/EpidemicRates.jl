## Model ##

"""
    WaveModel(shape = FourPhase(); prior = DefaultPrior(), sampler = NUTS(0.8), ndraws = 1000,
              nchains = 4)
    WaveModel(model::WaveModel; kwargs...)

A [`FourPhase`](@ref) shape with its prior and the sampler settings, fitted to a wave with
`fit(model, wave)`. The second form copies `model` and replaces the given fields.
"""
struct WaveModel{S <: FourPhase, P <: AbstractWavePrior, A}
    shape::S
    prior::P
    sampler::A
    ndraws::Int
    nchains::Int
    function WaveModel(shape::FourPhase = FourPhase(); prior::AbstractWavePrior = DefaultPrior(),
            sampler = NUTS(0.8), ndraws::Integer = 1000, nchains::Integer = 4)
        ndraws > 0 || throw(DomainError(ndraws, "ndraws must be positive."))
        nchains > 0 || throw(DomainError(nchains, "nchains must be positive."))
        return new{typeof(shape), typeof(prior), typeof(sampler)}(
            shape, prior, sampler, ndraws, nchains)
    end
end

function WaveModel(m::WaveModel; shape = m.shape, prior = m.prior, sampler = m.sampler,
        ndraws = m.ndraws, nchains = m.nchains)
    return WaveModel(shape; prior, sampler, ndraws, nchains)
end

"""
    turing_model(model::WaveModel, wave::AbstractWave)

Return the DynamicPPL model that `fit` samples, for use with `condition`, `fix`, `predict` or another
sampler.
"""
function turing_model(m::WaveModel, w::AbstractWave)
    return _wavemodel(w, m.shape, marginals(m.prior, m.shape, w))
end

## Fit ##

"""
    fit(model::WaveModel, wave::AbstractWave; rng = Random.default_rng(), progress = false)

Sample the posterior of the wave's shape with `model.nchains` chains of `model.ndraws` draws (threaded
when Julia has several threads) and return a [`WavePosterior`](@ref). For a [`ShapeGrid`](@ref), each
draw's `κ` is drawn from its conditional weights.
"""
function fit(m::WaveModel, w::AbstractWave; rng::AbstractRNG = Random.default_rng(),
        progress::Bool = false)
    tm = turing_model(m, w)
    ensemble = Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial()
    chain = sample(rng, tm, m.sampler, ensemble, m.ndraws, m.nchains; progress, verbose = false)
    R = Array(returned(tm, chain))
    draws = map(r -> _draw(rng, m.shape, r), vec(R))
    weights = m.shape.κ isa ShapeGrid ? mean(softmax(r.lw) for r in R) : nothing
    info = _diagnostics(m, R, chain)
    return WavePosterior(m, w, draws, [r.ϵ for r in vec(R)], weights, chain, info)
end

function _draw(rng, shape, r)
    k = length(r.lw) == 1 ? 1 : rand(rng, Categorical(softmax(r.lw)))
    κ = r.κs[k]
    A_peak, A_trough = _amplitudes(shape.amplitudes, r.a, r.Δ, κ)
    return WaveParams(A_peak, A_trough, r.Δ, κ)
end

function _diagnostics(m::WaveModel, R::AbstractMatrix, chain)
    names = (coord_names(m.shape.amplitudes)..., _DURATIONS..., :ϵ)
    Q = Array{Float64}(undef, size(R)..., length(names))
    for j in axes(R, 2), i in axes(R, 1)
        r = R[i, j]
        Q[i, j, :] .= log.((values(r.a)..., r.Δ..., r.ϵ))
    end
    rh = NamedTuple{names}(Tuple(rhat(Q)))
    es = NamedTuple{names}(Tuple(ess(Q; kind = :bulk)))
    divergences = Int(sum(chain[:numerical_error]))
    retcode = divergences > 0 ? :Divergent : maximum(rh) > 1.01 ? :Unconverged : :Success
    retcode === :Success || @debug "Wave fit did not converge cleanly" retcode divergences rh
    return (; retcode, rhat = rh, ess = es, divergences, ndraws = m.ndraws, nchains = m.nchains)
end
