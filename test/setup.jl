# Shared helpers and fixtures. The fixtures are small fits (100 draws × 2 chains), made once and reused by
# the Core tests, which check that the pieces fit together; the Statistical tests make their own, larger fits.

using Dates: Dates, Date, DateTime, Day
using Distributions: Beta, LogNormal
using KernelFunctions: Matern52Kernel, kernelmatrix, with_lengthscale
using LinearAlgebra: I, cholesky
using RecipesBase: RecipesBase
using Random: Xoshiro, randn
using Statistics: mean, median, quantile, std

function covers(x, truth; p = 0.95)
    quantile(vec(x), (1 - p) / 2) ≤ truth ≤ quantile(vec(x), (1 + p) / 2)
end
ln(m, s) = LogNormal(log(m), s)
maxrhat(post) = maximum(filter(!isnan, collect(rhat(post))))
mixed(p) = p.stats.divergences ≤ 5 && maxrhat(p) ≤ 1.05

const θtrue = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39,
    T_trough = 54, T = 65)

function synthetic(θ, tmax; σ = 0.002, rng = Xoshiro(4))
    t = 0.0:1.0:tmax
    return t, growth_rate.(θ, t) .+ σ .* randn(rng, length(t))
end

# A wave plus a Matérn-5/2 residual drawn with ψtrue, observed with a small real-time error.
const ψtrue = (ϵ = 0.004, l = 6.0)
function gp_wave(θ, rng; s = 1e-4)
    t = collect(0.0:1.0:(duration(θ) - 1))
    K = ψtrue.ϵ^2 .* kernelmatrix(with_lengthscale(Matern52Kernel(), ψtrue.l), t)
    f = cholesky(K + 1e-12I).L * randn(rng, length(t))
    return PastWave(
        growth_rate.(θ, t) .+ f .+ s .* randn(rng, length(t)), t; T = duration(θ),
        growth_rate_std = s)
end

# A posterior with given draws, for tests that need exact draws rather than a fit.
function fixed_posterior(model, wave, θ, ψ; n = 4000)
    return WavePosterior(
        model, wave, :Success, (divergences = 0, ndraws = n, nchains = 1), nothing,
        fill(θ, n, 1), fill(ψ, n, 1))
end

# A posterior with its wave replaced, for tests that need other data on the same draws.
function with_wave(p, w)
    WavePosterior(
        p.model, w, p.retcode, p.stats, p.chain, p.wave_params, p.residual_params)
end

# Plots defines this; recipes are applied here without it.
RecipesBase.is_key_supported(::Symbol) = true

# The series of a recipe, with nested recipes (the data, the trajectories, the default quantity of a forecast
# or a wave) expanded as Plots would, and their labels.
const _NESTED = Union{EpidemicRates._DataPlot, EpidemicRates._Trajectories, EpidemicRates._Axes,
    EpidemicRates._WaveClock, WaveForecast, EpidemicRates.AbstractWave}
function recipe(d::AbstractDict, x...)
    nested(s) = any(a -> a isa _NESTED, s.args)
    expand(s) = nested(s) ? recipe(copy(s.plotattributes), s.args...) : [s]
    return reduce(vcat, expand.(RecipesBase.apply_recipe(d, x...)); init = Any[])
end
recipe(x...; kwargs...) = recipe(Dict{Symbol, Any}(kwargs), x...)
labels(series) = [get(s.plotattributes, :label, nothing) for s in series]

## Fixtures ##

const SMALL = (ndraws = 100, nchains = 2)

const PAST3 = map(1:3) do i
    θ = WaveParams(θtrue; A_peak = 0.045 + 0.003i, T_peak = 19 + i, T = 64 + 2i)
    t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(50 + i))
    PastWave(r, t; T = duration(θ), logincidence_mean = log(100) .+ cumsum(r),
        logincidence_std = 0.05)
end
const PAST3_POSTS = fit.(WaveModel(), PAST3; SMALL..., rng = Xoshiro(61))
const PRIOR3 = fit(IndependentPrior(), PAST3_POSTS)

# The current wave of θtrue observed to day 30, with its log incidence.
const T30, R30 = synthetic(θtrue, 30; rng = Xoshiro(62))
const LOGX30 = log(100) .+ logincidence.(θtrue, T30)
const CURR = fit(WaveModel(; prior = DefaultPrior(; duration = 65)),
    CurrentWave(R30, T30; logincidence_mean = LOGX30, logincidence_std = 0.05); SMALL..., rng = Xoshiro(63))
# The same with the prior from past waves and no log incidence on the wave.
const CURR_PRIOR = fit(WaveModel(; prior = PRIOR3), CurrentWave(R30, T30); SMALL..., rng = Xoshiro(64))
