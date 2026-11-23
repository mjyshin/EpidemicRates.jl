using Distributions: MvNormal, logpdf
using KernelFunctions: kernelmatrix
using LinearAlgebra: I, cholesky
using Random: Xoshiro, randn
using RecipesBase: RecipesBase
using Statistics: mean, std

const ψtrue = (ϵ = 0.004, l = 6.0)

# A wave plus a Matérn-5/2 residual drawn with ψtrue, observed with a small real-time error.
mixed(p) = p.stats.divergences ≤ 5 && maximum(filter(!isnan, collect(rhat(p)))) ≤ 1.05
function gp_wave(θ, rng; s = 1e-4)
    t = collect(0.0:1.0:(duration(θ) - 1))
    K = kernelmatrix(EpiRates._scaled(GPResidual(; ψtrue...)), t)
    f = cholesky(K + 1e-10I).L * randn(rng, length(t))
    return PastWave(growth_rate.(θ, t) .+ f .+ s .* randn(rng, length(t)), t; T = duration(θ),
        rate_std = s)
end

@testset "GPResidual validation" begin
    @test GPResidual().kernel isa EpiRates.Matern52Kernel && isnothing(GPResidual().ϵ)
    @test_throws DomainError GPResidual(; ϵ = -1)
    @test_throws DomainError GPResidual(; l = 0)
    w = PastWave(growth_rate.(θtrue, 0:64), 0:64; T = 65)
    @test_throws ArgumentError fit(WaveModel(; residual = GPResidual()), w)
    @test WaveModel(WaveModel(); residual = GPResidual(; ϵ = 1, l = 1)).residual.l == 1
    @test sprint(show, GPResidual(; ϵ = 0.004, l = 6)) isa String
end

@testset "the GP likelihood is the multivariate normal density" begin
    r = GPResidual(; ϵ = 0.005, l = 5.0)
    t = collect(0.0:2.0:60.0)
    w = CurrentWave(growth_rate.(θtrue, t) .+ 0.003 .* sin.(t ./ 4), t; rate_std = 0.001,
        rate_bias = 0.0005)
    L = EpiRates._factor(r, w)
    θ = WaveParams(θtrue; A_peak = 0.05, κ = 0.6)
    a = (A_peak = θ.A_peak, A_trough = θ.A_trough)
    μ = growth_rate.(θ, t) .+ w.rate_bias
    Σ = Matrix(EpiRates._covariance(r, w))
    loglik = EpiRates._loglik(w, Amplitudes(), a, θ.Δ, θ.κ, r.ϵ, L)
    @test loglik ≈ logpdf(MvNormal(μ, Σ), w.rate_mean)
end

@testset "ϵ and l by marginal likelihood" begin
    rng = Xoshiro(80)
    waves = [gp_wave(WaveParams(θtrue; A_peak = 0.04 + 0.005k, T = 70 + 5k), rng) for k in 1:4]
    white = fit.(WaveModel(; ndraws = 300, nchains = 2), waves; rng = Xoshiro(81))
    r = fit(GPResidual(), white)
    @test 0.5ψtrue.ϵ < r.ϵ < 2ψtrue.ϵ && 0.5ψtrue.l < r.l < 2ψtrue.l

    # The residual can hide the trough, so its posterior has a long tail that mixes slowly.
    model = WaveModel(; residual = r)
    posts = fit.(model, waves; rng = Xoshiro(82))
    @test all(mixed, posts)
    @test all(p -> all(==(r.ϵ), p[:ϵ]) && isnan(rhat(p).ϵ), posts)
    @test covers(posts[1][:T_zero], 39)
    r2 = fit(GPResidual(), posts)
    @test 0.5ψtrue.ϵ < r2.ϵ < 2ψtrue.ϵ && 0.5ψtrue.l < r2.l < 2ψtrue.l

    prior = fit(IndependentPrior(), posts)
    @test !haskey(prior.marginals, :ϵ)
    w = gp_wave(θtrue, Xoshiro(83))
    curr = CurrentWave(w.rate_mean[1:31], w.t[1:31]; rate_std = w.rate_std[1:31])
    @test mixed(fit(WaveModel(model; prior = prior), curr; rng = Xoshiro(84)))
    @test_throws ArgumentError fit(WaveModel(; prior = prior), curr)
end

@testset "the residual conditioned on a wave" begin
    r = GPResidual(; ϵ = 0.004, l = 5.0)
    t = collect(0.0:1.0:40.0)
    bump = 0.004 .* exp.(-((t .- 20) ./ 6) .^ 2)
    w = CurrentWave(growth_rate.(θtrue, t) .+ bump, t; rate_std = 1e-5)
    model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65))
    n = 4000
    post = WavePosterior(model, w, :Success, (divergences = 0, ndraws = n, nchains = 1), nothing,
        fill(θtrue, n, 1), fill(r.ϵ, n, 1), nothing)
    g = [t; 120.0]
    F = EpiRates._residual_paths(Xoshiro(85), r, post, g)
    @test vec(mean(F[:, 1:(end - 1)]; dims = 1)) ≈ bump atol = 2e-5
    @test abs(mean(F[:, end])) < 4r.ϵ / sqrt(n)
    @test std(F[:, end]) ≈ r.ϵ rtol = 0.05
end

@testset "forecasts with a GP residual" begin
    rng = Xoshiro(86)
    r = GPResidual(; ψtrue...)
    w = gp_wave(θtrue, rng)
    t = w.t[1:31]
    model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65), ndraws = 300, nchains = 2)
    curr = fit(model, CurrentWave(w.rate_mean[1:31], t; rate_std = w.rate_std[1:31]); rng = Xoshiro(87))
    logx = log(100) .+ log_incidence.(θtrue, t)
    fc = predict(curr, -7:40; log_incidence_mean = logx, nextwave = nothing, rng = Xoshiro(88))
    @test all(≈(logx[end - 7]), fc[:log_incidence][:, 1])
    lx, rt = fc[:log_incidence], fc[:rate]
    # The wave is integrated exactly and the residual by the trapezoid rule (on these daily times).
    θs = vec(curr.draws)
    f = rt .- [growth_rate(θ, s) for θ in θs, s in fc.t]
    Δwave = diff([log_incidence(θ, s) for θ in θs, s in fc.t]; dims = 2)
    @test all(isapprox.(diff(lx; dims = 2) .- Δwave, (f[:, 1:(end - 1)] .+ f[:, 2:end]) ./ 2; atol = 1e-10))
    pk = incidence_peak(fc)
    inside = .!isnan.(pk.time) .& (pk.time .< last(fc.t)) .& (pk.time .!= fc.observed.time)
    @test count(inside) > 300
    @test all(d -> abs(pk.time[d] - fc.t[argmax(lx[d, :])]) ≤ 1, findall(inside))

    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), curr)
    @test count(x -> get(x.plotattributes, :label, "") == "Estimate", series) == 1
end
