using Distributions: MvNormal, logpdf
using KernelFunctions: Matern52Kernel, kernelmatrix, with_lengthscale
using LinearAlgebra: Diagonal, I, cholesky
using Random: Xoshiro, randn
using RecipesBase: RecipesBase
using Statistics: mean, median, std

const ψtrue = (ϵ = 0.004, l = 6.0)

mixed(p) = p.stats.divergences ≤ 5 && maximum(filter(!isnan, collect(rhat(p)))) ≤ 1.05

# A wave plus a Matérn-5/2 residual drawn with ψtrue, observed with a small real-time error.
function gp_wave(θ, rng; s = 1e-4)
    t = collect(0.0:1.0:(duration(θ) - 1))
    K = ψtrue.ϵ^2 .* kernelmatrix(with_lengthscale(Matern52Kernel(), ψtrue.l), t)
    f = cholesky(K + 1e-12I).L * randn(rng, length(t))
    return PastWave(growth_rate.(θ, t) .+ f .+ s .* randn(rng, length(t)), t; T = duration(θ),
        rate_std = s)
end

@testset "GPResidual validation" begin
    @test GPResidual().kernel isa Matern52Kernel && isnothing(GPResidual().l)
    @test_throws DomainError GPResidual(; l = 0)
    w = PastWave(growth_rate.(θtrue, 0:64), 0:64; T = 65)
    @test_throws ArgumentError fit(WaveModel(; residual = GPResidual()), w)
    @test WaveModel(WaveModel(); residual = GPResidual(; l = 1)).residual.l == 1
    @test sprint(show, GPResidual(; l = 6)) isa String
end

@testset "both residuals have the multivariate normal likelihood" begin
    t = collect(0.0:2.0:60.0)
    w = CurrentWave(growth_rate.(θtrue, t) .+ 0.003 .* sin.(t ./ 4), t; rate_std = 0.001,
        rate_bias = 0.0005)
    θ = WaveParams(θtrue; A_peak = 0.05, κ = 0.6)
    a = (A_peak = θ.A_peak, A_trough = θ.A_trough)
    μ = growth_rate.(θ, t) .+ w.rate_bias
    D = Diagonal(EpiRates._error_variance(w))
    loglik(S, ϵ) = EpiRates._loglik(w, Amplitudes(), a, θ.Δ, θ.κ, ϵ, S)
    for ϵ in (0.001, 0.005)
        K = kernelmatrix(with_lengthscale(Matern52Kernel(), 5.0), t)
        S = EpiRates._spectral(GPResidual(; l = 5.0), w)
        @test loglik(S, ϵ) ≈ logpdf(MvNormal(μ, ϵ^2 .* K + D), w.rate_mean)
        white = EpiRates._spectral(WhiteResidual(), w)
        @test loglik(white, ϵ) ≈ logpdf(MvNormal(μ, ϵ^2 * I + D), w.rate_mean)
        @test loglik(white, ϵ) ≈ loglik(nothing, ϵ) rtol = 1e-8
    end
end

@testset "the lengthscale by marginal likelihood; ϵ sampled" begin
    rng = Xoshiro(80)
    waves = [gp_wave(WaveParams(θtrue; A_peak = 0.04 + 0.005k, T = 70 + 5k), rng) for k in 1:4]
    white = fit.(WaveModel(; ndraws = 300, nchains = 2), waves; rng = Xoshiro(81))
    r = fit(GPResidual(), white)
    @test 0.5ψtrue.l < r.l < 2ψtrue.l

    # The residual can hide the trough, so its posterior has a long tail that mixes slowly.
    model = WaveModel(; residual = r)
    posts = fit.(model, waves; rng = Xoshiro(82))
    @test all(mixed, posts)
    @test all(p -> 0.5ψtrue.ϵ < median(vec(p[:ϵ])) < 2ψtrue.ϵ, posts)
    @test covers(posts[1][:T_zero], 39)
    @test 0.5ψtrue.l < fit(GPResidual(), posts).l < 2ψtrue.l

    prior = fit(IndependentPrior(), posts)
    @test haskey(prior.marginals, :ϵ)
    w = gp_wave(θtrue, Xoshiro(83))
    curr = CurrentWave(w.rate_mean[1:31], w.t[1:31]; rate_std = w.rate_std[1:31])
    @test mixed(fit(WaveModel(model; prior = prior), curr; rng = Xoshiro(84)))
end

@testset "the residual conditioned on a wave" begin
    t = collect(0.0:1.0:40.0)
    bump = 0.004 .* exp.(-((t .- 20) ./ 6) .^ 2)
    w = CurrentWave(growth_rate.(θtrue, t) .+ bump, t; rate_std = 1e-5)
    n = 4000
    for r in (GPResidual(; l = 5.0), WhiteResidual())
        model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65))
        post = WavePosterior(model, w, :Success, (divergences = 0, ndraws = n, nchains = 1), nothing,
            fill(θtrue, n, 1), fill(0.004, n, 1), nothing)
        F = EpiRates._residual_paths(Xoshiro(85), r, post, [t; 120.0])
        @test vec(mean(F[:, 1:(end - 1)]; dims = 1)) ≈ bump rtol = 0.01
        @test abs(mean(F[:, end])) < 4 * 0.004 / sqrt(n)
        @test std(F[:, end]) ≈ 0.004 rtol = 0.05
    end
end

@testset "forecasts with a residual" begin
    rng = Xoshiro(86)
    w = gp_wave(θtrue, rng)
    t = w.t[1:31]
    logx = log(100) .+ log_incidence.(θtrue, t)
    for r in (GPResidual(; ψtrue.l), WhiteResidual())
        model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65), ndraws = 300,
            nchains = 2)
        wave = CurrentWave(w.rate_mean[1:31], t; rate_std = w.rate_std[1:31])
        curr = fit(model, wave; rng = Xoshiro(87))
        fc = predict(curr, -7:40; log_incidence_mean = logx, nextwave = nothing, rng = Xoshiro(88))
        @test all(≈(logx[end - 7]), fc[:log_incidence][:, 1])
        lx, rt = fc[:log_incidence], fc[:rate]

        # The wave is integrated exactly and the residual by the trapezoid rule (on these daily times).
        θs = vec(curr.draws)
        f = rt .- [growth_rate(θ, s) for θ in θs, s in fc.t]
        Δwave = diff([log_incidence(θ, s) for θ in θs, s in fc.t]; dims = 2)
        @test all(isapprox.(diff(lx; dims = 2) .- Δwave, (f[:, 1:(end - 1)] .+ f[:, 2:end]) ./ 2;
            atol = 1e-10))
        @test std(f[:, end]) > 0.5 * median(vec(curr[:ϵ]))   # far from the data: the residual's spread

        pk = incidence_peak(fc)
        inside = .!isnan.(pk.time) .& (pk.time .< last(fc.t)) .& (pk.time .!= fc.observed.time)
        @test count(inside) > 300
        highest(d) = (span = fc.t .≤ duration(θs[d]); fc.t[span][argmax(lx[d, span])])
        @test all(d -> abs(pk.time[d] - highest(d)) ≤ 1, findall(inside))   # within each draw's wave

        mean_only = predict(curr, -7:40; log_incidence_mean = logx, nextwave = nothing,
            residual = false)
        @test mean_only[:rate] ≈ [growth_rate(θ, s) for θ in θs, s in fc.t]

        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), curr)
        @test count(x -> get(x.plotattributes, :label, "") == "Estimate", series) == 1
        smooth = RecipesBase.apply_recipe(Dict{Symbol, Any}(:residual => false), curr)
        estimate = only(filter(x -> get(x.plotattributes, :label, "") == "Estimate", smooth))
        tg, med = estimate.args
        @test length(tg) == 200 && med ≈ [median([growth_rate(θ, s) for θ in θs]) for s in tg]
    end
end
