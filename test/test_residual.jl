using Distributions: MvNormal, logpdf
using KernelFunctions: ExponentialKernel, Matern32Kernel, SqExponentialKernel
using LinearAlgebra: Diagonal

@testset "GPResidual validation" begin
    @test GPResidual().kernel isa Matern52Kernel && isnothing(GPResidual().l)
    @test_throws DomainError GPResidual(; l = 0)
    @test_throws ArgumentError GPResidual(SqExponentialKernel())          # no state-space form
    @test GPResidual(SqExponentialKernel(); l = 5).l == 5
    @test WaveModel(WaveModel(); residual = GPResidual(; l = 1)).residual.l == 1
    @test sprint(show, GPResidual(; l = 6)) isa String
end

@testset "both residuals have the multivariate normal likelihood" begin
    t = collect(0.0:2.0:60.0)
    w = CurrentWave(
        growth_rate.(θtrue, t) .+ 0.003 .* sin.(t ./ 4), t; growth_rate_std = 0.001,
        growth_rate_bias = 0.0005)
    θ = WaveParams(θtrue; A_peak = 0.05, κ = 0.6)
    a = (A_peak = θ.A_peak, A_trough = θ.A_trough)
    μ = growth_rate.(θ, t) .+ w.growth_rate_bias
    D = Diagonal(EpidemicRates._error_variance(w))
    loglik(S, ϵ) = EpidemicRates._loglik(w, Amplitudes(), a, θ.Δ, θ.κ, ϵ, nothing, S)
    for ϵ in (0.001, 0.005)
        K = kernelmatrix(with_lengthscale(Matern52Kernel(), 5.0), t)
        S = EpidemicRates._spectral(GPResidual(; l = 5.0), w)
        @test loglik(S, ϵ) ≈ logpdf(MvNormal(μ, ϵ^2 .* K + D), w.growth_rate_mean)
        white = EpidemicRates._spectral(WhiteResidual(), w)
        @test loglik(white, ϵ) ≈ logpdf(MvNormal(μ, ϵ^2 * I + D), w.growth_rate_mean)
        @test loglik(white, ϵ) ≈ loglik(nothing, ϵ) rtol = 1e-8
    end
end

@testset "the Kalman filter is the exact GP likelihood" begin
    t = sort!(unique!([collect(0.0:1.0:30.0); [3.5, 10.25, 31.7, 40.0]]))
    e = 0.003 .* sin.(t ./ 4)
    d = collect(range(1e-6, 4e-5; length = length(t)))
    for kernel in (ExponentialKernel(), Matern32Kernel(), Matern52Kernel()),
        (ϵ, l) in ((0.004, 6.0), (0.01, 2.5))

        K = ϵ^2 .* kernelmatrix(with_lengthscale(kernel, l), t) + Diagonal(d)
        @test EpidemicRates._kalman_logdensity(kernel, t, e, d, ϵ, l) ≈
              logpdf(MvNormal(zeros(length(t)), K), e)
    end
end

@testset "the residual conditioned on a wave" begin
    t = collect(0.0:1.0:40.0)
    bump = 0.004 .* exp.(-((t .- 20) ./ 6) .^ 2)
    w = CurrentWave(growth_rate.(θtrue, t) .+ bump, t; growth_rate_std = 1e-5)
    for r in (GPResidual(; l = 5.0), WhiteResidual())
        model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65))
        post = fixed_posterior(model, w, θtrue, r isa GPResidual ? (ϵ = 0.004, l = r.l) :
                                                (ϵ = 0.004,))
        F = EpidemicRates._residual_paths(Xoshiro(85), r, post, [t; 120.0])
        @test vec(mean(F[:, 1:(end - 1)]; dims = 1)) ≈ bump rtol = 0.01
        @test abs(mean(F[:, end])) < 4 * 0.004 / sqrt(4000)
        @test std(F[:, end]) ≈ 0.004 rtol = 0.05
    end

    # Forward filtering, backward sampling draws the same conditional GP as pathwise conditioning.
    t = collect(0.0:1.0:30.0)
    w = CurrentWave(growth_rate.(θtrue, t) .+ 0.004 .* sin.(t ./ 5), t; growth_rate_std = 2e-4)
    g = [5.5, 20.0, 30.0, 34.0, 60.0]
    paths = map((GPResidual(; l = 6.0), GPResidual())) do r
        model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65))
        EpidemicRates._residual_paths(
            Xoshiro(90), r, fixed_posterior(model, w, θtrue, (
                ϵ = 0.004, l = 6.0)), g)
    end
    @test vec(mean(paths[1]; dims = 1)) ≈ vec(mean(paths[2]; dims = 1)) atol = 3e-4
    @test vec(std(paths[1]; dims = 1)) ≈ vec(std(paths[2]; dims = 1)) rtol = 0.08
end

@testset "forecasts with a residual" begin
    w = gp_wave(θtrue, Xoshiro(86))
    t = w.t[1:31]
    logx = log(100) .+ logincidence.(θtrue, t)
    wave = CurrentWave(
        w.growth_rate_mean[1:31], t; growth_rate_std = w.growth_rate_std[1:31],
        logincidence_mean = logx)
    for r in (GPResidual(; ψtrue.l), WhiteResidual())
        model = WaveModel(; residual = r, prior = DefaultPrior(; duration = 65), SMALL...)
        curr = fit(model, wave; rng = Xoshiro(87))
        fc = predict(curr, -7:40; nextwave = nothing, rng = Xoshiro(88))
        @test all(≈(logx[end - 7]), fc.logincidence[:, 1])

        # The wave is integrated exactly and the residual by the trapezoid rule (on these daily times).
        θs = vec(curr.wave_params)
        f = fc.growth_rate .- [growth_rate(θ, s) for θ in θs, s in fc.t]
        Δwave = diff([logincidence(θ, s) for θ in θs, s in fc.t]; dims = 2)
        @test all(isapprox.(diff(fc.logincidence; dims = 2) .- Δwave,
            (f[:, 1:(end - 1)] .+ f[:, 2:end]) ./ 2;
            atol = 1e-10))
        @test std(f[:, end]) > 0.5 * median(vec(curr[:ϵ]))   # far from the data: the residual's spread

        # A draw's own peak is the highest point of its trajectory within its wave.
        pk = fc.incidence_peak
        observed = EpidemicRates._observed_peak(fc.wave).time
        inside = .!isnan.(pk.time) .& (pk.time .< last(fc.t)) .& (pk.time .!= observed)
        highest(d) = (
            span = fc.t .≤ duration(θs[d]); fc.t[span][argmax(fc.logincidence[d, span])])
        @test count(inside) > 100 &&
              all(d -> abs(pk.time[d] - highest(d)) ≤ 1, findall(inside))

        mean_only = predict(curr, -7:40; nextwave = nothing, residual = false)
        @test mean_only.growth_rate ≈ [growth_rate(θ, s) for θ in θs, s in fc.t]
    end
end

@testset "a lengthscale by marginal likelihood, or sampled" begin
    r = fit(GPResidual(), PAST3_POSTS)
    @test r isa GPResidual && 0 < r.l < 100
    @test fit(GPResidual(SqExponentialKernel(); l = 5), PAST3_POSTS[1:1]).l > 0
    @test_throws ArgumentError fit(GPResidual(), WavePosterior[])

    # Sampled: l is a quantity of the posterior, learned by the prior, drawn in forecasts.
    model = WaveModel(; residual = GPResidual(), SMALL...)
    posts = fit.(model, PAST3[1:2]; rng = Xoshiro(92))
    @test all(p -> :l in keys(p) && all(>(0), p[:l]), posts)
    @test haskey(median(posts[1]), :l) && haskey(rand(posts[1]), :l) &&
          :l in summarystats(posts[1]).name
    @test haskey(first(posts[1].residual_params), :l)
    prior = fit(IndependentPrior(), posts)
    @test haskey(prior.marginals, :l) && haskey(prior.marginals, :ϵ)
    curr = fit(WaveModel(model; prior), CURR.wave; rng = Xoshiro(94))
    @test length(unique(curr[:l])) > 20 && all(isfinite, curr[:l])
    @test all(isfinite, predict(curr, -7:30; nextwave = nothing, rng = Xoshiro(95)).incidence)
end
