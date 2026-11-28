# Recovery, coverage and convergence, on fits large enough for them. Run after changing the inference.

using Distributions: logpdf

# A wave whose rates carry no information, so the posterior is the (censored) prior.
function flat(::Type{CurrentWave}; tlast)
    CurrentWave([0.0, 0.01], [0.0, 1.0]; tlast, growth_rate_std = 1e3)
end
flat(::Type{PastWave}; T) = PastWave([0.0, 0.01], [0.0, 1.0]; T, growth_rate_std = 1e3)

function prior_only(marg, wave; rng = Xoshiro(1))
    prior = IndependentPrior((; A_peak = ln(0.04, 0.3), A_trough = ln(0.04, 0.3), marg...,
        ϵ = ln(0.002, 0.3)))
    return fit(WaveModel(; shape = 1, prior, ndraws = 2000, nchains = 4), wave; rng)
end

@testset "censoring: a current wave conditions on T > tlast" begin
    rng = Xoshiro(2)
    N = 2_000_000
    tlast = 70.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in keys(m)]
    keep = sum(Δ) .> tlast
    post = prior_only(m, flat(CurrentWave; tlast))
    @test post.retcode === :Success
    @test mean(post[:T_zero]) ≈ mean((Δ[1] .+ Δ[2])[keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(sum(Δ)[keep]) rtol = 0.02
end

@testset "a past wave conditions on its observed T" begin
    rng = Xoshiro(3)
    N = 2_000_000
    T = 65.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in (:Δ1, :Δ2, :Δ3)]
    rest = T .- sum(Δ)
    w = [r > 0 ? exp(logpdf(m.Δ4, r)) : 0.0 for r in rest]
    post = prior_only(m, flat(PastWave; T))
    @test all(≈(T), post[:T])
    @test mean(post[:T_zero]) ≈ sum(w .* (Δ[1] .+ Δ[2])) / sum(w) rtol = 0.02
end

@testset "recovery on a past wave" begin
    t, r = synthetic(θtrue, 64)
    w = PastWave(r, t; T = 65)
    for shape in (ContinuousShape(), 1)
        post = fit(WaveModel(; shape), w; rng = Xoshiro(5))
        @test post.retcode === :Success
        @test covers(post[:T_zero], 39)
        shape == 1 && @test covers(post[:A_peak], 0.045)
        @test all(>(50), filter(!isnan, collect(ess(post))))
    end
end

@testset "prior from past waves, then a current wave" begin
    past = map(1:3) do i
        θ = WaveParams(; A_peak = 0.045 + 0.003i, A_trough = 0.043, T_peak = 19 + i,
            T_zero = 38 + i, T_trough = 54, T = 64 + 2i)
        t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(10 + i))
        fit(WaveModel(; ndraws = 500), PastWave(r, t; T = duration(θ)); rng = Xoshiro(i))
    end
    prior = fit(IndependentPrior(), past)
    κs = reduce(vcat, [p[:κ] for p in past])
    @test std(prior.marginals.κ) ≈ std(κs) rtol = 0.1

    t, r = synthetic(θtrue, 30; rng = Xoshiro(20))
    logx = log(100) .+ logincidence.(θtrue, t)
    curr = fit(WaveModel(; prior, ndraws = 500), CurrentWave(r, t; logincidence_mean = logx); rng = Xoshiro(21))
    @test curr.stats.divergences ≤ 2 && maxrhat(curr) ≤ 1.01
    @test covers(curr[:T_zero], 39)

    # The forecast covers the truth, and so does its incidence peak.
    fc = predict(curr, 0:90; rng = Xoshiro(64))
    within = fc.t .≤ 65
    truth = log(100) .+ logincidence.(θtrue, fc.t[within])
    @test all(quantile(fc, 0.025).logincidence[within] .≤ truth .≤
              quantile(fc, 0.975).logincidence[within])
    @test covers(fc.incidence_peak.time, 39)
end

@testset "a GP residual: the lengthscale recovered, ϵ sampled" begin
    rng = Xoshiro(80)
    waves = [gp_wave(WaveParams(θtrue; A_peak = 0.04 + 0.005k, T = 70 + 5k), rng)
             for k in 1:4]
    white = fit.(WaveModel(; ndraws = 300, nchains = 2), waves; rng = Xoshiro(81))
    r = fit(GPResidual(), white)
    @test 0.5ψtrue.l < r.l < 2ψtrue.l

    # The residual can hide the trough, so its posterior has a long tail that mixes slowly.
    posts = fit.(WaveModel(; residual = r), waves; rng = Xoshiro(82))
    @test all(mixed, posts)
    @test all(p -> 0.5ψtrue.ϵ < median(vec(p[:ϵ])) < 2ψtrue.ϵ, posts)
    @test covers(posts[1][:T_zero], 39)
    @test 0.5ψtrue.l < fit(GPResidual(), posts).l < 2ψtrue.l
end
