# Recovery, coverage and convergence, on fits large enough for them. Run after changing the inference.

# A wave of the default model: the smooth shape with straight ramps before the onset and after the end.
const θsmooth = WaveParams(; A_peak = 0.045, A_trough = 0.043, A_onset = 0.006, A_end = 0.005, T_onset = 8,
    T_peak = 21, T_zero = 39, T_trough = 54, T_end = 66, T = 75, κ = EpidemicRates.Slopes(1.0, 1.3, 1.0),
    ramp = 1)

# A wave whose rates carry no information, so the posterior is the (censored) prior.
flat(::Type{CurrentWave}; tlast) = CurrentWave([0.0, 0.01], [0.0, tlast]; growth_rate_std = 1e3)
flat(::Type{PastWave}; T) = PastWave([0.0, 0.01], [0.0, 1.0]; T, growth_rate_std = 1e3)

function prior_only(marg, wave; rng = Xoshiro(1))
    prior = IndependentPrior((; A_peak = ln(0.04, 0.3), A_trough = ln(0.04, 0.3), marg...,
        ϵ = ln(0.002, 0.3)))
    return fit(WaveModel(; shape = 1, residual = WhiteResidual(), prior, padding = NoPadding()), wave;
        ndraws = 2000, nchains = 4, rng)
end

@testset "censoring: a current wave conditions on T beyond its last observation" begin
    rng = Xoshiro(2)
    N = 2_000_000
    tlast = 70.0

    m = (T = ln(60, 0.4), p_peak = Beta(2, 2), p_zero = Beta(3, 2), p_trough = Beta(2, 2))
    T = rand(rng, m.T, N)
    Tzero = rand(rng, m.p_zero, N) .* T
    keep = T .> tlast
    post = prior_only(m, flat(CurrentWave; tlast))
    @test post.retcode === :Success
    @test mean(post[:T_zero]) ≈ mean(Tzero[keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(T[keep]) rtol = 0.02
end

@testset "a past wave conditions on its observed T" begin
    T = 65.0

    m = (T = ln(60, 0.4), p_peak = Beta(2, 2), p_zero = Beta(3, 2), p_trough = Beta(2, 2))
    post = prior_only(m, flat(PastWave; T))
    @test all(≈(T), post[:T])
    @test mean(post[:T_zero]) ≈ mean(m.p_zero) * T rtol = 0.02
    @test mean(post[:T_peak]) ≈ mean(m.p_peak) * mean(m.p_zero) * T rtol = 0.02
end

@testset "recovery on a past wave" begin
    # The default model on a wave of its own.
    t, r = synthetic(θsmooth, 74)
    post = fit(WaveModel(), PastWave(r, t; T = 75); ndraws = 1000, rng = Xoshiro(5))
    @test mixed(post)
    for (k, v) in ((:T_zero, 39), (:T_peak, 21), (:T_onset, 8), (:A_peak, 0.045), (:A_trough, 0.043),
        (:s_zero, 1.3))
        @test covers(post[k], v)
    end
    @test all(>(50), filter(!isnan, collect(ess(post))))

    # The κ shapes without padding on a wave of the four phases.
    t, r = synthetic(θtrue, 64)
    w = PastWave(r, t; T = 65)
    for shape in (ContinuousShape(), 1)
        post = fit(WaveModel(; shape, padding = NoPadding()), w; ndraws = 1000, rng = Xoshiro(5))
        @test mixed(post)
        @test covers(post[:T_zero], 39)
        shape == 1 && @test covers(post[:A_peak], 0.045)
        @test all(>(50), filter(!isnan, collect(ess(post))))
    end
end

@testset "prior from past waves, then a current wave" begin
    past = map(1:3) do i
        θ = WaveParams(θsmooth; A_peak = 0.045 + 0.003i, T_peak = 19 + i, T_zero = 38 + i, T = 73 + 2i,
            κ = EpidemicRates.Slopes(1.0, 1.1 + 0.15i, 1.0))
        t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(10 + i))
        fit(WaveModel(), PastWave(r, t; T = duration(θ)); ndraws = 500, rng = Xoshiro(i))
    end
    @test all(mixed, past)
    prior = fit(IndependentPrior(), past)
    ls = reduce(vcat, [log.(vec(p[:s_zero])) for p in past])
    @test prior.marginals.s_zero.σ ≈ std(ls) rtol = 0.1

    t, r = synthetic(θsmooth, 33; rng = Xoshiro(20))
    logx = log(100) .+ logincidence.(θsmooth, t)
    curr = fit(WaveModel(; prior), CurrentWave(r, t; logincidence_mean = logx); ndraws = 500, rng = Xoshiro(21))
    @test curr.stats.divergences ≤ 2 && maxrhat(curr) ≤ 1.01
    @test covers(curr[:T_zero], 39)

    # The forecast covers the truth, and so does its incidence peak.
    fc = predict(curr, 0:90; rng = Xoshiro(64))
    within = fc.t .≤ duration(θsmooth)
    truth = log(100) .+ logincidence.(θsmooth, fc.t[within])
    @test all(quantile(fc, 0.025).logincidence[within] .≤ truth .≤
              quantile(fc, 0.975).logincidence[within])
    @test covers(fc.incidence_peak.time, 39)

    # Long after the peak, the forecast's peak still carries the uncertainty of the draws, and covers the
    # truth in time and value. The peak is then on the data, so their noise must be declared: the GP residual
    # would otherwise interpolate it, and the peak follow the noisy rates' own zero crossing too closely.
    t, r = synthetic(θsmooth, 70; rng = Xoshiro(22))
    logx = log(100) .+ logincidence.(θsmooth, t)
    late = fit(WaveModel(; prior),
        CurrentWave(r, t; logincidence_mean = logx, logincidence_std = 0.05, growth_rate_std = 0.002);
        ndraws = 500, rng = Xoshiro(23))
    pk = predict(late, 0:5; rng = Xoshiro(65)).incidence_peak
    @test all(!isnan, pk.time) && std(pk.time) > 0
    @test covers(pk.time, 39) && covers(log.(pk.value), log(100) + logincidence(θsmooth, 39))
end

@testset "a GP residual: the lengthscale recovered, ϵ sampled" begin
    rng = Xoshiro(80)
    waves = [gp_wave(WaveParams(θsmooth; A_peak = 0.04 + 0.005k, T = 75 + 3k), rng)
             for k in 1:4]
    white = fit.(WaveModel(; residual = WhiteResidual()), waves; ndraws = 300, nchains = 2, rng = Xoshiro(81))
    r = fit(GPResidual(), white)
    @test 0.5ψtrue.l < r.l < 2ψtrue.l

    # The default model samples the lengthscale, and recovers it and the amplitude ϵ.
    posts = fit.(WaveModel(), waves; ndraws = 1000, rng = Xoshiro(82))
    @test all(mixed, posts)
    @test all(p -> 0.5ψtrue.ϵ < median(vec(p[:ϵ])) < 2ψtrue.ϵ, posts)
    @test all(p -> 0.5ψtrue.l < median(vec(p[:l])) < 2ψtrue.l, posts)
    @test covers(posts[1][:T_zero], 39)

    # Fixed at the estimate from white fits, the lengthscale is refined by refitting. The white fits leave a
    # rougher residual, so the first estimate is short, and with it the amplitude ϵ; neither is checked here.
    refit = fit.(WaveModel(; residual = r), waves; ndraws = 500, rng = Xoshiro(83))
    @test all(mixed, refit)
    @test 0.5ψtrue.l < fit(GPResidual(), refit).l < 2ψtrue.l
end
