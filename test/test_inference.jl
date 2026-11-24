using Distributions: Categorical, Dirichlet, LogNormal, logpdf, ncategories
using Random: Xoshiro, randn
using Statistics: mean, quantile, std

ln(m, s) = LogNormal(log(m), s)
covers(x, truth; p = 0.95) = quantile(vec(x), (1 - p) / 2) ≤ truth ≤ quantile(vec(x), (1 + p) / 2)

# A wave whose rates carry no information, so the posterior is the (censored) prior.
flat(::Type{CurrentWave}; tlast) = CurrentWave([0.0, 0.01], [0.0, 1.0]; tlast, growth_rate_std = 1e3)
flat(::Type{PastWave}; T) = PastWave([0.0, 0.01], [0.0, 1.0]; T, growth_rate_std = 1e3)

function prior_only(times, marg, wave; rng = Xoshiro(1))
    prior = IndependentPrior((; A_peak = ln(0.04, 0.3), A_trough = ln(0.04, 0.3), marg...,
        ϵ = ln(0.002, 0.3)))
    model = WaveModel(; shape = 1, times, prior, ndraws = 2000, nchains = 4)
    return fit(model, wave; rng)
end

@testset "censoring: an current wave conditions on T > tlast" begin
    rng = Xoshiro(2)
    N = 2_000_000
    tlast = 70.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in keys(m)]
    keep = sum(Δ) .> tlast
    post = prior_only(Durations(), m, flat(CurrentWave; tlast))
    @test post.retcode === :Success
    @test mean(post[:T_zero]) ≈ mean((Δ[1] .+ Δ[2])[keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(sum(Δ)[keep]) rtol = 0.02

    m = (T_peak = ln(15, 0.4), T_zero = ln(35, 0.3), T_trough = ln(55, 0.3), T = ln(70, 0.2))
    K = [rand(rng, m[k], N) for k in keys(m)]
    keep = (K[1] .< K[2] .< K[3]) .& (K[4] .> max.(K[3], tlast))
    post = prior_only(InflectionTimes(), m, flat(CurrentWave; tlast))
    @test post.retcode === :Success
    @test mean(post[:T_zero]) ≈ mean(K[2][keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(K[4][keep]) rtol = 0.02

    m = (fractions = Dirichlet(4, 3.0), T = ln(65, 0.2))
    T = rand(rng, m.T, N)
    keep = T .> tlast
    post = prior_only(Fractions(), m, flat(CurrentWave; tlast))
    @test mean(post[:T]) ≈ mean(T[keep]) rtol = 0.02
    @test mean(post[:T_zero]) ≈ 0.5 * mean(T[keep]) rtol = 0.03
end

@testset "a past wave conditions on its observed T" begin
    rng = Xoshiro(3)
    N = 2_000_000
    T = 65.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in (:Δ1, :Δ2, :Δ3)]
    rest = T .- sum(Δ)
    w = [r > 0 ? exp(logpdf(m.Δ4, r)) : 0.0 for r in rest]
    post = prior_only(Durations(), m, flat(PastWave; T))
    @test all(≈(T), post[:T])
    @test mean(post[:T_zero]) ≈ sum(w .* (Δ[1] .+ Δ[2])) / sum(w) rtol = 0.02

    m = (T_peak = ln(15, 0.4), T_zero = ln(35, 0.3), T_trough = ln(55, 0.3), T = ln(70, 0.2))
    K = [rand(rng, m[k], N) for k in (:T_peak, :T_zero, :T_trough)]
    keep = K[1] .< K[2] .< K[3] .< T
    post = prior_only(InflectionTimes(), m, flat(PastWave; T))
    @test mean(post[:T_zero]) ≈ mean(K[2][keep]) rtol = 0.02
    @test mean(post[:T_trough]) ≈ mean(K[3][keep]) rtol = 0.02
end

const θtrue = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39,
    T_trough = 54, T = 65)

function synthetic(θ, tmax; σ = 0.002, rng = Xoshiro(4))
    t = 0.0:1.0:tmax
    return t, growth_rate.(θ, t) .+ σ .* randn(rng, length(t))
end

@testset "recovery on a past wave" begin
    t, r = synthetic(θtrue, 64)
    w = PastWave(r, t; T = 65)
    for settings in ((;), (shape = 1, times = InflectionTimes()),
        (shape = DiscreteShape(), times = Fractions(), amplitudes = Areas()))
        model = WaveModel(; settings...)
        post = fit(model, w; rng = Xoshiro(5))
        if model.amplitudes isa Areas         # rarely a single divergence in 4000 draws
            @test post.stats.divergences ≤ 2 && maximum(filter(!isnan, collect(rhat(post)))) ≤ 1.01
        else
            @test post.retcode === :Success
        end
        @test covers(post[:T_zero], 39)
        model.shape isa ContinuousShape || @test covers(post[:A_peak], 0.045)
        @test length(post) == 4000
    end
    post = fit(WaveModel(; shape = DiscreteShape(), ndraws = 300), w; rng = Xoshiro(6))
    @test sum(shape_weights(post)) ≈ 1
    @test argmax(shape_weights(post)) == 5
    @test WaveParams(median(post)) isa WaveParams
    @test post[:Δ1] == post[:T_peak]
    @test_throws ArgumentError post[:nope]
    @test sprint(show, MIME"text/plain"(), post) isa String
end

@testset "prior from past waves, then a current wave" begin
    past = map(1:3) do i
        θ = WaveParams(; A_peak = 0.045 + 0.003i, A_trough = 0.043, T_peak = 19 + i,
            T_zero = 38 + i, T_trough = 54, T = 64 + 2i)
        t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(10 + i))
        fit(WaveModel(; ndraws = 500), PastWave(r, t; T = duration(θ)); rng = Xoshiro(i))
    end
    prior = fit(IndependentPrior(), past)
    @test prior isa IndependentPrior
    @test keys(prior.marginals) == (:A_peak, :A_trough, :Δ1, :Δ2, :Δ3, :Δ4, :ϵ, :κ)
    κs = reduce(vcat, [p[:κ] for p in past])
    @test (minimum(prior.marginals.κ), maximum(prior.marginals.κ)) == (-1, 1)
    @test mean(prior.marginals.κ) ≈ mean(κs) atol = 0.02
    @test std(prior.marginals.κ) ≈ std(κs) rtol = 0.1

    t, r = synthetic(θtrue, 30; rng = Xoshiro(20))
    curr = fit(WaveModel(; prior, ndraws = 500), CurrentWave(r, t); rng = Xoshiro(21))
    @test curr.stats.divergences ≤ 2 && maximum(filter(!isnan, collect(rhat(curr)))) ≤ 1.01
    @test all(>(30), curr[:T])
    @test covers(curr[:T_zero], 39)

    @test_throws ArgumentError fit(WaveModel(), CurrentWave(r, t))
    @test_throws ArgumentError fit(WaveModel(; prior = IndependentPrior()), CurrentWave(r, t))
    @test_throws ArgumentError fit(WaveModel(; times = InflectionTimes(), prior),
        CurrentWave(r, t))

    grid = WaveModel(; shape = DiscreteShape(), ndraws = 300)
    discrete = fit(IndependentPrior(), [fit(grid, p.wave; rng = Xoshiro(30)) for p in past])
    @test discrete.marginals.κ isa Categorical && ncategories(discrete.marginals.κ) == 5
    @test_throws ArgumentError fit(WaveModel(; prior = discrete), CurrentWave(r, t))
    @test_throws ArgumentError fit(WaveModel(grid; prior), CurrentWave(r, t))
end

@testset "wave validation" begin
    @test_throws DimensionMismatch PastWave([0.0], [0, 1]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [1, 0]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [0, 3]; T = 2)
    @test_throws ArgumentError CurrentWave([0.0, 0.0], [0, 3]; tlast = 2)
    @test_throws DomainError CurrentWave([0.0, 0.0], [0, 1]; growth_rate_std = -1)
end

@testset "posterior interface" begin
    t, r = synthetic(θtrue, 64)
    post = fit(WaveModel(; ndraws = 300, nchains = 2), PastWave(r, t; T = 65); rng = Xoshiro(40))
    @test size(post) == (300, 2) && length(post) == 600
    @test size(post[:T_zero]) == (300, 2) && size(post[:ϵ]) == (300, 2)
    @test keys(post) == (:A_peak, :A_trough, :T_peak, :T_zero, :T_trough, :T, :Δ1, :Δ2, :Δ3, :Δ4,
        :rise, :fall, :κ, :ϵ)
    @test post[:Δ1] == post[:T_peak] && post[:T_zero] ≈ post[:Δ1] .+ post[:Δ2]

    m = median(post)
    @test keys(m) == keys(post) && m.ϵ == median(vec(post[:ϵ])) && m.T_zero == median(vec(post[:T_zero]))
    θ = WaveParams(m)
    @test inflections(θ).T_zero == m.T_zero && θ.κ == m.κ
    @test mean(post).A_peak ≈ mean(post[:A_peak])

    d = rand(Xoshiro(1), post)
    @test d isa eltype(post) && any(i -> post.wave_params[i].A_peak == d.A_peak && post.residual_params[i].ϵ == d.ϵ,
        eachindex(post.wave_params))
    @test length(rand(Xoshiro(2), post, 5)) == 5 && eltype(rand(post, 3)) == eltype(post)

    rh, es = rhat(post), ess(post)
    @test keys(rh) == keys(post) && isnan(rh.T) && isnan(es.T)
    @test all(x -> 0.99 < x < 1.05, filter(!isnan, collect(rh))) && all(>(50), filter(!isnan, collect(es)))
    @test all(isnan, rhat(fit(WaveModel(; shape = 1, ndraws = 100, nchains = 2),
        PastWave(r, t; T = 65); rng = Xoshiro(41))).κ)

    s = summarystats(post)
    @test s.name == collect(keys(post)) && s.q50 ≈ collect(values(m))
    @test isequal(s.rhat, collect(values(rh)))
    @test keys(summarystats(post; quantiles = (0.1, 0.25))) ==
          (:name, :mean, :std, :q10, :q25, :ess, :rhat)
    @test post.stats.ndraws == 300 && post.stats.nchains == 2 && post.retcode isa Symbol
end
