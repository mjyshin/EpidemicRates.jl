using Distributions: Dirichlet, LogNormal, logpdf
using Random: Xoshiro, randn
using Statistics: mean, quantile

ln(m, s) = LogNormal(log(m), s)
covers(x, truth; p = 0.95) = quantile(x, (1 - p) / 2) ≤ truth ≤ quantile(x, (1 + p) / 2)

# A wave whose rates carry no information, so the posterior is the (censored) prior.
flat(::Type{OngoingWave}; tlast) = OngoingWave([0.0, 1.0], [0.0, 0.01]; tlast, σ = 1e3)
flat(::Type{CompleteWave}; T) = CompleteWave([0.0, 1.0], [0.0, 0.01]; T, σ = 1e3)

function prior_only(times, marg, wave; rng = Xoshiro(1))
    prior = IndependentPrior((; A_peak = ln(0.04, 0.3), A_trough = ln(0.04, 0.3), marg...,
        ϵ = ln(0.002, 0.3)))
    model = WaveModel(FourPhase(; κ = 1, times); prior, ndraws = 2000, nchains = 4)
    return fit(model, wave; rng)
end

@testset "censoring: an ongoing wave conditions on T > tlast" begin
    rng = Xoshiro(2)
    N = 2_000_000
    tlast = 70.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in keys(m)]
    keep = sum(Δ) .> tlast
    post = prior_only(Durations(), m, flat(OngoingWave; tlast))
    @test fit_info(post).retcode === :Success
    @test mean(post[:T_zero]) ≈ mean((Δ[1] .+ Δ[2])[keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(sum(Δ)[keep]) rtol = 0.02

    m = (T_peak = ln(15, 0.4), T_zero = ln(35, 0.3), T_trough = ln(55, 0.3), T = ln(70, 0.2))
    K = [rand(rng, m[k], N) for k in keys(m)]
    keep = (K[1] .< K[2] .< K[3]) .& (K[4] .> max.(K[3], tlast))
    post = prior_only(InflectionTimes(), m, flat(OngoingWave; tlast))
    @test fit_info(post).retcode === :Success
    @test mean(post[:T_zero]) ≈ mean(K[2][keep]) rtol = 0.02
    @test mean(post[:T]) ≈ mean(K[4][keep]) rtol = 0.02

    m = (fractions = Dirichlet(4, 3.0), T = ln(65, 0.2))
    T = rand(rng, m.T, N)
    keep = T .> tlast
    post = prior_only(Fractions(), m, flat(OngoingWave; tlast))
    @test mean(post[:T]) ≈ mean(T[keep]) rtol = 0.02
    @test mean(post[:T_zero]) ≈ 0.5 * mean(T[keep]) rtol = 0.03
end

@testset "a complete wave conditions on its observed T" begin
    rng = Xoshiro(3)
    N = 2_000_000
    T = 65.0

    m = (Δ1 = ln(15, 0.4), Δ2 = ln(15, 0.4), Δ3 = ln(15, 0.4), Δ4 = ln(15, 0.4))
    Δ = [rand(rng, m[k], N) for k in (:Δ1, :Δ2, :Δ3)]
    rest = T .- sum(Δ)
    w = [r > 0 ? exp(logpdf(m.Δ4, r)) : 0.0 for r in rest]
    post = prior_only(Durations(), m, flat(CompleteWave; T))
    @test all(≈(T), post[:T])
    @test mean(post[:T_zero]) ≈ sum(w .* (Δ[1] .+ Δ[2])) / sum(w) rtol = 0.02

    m = (T_peak = ln(15, 0.4), T_zero = ln(35, 0.3), T_trough = ln(55, 0.3), T = ln(70, 0.2))
    K = [rand(rng, m[k], N) for k in (:T_peak, :T_zero, :T_trough)]
    keep = K[1] .< K[2] .< K[3] .< T
    post = prior_only(InflectionTimes(), m, flat(CompleteWave; T))
    @test mean(post[:T_zero]) ≈ mean(K[2][keep]) rtol = 0.02
    @test mean(post[:T_trough]) ≈ mean(K[3][keep]) rtol = 0.02
end

const θtrue = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39,
    T_trough = 54, T = 65)

function synthetic(θ, tmax; σ = 0.002, rng = Xoshiro(4))
    t = 0.0:1.0:tmax
    return t, growth_rate.(θ, t) .+ σ .* randn(rng, length(t))
end

@testset "recovery on a complete wave" begin
    t, r = synthetic(θtrue, 64)
    w = CompleteWave(t, r; T = 65)
    for shape in (FourPhase(), FourPhase(; κ = 1, times = InflectionTimes()),
        FourPhase(; κ = ContinuousShape(), times = Fractions(), amplitudes = Areas()))
        post = fit(WaveModel(shape; ndraws = 500), w; rng = Xoshiro(5))
        @test fit_info(post).retcode === :Success
        @test covers(post[:T_zero], 39)
        shape.κ isa ContinuousShape || @test covers(post[:A_peak], 0.045)
        @test length(post) == 2000
    end
    post = fit(WaveModel(; ndraws = 300), w; rng = Xoshiro(6))
    @test sum(shape_weights(post)) ≈ 1
    @test argmax(shape_weights(post)) == 5
    @test median(post) isa WaveParams
    @test post[:Δ1] == post[:T_peak]
    @test_throws ArgumentError post[:nope]
    @test sprint(show, MIME"text/plain"(), post) isa String
end

@testset "prior from past waves, then an ongoing wave" begin
    past = map(1:3) do i
        θ = WaveParams(; A_peak = 0.045 + 0.003i, A_trough = 0.043, T_peak = 19 + i,
            T_zero = 38 + i, T_trough = 54, T = 64 + 2i)
        t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(10 + i))
        fit(WaveModel(; ndraws = 500), CompleteWave(t, r; T = duration(θ)); rng = Xoshiro(i))
    end
    prior = fit(IndependentPrior(), past)
    @test prior isa IndependentPrior
    @test keys(prior.marginals) == (:A_peak, :A_trough, :Δ1, :Δ2, :Δ3, :Δ4, :ϵ, :κ)

    t, r = synthetic(θtrue, 30; rng = Xoshiro(20))
    now = fit(WaveModel(; prior, ndraws = 500), OngoingWave(t, r); rng = Xoshiro(21))
    @test fit_info(now).retcode === :Success
    @test all(>(30), now[:T])
    @test covers(now[:T_zero], 39)

    @test_throws ArgumentError fit(WaveModel(), OngoingWave(t, r))
    @test_throws ArgumentError fit(WaveModel(; prior = IndependentPrior()), OngoingWave(t, r))
    @test_throws ArgumentError fit(WaveModel(FourPhase(; times = InflectionTimes()); prior),
        OngoingWave(t, r))
end

@testset "wave validation" begin
    @test_throws DimensionMismatch CompleteWave([0, 1], [0.0]; T = 2)
    @test_throws ArgumentError CompleteWave([1, 0], [0.0, 0.0]; T = 2)
    @test_throws ArgumentError CompleteWave([0, 3], [0.0, 0.0]; T = 2)
    @test_throws ArgumentError OngoingWave([0, 3], [0.0, 0.0]; tlast = 2)
    @test_throws DomainError OngoingWave([0, 1], [0.0, 0.0]; σ = -1)
end
