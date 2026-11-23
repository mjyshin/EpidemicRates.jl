using RecipesBase: RecipesBase
using Random: Xoshiro
using Statistics: quantile

const past3 = map(1:3) do i
    θ = WaveParams(θtrue; A_peak = 0.045 + 0.003i, T_peak = 19 + i, T = 64 + 2i)
    t, r = synthetic(θ, duration(θ) - 1; rng = Xoshiro(50 + i))
    PastWave(r, t; T = duration(θ))
end

@testset "fit broadcasts over waves" begin
    posts = fit.(WaveModel(; ndraws = 200, nchains = 2), past3; rng = Xoshiro(60))
    @test posts isa Vector{<:WavePosterior} && length(posts) == 3
end

@testset "forecast of the current wave and the next" begin
    model = WaveModel(; ndraws = 300, nchains = 2)
    prior = fit(IndependentPrior(), fit.(model, past3; rng = Xoshiro(61)))
    t, r = synthetic(θtrue, 30; rng = Xoshiro(62))
    curr = fit(WaveModel(model; prior), CurrentWave(r, t); rng = Xoshiro(63))
    logx = log(100) .+ log_incidence.(θtrue, t)
    h = 0:1:90

    @test length(EpiRates._with_wave(prior, curr).waves.draws) == 4
    fc = predict(curr, h; logx_mean = logx, rng = Xoshiro(64))
    @test size(fc[:rate]) == (600, 91) && fc.t == 30 .+ h && keys(fc) == (:rate, :log_incidence, :incidence)
    @test fc[:incidence] ≈ exp.(fc[:log_incidence])
    @test all(w -> !isempty(w) && first(first(w)) > 30, fc.nextwaves)
    q = quantile(fc, :incidence, (0.05, 0.5, 0.95))
    @test size(q) == (91, 3) && all(q[:, 1] .≤ q[:, 2] .≤ q[:, 3])
    @test quantile(fc, :rate, 0.5) == quantile(fc, :rate, (0.5,))[:, 1]
    truth = log(100) .+ log_incidence.(θtrue, fc.t[fc.t .≤ 65])
    lo, hi = quantile(fc, :log_incidence, 0.025), quantile(fc, :log_incidence, 0.975)
    @test all(lo[fc.t .≤ 65] .≤ truth .≤ hi[fc.t .≤ 65])

    exact = predict(curr, h; logx_mean = logx, logx_std = 0, nextwave = nothing)
    @test all(≈(logx[end]), exact[:log_incidence][:, 1])
    for (d, θ) in enumerate(vec(curr.draws))
        after = fc.t .> duration(θ)
        @test all(iszero, exact[:rate][d, after])
        @test allequal(exact[:log_incidence][d, after])
    end

    ν = WaveParams(θtrue; A_peak = 0.03)
    fixed = predict(curr, h; logx_mean = logx[end], nextwave = ν)
    d = 1
    θ = vec(curr.draws)[d]
    j = findfirst(>(duration(θ)), fixed.t)
    @test fixed[:rate][d, j] ≈ growth_rate(ν, fixed.t[j] - duration(θ))
    @test all(w -> all(((_, x),) -> x == ν, w), fixed.nextwaves)
    @test sprint(show, MIME"text/plain"(), fc) isa String

    pk = incidence_peak(fc)
    @test length(pk.time) == 600 && covers(pk.time, 39)
    @test all(isnan, incidence_peak(fixed).time[vec(curr[:T_zero]) .≤ 30])

    @test_throws DimensionMismatch predict(curr, h; logx_mean = logx[1:5])
    @test_throws DomainError predict(curr, -1:1; logx_mean = 0)
    @test_throws MethodError predict(fit(model, past3[1]; rng = Xoshiro(65)), h; logx_mean = 0)
end

@testset "the peak after the rate's zero crossing is the observed one" begin
    t, r = synthetic(θtrue, 50; rng = Xoshiro(66))
    model = WaveModel(; ndraws = 200, nchains = 2, prior = DefaultPrior(; duration = 65))
    curr = fit(model, CurrentWave(r, t); rng = Xoshiro(67))
    logx = log_incidence.(θtrue, t)
    pk = incidence_peak(predict(curr, 0:10; logx_mean = logx, nextwave = nothing))
    k = argmax(logx)
    passed = vec(curr[:T_zero]) .≤ 50
    @test count(passed) > 300
    @test all(==(t[k]), pk.time[passed]) && all(≈(exp(logx[k])), pk.value[passed])
end

@testset "next waves from each time parametrisation" begin
    rng = Xoshiro(68)
    for times in (Durations(), InflectionTimes(), Fractions()), amplitudes in (Amplitudes(), Areas())
        model = WaveModel(; times, amplitudes, shape = DiscreteShape())
        p = EpiRates.marginals(DefaultPrior(), model, past3[1])
        θs = [EpiRates._draw_wave(rng, (model, p)) for _ in 1:200]
        @test all(θ -> issorted(values(inflections(θ))) && θ.κ in -1:0.5:1, θs)
    end
end

# Plots defines this; recipes are applied here without it.
RecipesBase.is_key_supported(::Symbol) = true

@testset "plot recipes" begin
    labels(series) = [get(x.plotattributes, :label, nothing) for x in series]
    model = WaveModel(; ndraws = 100, nchains = 2)
    post = fit(model, PastWave(past3[1].rate_mean, past3[1].t; T = past3[1].T, rate_std = 0.002);
        rng = Xoshiro(70))
    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), post)
    @test labels(series) == ["", "Data", "", "", "Estimate"]
    @test series[1].plotattributes[:fillrange] == post.wave.rate_mean .+ 0.002
    @test series[5].plotattributes[:seriescolor] == 1
    @test labels(RecipesBase.apply_recipe(Dict{Symbol, Any}(:sig => [0.9]), post)) ==
          ["", "Data", "", "Estimate"]

    t, r = synthetic(θtrue, 30; rng = Xoshiro(71))
    curr = fit(WaveModel(model; prior = DefaultPrior(; duration = 65)), CurrentWave(r, t); rng = Xoshiro(72))
    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(), curr)
    @test labels(series) == ["Data", "", "", "Estimate", "", "", "Forecast"]
    forecast = series[7].plotattributes
    @test forecast[:seriescolor] == 2 && first(series[7].args[1]) == 30
    @test last(series[7].args[1]) ≈ median(vec(curr[:T]))
    ν = WaveParams(θtrue; A_peak = 0.03)
    function band(next)
        series = RecipesBase.apply_recipe(Dict{Symbol, Any}(:nextwave => next), curr)
        return series[5].plotattributes[:fillrange]
    end
    upper, lone = band(ν), band(nothing)
    @test last(upper) > 0 && last(lone) == 0         # the next wave lifts the band off zero

    fc = predict(curr, 0:20; logx_mean = 0, nextwave = nothing)
    series = RecipesBase.apply_recipe(Dict{Symbol, Any}(:target => :rate), fc)
    @test labels(series) == ["", "", "Forecast"]
end
