using RecipesBase: RecipesBase
using Random: Xoshiro
using Statistics: mean, median, quantile, std

# Forecast `post` from the log incidence `logincidence_mean`, a number filling the wave.
function predict_from(post, h; logincidence_mean, kwargs...)
    x = logincidence_mean isa Real ? fill(logincidence_mean, length(post.wave)) : logincidence_mean
    return predict(post, h; logincidence_mean = x, kwargs...)
end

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
    logx = log(100) .+ logincidence.(θtrue, t)
    h = 0:1:90

    @test length(EpiRates._with_wave(prior, curr).waves.draws) == 4
    fc = predict_from(curr, h; logincidence_mean = logx, rng = Xoshiro(64))
    @test size(fc.growth_rate) == (600, 91) && fc.t == 30 .+ h && issubset((:growth_rate, :logincidence, :incidence, :incidence_peak), propertynames(fc))
    @test fc.incidence ≈ exp.(fc.logincidence)
    @test all(w -> !isempty(w) && first(first(w)) > 30, fc.nextwaves)
    q = quantile(fc, (0.05, 0.5, 0.95)).incidence
    @test size(q) == (91, 3) && all(q[:, 1] .≤ q[:, 2] .≤ q[:, 3])
    @test quantile(fc, 0.5).growth_rate == quantile(fc, (0.5,)).growth_rate[:, 1]
    truth = log(100) .+ logincidence.(θtrue, fc.t[fc.t .≤ 65])
    lo, hi = quantile(fc, 0.025).logincidence, quantile(fc, 0.975).logincidence
    @test all(lo[fc.t .≤ 65] .≤ truth .≤ hi[fc.t .≤ 65])

    exact = predict_from(curr, h; logincidence_mean = logx, logincidence_std = 0, nextwave = nothing,
        residual = false)
    @test all(≈(logx[end]), exact.logincidence[:, 1])
    for (d, θ) in enumerate(vec(curr.wave_params))
        after = fc.t .> duration(θ)
        @test all(iszero, exact.growth_rate[d, after])
        @test allequal(exact.logincidence[d, after])
    end

    ν = WaveParams(θtrue; A_peak = 0.03)
    fixed = predict_from(curr, h; logincidence_mean = logx[end], nextwave = ν, residual = false)
    d = 1
    θ = vec(curr.wave_params)[d]
    j = findfirst(>(duration(θ)), fixed.t)
    @test fixed.growth_rate[d, j] ≈ growth_rate(ν, fixed.t[j] - duration(θ))
    @test all(w -> all(((_, x),) -> x == ν, w), fixed.nextwaves)
    @test sprint(show, MIME"text/plain"(), fc) isa String

    pk = fc.incidence_peak
    @test length(pk.time) == 600 && covers(pk.time, 39)
    @test all(isnan, fixed.incidence_peak.time[vec(curr[:T_zero]) .≤ 30])

    @test_throws ArgumentError predict(curr, h)                       # no log incidence on the wave
    @test_throws DimensionMismatch predict(curr, h; logincidence_mean = logx[(end - 4):end])
    @test fc.wave.logincidence_mean == logx && isnothing(curr.wave.logincidence_mean)
    onwave = fit(WaveModel(model; prior), CurrentWave(r, t; logincidence_mean = logx, logincidence_std = 0.1);
        rng = Xoshiro(63))
    @test predict(onwave, h; rng = Xoshiro(64)).logincidence ≈ predict(curr, h; logincidence_mean = logx,
        logincidence_std = 0.1, rng = Xoshiro(64)).logincidence
    @test predict(onwave, h; logincidence_mean = logx .+ 1, logincidence_std = 0, nextwave = nothing,
        residual = false).logincidence ≈ exact.logincidence .+ 1                  # overrides the wave's
    s = [0.01, 0.02]
    @test predict(curr, h; logincidence_mean = logx, logincidence_std = s).wave.logincidence_std ==
          [fill(0.01, length(t) - 2); s]
    long = predict(curr, h; logincidence_mean = [zeros(40); logx], logincidence_std = [ones(40); 0.1 .* logx],
        rng = Xoshiro(66))                                       # a whole series is clipped to the wave
    @test long.wave.logincidence_mean == logx && long.wave.logincidence_std == 0.1 .* logx
    @test_throws DomainError predict_from(curr, -31:1; logincidence_mean = 0)
    @test_throws MethodError predict(fit(model, past3[1]; rng = Xoshiro(65)), h)
end

@testset "a forecast starts at its earliest horizon" begin
    model = WaveModel(; ndraws = 200, nchains = 2, prior = DefaultPrior(; duration = 65))
    t, r = synthetic(θtrue, 30; rng = Xoshiro(73))
    curr = fit(model, CurrentWave(r, t); rng = Xoshiro(74))
    logx = log(100) .+ logincidence.(θtrue, t)
    fc = predict_from(curr, -7:20; logincidence_mean = logx, nextwave = nothing, residual = false)
    @test fc.anchor == 23 && fc.t == 23:50 && all(≈(logx[end - 7]), fc.logincidence[:, 1])
    @test fc.logincidence[:, 8] ≈ logx[end - 7] .+ logincidence.(vec(curr.wave_params), 30) .-
                                     logincidence.(vec(curr.wave_params), 23)
    later = predict_from(curr, 3:20; logincidence_mean = logx, nextwave = nothing, residual = false)
    @test later.anchor == 30 && all(≈(logx[end]), later.logincidence[:, 1] .-
                                               (logincidence.(vec(curr.wave_params), 33) .-
                                                logincidence.(vec(curr.wave_params), 30)))
    shifted = predict_from(curr, -7.5:1; logincidence_mean = logx, nextwave = nothing, residual = false)
    @test all(≈((logx[end - 8] + logx[end - 7]) / 2), shifted.logincidence[:, 1])
    scalar = predict_from(curr, -7:1; logincidence_mean = 5.0, nextwave = nothing, residual = false)
    @test all(≈(5.0), scalar.logincidence[:, 1])
end

@testset "the peak after the rate's zero crossing is the observed one" begin
    t, r = synthetic(θtrue, 50; rng = Xoshiro(66))
    model = WaveModel(; ndraws = 200, nchains = 2, prior = DefaultPrior(; duration = 65))
    curr = fit(model, CurrentWave(r, t); rng = Xoshiro(67))
    logx = logincidence.(θtrue, t)
    pk = predict_from(curr, 0:10; logincidence_mean = logx, nextwave = nothing, residual = false).incidence_peak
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

# The series of a recipe, with nested recipes (the data, a forecast's default quantity) expanded as Plots would.
function recipe(d, x...)
    nested(s) = !isempty(s.args) &&
                first(s.args) isa Union{EpiRates._DataPlot, EpiRates._Trajectories, WaveForecast}
    expand(s) = nested(s) ? recipe(copy(s.plotattributes), s.args...) : [s]
    return reduce(vcat, expand.(RecipesBase.apply_recipe(d, x...)); init = Any[])
end

@testset "plot recipes" begin
    labels(series) = [get(x.plotattributes, :label, nothing) for x in series]
    model = WaveModel(; ndraws = 100, nchains = 2)
    post = fit(model, PastWave(past3[1].growth_rate_mean, past3[1].t; T = past3[1].T, growth_rate_std = 0.002);
        rng = Xoshiro(70))
    series = recipe(Dict{Symbol, Any}(), post)
    @test labels(series) == ["", "", "Data", "", "", "Estimate"]
    @test series[1].plotattributes[:fillrange] ≈ post.wave.growth_rate_mean .+ 1.6448536269514722 * 0.002
    @test series[2].plotattributes[:fillrange] ≈ post.wave.growth_rate_mean .+ 0.6744897501960817 * 0.002
    @test series[6].plotattributes[:seriescolor] == 1
    @test all(i -> series[i].plotattributes[:fillalpha] == 1 / 3, (1, 2, 4, 5))
    three = recipe(Dict{Symbol, Any}(:levels => [0.5, 0.8, 0.9, 0.9]), post)
    @test count(x -> haskey(x.plotattributes, :fillrange) && x.plotattributes[:seriescolor] == 1, three) == 3
    @test three[3].plotattributes[:fillalpha] == 1 / 4
    @test labels(recipe(Dict{Symbol, Any}(:levels => [0.9]), post)) ==
          ["", "Data", "", "Estimate"]

    t, r = synthetic(θtrue, 30; rng = Xoshiro(71))
    curr = fit(WaveModel(model; prior = DefaultPrior(; duration = 65)), CurrentWave(r, t); rng = Xoshiro(72))
    series = recipe(Dict{Symbol, Any}(), curr)
    @test labels(series) == ["Data", "", "", "Estimate", "", "", "Forecast"]
    forecast = series[7].plotattributes
    @test forecast[:seriescolor] == 3 && first(series[7].args[1]) == 30
    @test abs(last(series[7].args[1]) - median(vec(curr[:T]))) ≤ 1
    @test all(≈(1), diff(series[7].args[1]))              # white noise at the data's daily step
    ν = WaveParams(θtrue; A_peak = 0.03)
    function band(next)
        series = recipe(Dict{Symbol, Any}(:nextwave => next), curr)
        return series[5].plotattributes[:fillrange]
    end
    @test band(ν) != band(nothing)                   # the plotted forecast uses the next wave

    fc = predict_from(curr, 0:20; logincidence_mean = 0, nextwave = nothing)
    series = recipe(Dict{Symbol, Any}(), fc, :growth_rate)
    @test labels(series) == ["Data", "", "", "Forecast"]         # the rates, without a real-time error
    @test series[1].args == (curr.wave.t, curr.wave.growth_rate_mean)
    early = predict_from(curr, -7:20; logincidence_mean = 0, nextwave = nothing)
    series = recipe(Dict{Symbol, Any}(), early)
    @test labels(series) == ["Data", "", "", "Estimate", "", "", "Forecast"]   # no bands without a std
    @test series[4].args[1] == 23:30 && series[7].args[1] == 30:50
    @test series[4].plotattributes[:seriescolor] == 1 && series[7].plotattributes[:seriescolor] == 3
    @test series[4].plotattributes[:linewidth] == 3

    # The wave's log incidence is drawn behind, with its intervals, exact under the transform.
    logx = log(100) .+ logincidence.(θtrue, t)
    s = collect(range(0.01, 0.05; length = length(t)))
    fc = predict_from(curr, -7:20; logincidence_mean = logx, logincidence_std = s, nextwave = nothing)
    series = recipe(Dict{Symbol, Any}(), fc)
    @test labels(series) == ["", "", "Data", "", "", "Estimate", "", "", "Forecast"]
    @test series[3].args == (t, exp.(logx)) && series[3].plotattributes[:seriescolor] == :black
    @test series[1].args[2] ≈ exp.(logx .- 1.6448536269514722 .* s)
    @test series[1].plotattributes[:fillrange] ≈ exp.(logx .+ 1.6448536269514722 .* s)
    @test series[1].plotattributes[:seriescolor] == :lightgray
    logged = recipe(Dict{Symbol, Any}(), fc, :logincidence)
    @test logged[3].args == (t, logx)
    @test_throws ArgumentError recipe(Dict{Symbol, Any}(), fc, :T_zero)
end

@testset "the whole wave without horizons" begin
    labels(series) = [get(x.plotattributes, :label, nothing) for x in series]
    model = WaveModel(; ndraws = 200, nchains = 2)
    w = past3[1]
    x = log(100) .+ cumsum(w.growth_rate_mean)
    post = fit(model, PastWave(w; logincidence_mean = x, logincidence_std = 0.05); rng = Xoshiro(75))
    hind = predict(post; rng = Xoshiro(76))
    @test hind.t == w.t && hind.anchor == first(w.t) && hind.h == w.t .- w.T && all(isempty, hind.nextwaves)
    @test size(hind.incidence) == (400, length(w))
    @test std(hind.logincidence[:, 1]) ≈ 0.05 rtol = 0.2
    exact = predict(post; logincidence_std = 0, residual = false)
    θs = vec(post.wave_params)
    @test exact.logincidence ≈ x[1] .+ [logincidence(θ, s) - logincidence(θ, first(w.t)) for θ in θs, s in w.t]
    pk = exact.incidence_peak
    @test all(!isnan, pk.time) && all(pk.time .≤ w.T)
    series = recipe(Dict{Symbol, Any}(), hind)
    @test labels(series) == ["", "", "Data", "", "", "Estimate"]       # no forecast past a past wave's end
    @test series[3].args == (w.t, exp.(x))

    # A past wave takes its own slice; a long vector is clipped only for the current wave.
    bare = fit(model, w; rng = Xoshiro(75))
    @test_throws ArgumentError predict(bare)
    @test_throws DimensionMismatch predict(bare; logincidence_mean = [zeros(5); x])
    @test predict(bare; logincidence_mean = x, residual = false).logincidence ≈
          predict(post; logincidence_std = 0, residual = false).logincidence
    t, r = synthetic(θtrue, 30; rng = Xoshiro(73))
    curr = fit(WaveModel(model; prior = DefaultPrior(; duration = 65)), CurrentWave(r, t); rng = Xoshiro(74))
    logx = log(100) .+ logincidence.(θtrue, t)
    whole = predict(curr; logincidence_mean = [zeros(5); logx], residual = false)
    @test whole.t == t && whole.wave.logincidence_mean == logx
    @test labels(recipe(Dict{Symbol, Any}(), whole)) == ["Data", "", "", "Estimate"]
end

@testset "fields, properties and summaries" begin
    model = WaveModel(; ndraws = 100, nchains = 2, residual = GPResidual(; l = 5.0))
    post = fit(model, past3[1]; rng = Xoshiro(77))
    @test propertynames(post) == (:model, :wave, :retcode, :stats, :chain, :wave_params, :residual_params)
    @test post.wave_params isa Matrix{<:WaveParams} && size(post.residual_params) == size(post)
    @test post[:ϵ] == map(p -> p.ϵ, post.residual_params) && all(==(5.0), post[:l])
    @test !hasproperty(post, :ϵ) && !hasproperty(post, :draws)
    @test post[:T_zero] == map(θ -> inflections(θ).T_zero, post.wave_params)
    q = quantile(post, (0.1, 0.9))
    @test keys(q) == keys(post) && q.T_zero == quantile(vec(post[:T_zero]), [0.1, 0.9])
    @test quantile(post, 0.5) == median(post)
    text = sprint(show, MIME"text/plain"(), post)
    @test all(k -> occursin(string(":", k), text), keys(post)) && occursin("residual_params", text)
    @test_throws ArgumentError post[:incidence]

    t, r = synthetic(θtrue, 30; rng = Xoshiro(78))
    logx = log(100) .+ logincidence.(θtrue, t)
    curr = fit(WaveModel(; ndraws = 100, nchains = 2, prior = DefaultPrior(; duration = 65)),
        CurrentWave(r, t; logincidence_mean = logx); rng = Xoshiro(79))
    fc = predict(curr, 0:20; nextwave = nothing)
    @test propertynames(fc) == (:posterior, :wave, :h, :t, :anchor, :nextwaves, :growth_rate, :logincidence,
        :incidence, :incidence_peak)
    @test :draw_peaks in propertynames(fc, true)
    @test fc.incidence == exp.(fc.logincidence) && length(fc.incidence_peak.time) == 200
    m, md = mean(fc), median(fc)
    @test keys(md) == (:growth_rate, :logincidence, :incidence) && length(md.incidence) == length(fc.t)
    @test isapprox(md.incidence, exp.(md.logincidence); rtol = 1e-3)     # up to interpolation between draws
    @test m.incidence ≈ vec(mean(fc.incidence; dims = 1))
    @test isapprox(quantile(fc, (0.05, 0.95)).incidence, exp.(quantile(fc, (0.05, 0.95)).logincidence); rtol = 1e-3)
    @test size(quantile(fc, (0.05, 0.5, 0.95)).growth_rate) == (length(fc.t), 3)
    @test quantile(fc, 0.5).growth_rate == md.growth_rate
    @test_throws MethodError fc[:incidence]
    @test occursin("incidence_peak", sprint(show, MIME"text/plain"(), fc))
end

@testset "samples and toggles" begin
    labels(series) = [get(x.plotattributes, :label, nothing) for x in series]
    t, r = synthetic(θtrue, 30; rng = Xoshiro(80))
    logx = log(100) .+ logincidence.(θtrue, t)
    curr = fit(WaveModel(; ndraws = 100, nchains = 2, prior = DefaultPrior(; duration = 65)),
        CurrentWave(r, t; logincidence_mean = logx, logincidence_std = 0.05); rng = Xoshiro(81))
    fc = predict(curr, -7:20; nextwave = nothing)

    # samples draws thin lines behind the bands, spread over the draws, with opacity 1/√samples.
    series = recipe(Dict{Symbol, Any}(:samples => 16), fc)
    @test labels(series) == ["", "", "Data", "", "", "", "Estimate", "", "", "", "Forecast"]
    lines = series[4]
    @test lines.plotattributes[:linealpha] == 1 / 4 && lines.plotattributes[:linewidth] == 0.5
    x, y = lines.args
    @test count(isnan, x) == 16 && length(x) == 16 * (8 + 1)
    @test y[1:8] == fc.incidence[1, 1:8] && y[(end - 8):(end - 1)] == fc.incidence[end, 1:8]
    @test length(recipe(Dict{Symbol, Any}(:samples => true), fc)[4].args[1]) == 200 * 9
    @test_throws ArgumentError recipe(Dict{Symbol, Any}(:samples => 201), fc)

    # levels: () the median alone, false neither (the samples then carry the label), a number one band.
    @test labels(recipe(Dict{Symbol, Any}(:levels => ()), fc)) == ["Data", "Estimate", "Forecast"]
    @test labels(recipe(Dict{Symbol, Any}(:levels => false, :samples => 4), fc)) == ["Data", "Estimate", "Forecast"]
    @test labels(recipe(Dict{Symbol, Any}(:levels => false), fc)) == ["Data"]
    one = recipe(Dict{Symbol, Any}(:levels => 0.9), fc)
    @test labels(one) == ["", "Data", "", "Estimate", "", "Forecast"] && one[3].plotattributes[:fillalpha] == 1 / 2
    @test labels(recipe(Dict{Symbol, Any}(:levels => true), fc)) == labels(recipe(Dict{Symbol, Any}(), fc))
    @test_throws DomainError recipe(Dict{Symbol, Any}(:levels => [0.5, 1.2]), fc)

    # The same for a posterior's growth rate.
    @test labels(recipe(Dict{Symbol, Any}(:samples => 10, :levels => ()), curr)) ==
          ["Data", "", "Estimate", "", "Forecast"]              # no growth-rate error, so no data bands
end
