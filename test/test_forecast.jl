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
    fc = predict(curr, h; log_incidence_mean = logx, rng = Xoshiro(64))
    @test size(fc[:rate]) == (600, 91) && fc.t == 30 .+ h && keys(fc) == (:rate, :log_incidence, :incidence)
    @test fc[:incidence] ≈ exp.(fc[:log_incidence])
    @test all(w -> !isempty(w) && first(first(w)) > 30, fc.nextwaves)
    q = quantile(fc, :incidence, (0.05, 0.5, 0.95))
    @test size(q) == (91, 3) && all(q[:, 1] .≤ q[:, 2] .≤ q[:, 3])
    @test quantile(fc, :rate, 0.5) == quantile(fc, :rate, (0.5,))[:, 1]
    truth = log(100) .+ log_incidence.(θtrue, fc.t[fc.t .≤ 65])
    lo, hi = quantile(fc, :log_incidence, 0.025), quantile(fc, :log_incidence, 0.975)
    @test all(lo[fc.t .≤ 65] .≤ truth .≤ hi[fc.t .≤ 65])

    exact = predict(curr, h; log_incidence_mean = logx, log_incidence_std = 0, nextwave = nothing,
        residual = false)
    @test all(≈(logx[end]), exact[:log_incidence][:, 1])
    for (d, θ) in enumerate(vec(curr.draws))
        after = fc.t .> duration(θ)
        @test all(iszero, exact[:rate][d, after])
        @test allequal(exact[:log_incidence][d, after])
    end

    ν = WaveParams(θtrue; A_peak = 0.03)
    fixed = predict(curr, h; log_incidence_mean = logx[end], nextwave = ν, residual = false)
    d = 1
    θ = vec(curr.draws)[d]
    j = findfirst(>(duration(θ)), fixed.t)
    @test fixed[:rate][d, j] ≈ growth_rate(ν, fixed.t[j] - duration(θ))
    @test all(w -> all(((_, x),) -> x == ν, w), fixed.nextwaves)
    @test sprint(show, MIME"text/plain"(), fc) isa String

    pk = incidence_peak(fc)
    @test length(pk.time) == 600 && covers(pk.time, 39)
    @test all(isnan, incidence_peak(fixed).time[vec(curr[:T_zero]) .≤ 30])

    @test_throws DimensionMismatch predict(curr, -10:5; log_incidence_mean = logx[(end - 4):end])
    @test_throws DomainError predict(curr, -31:1; log_incidence_mean = 0)
    @test_throws MethodError predict(fit(model, past3[1]; rng = Xoshiro(65)), h; log_incidence_mean = 0)
end

@testset "a forecast starts at its earliest horizon" begin
    model = WaveModel(; ndraws = 200, nchains = 2, prior = DefaultPrior(; duration = 65))
    t, r = synthetic(θtrue, 30; rng = Xoshiro(73))
    curr = fit(model, CurrentWave(r, t); rng = Xoshiro(74))
    logx = log(100) .+ log_incidence.(θtrue, t)
    fc = predict(curr, -7:20; log_incidence_mean = logx, nextwave = nothing, residual = false)
    @test fc.anchor == 23 && fc.t == 23:50 && all(≈(logx[end - 7]), fc[:log_incidence][:, 1])
    @test fc[:log_incidence][:, 8] ≈ logx[end - 7] .+ log_incidence.(vec(curr.draws), 30) .-
                                     log_incidence.(vec(curr.draws), 23)
    short = predict(curr, -7:20; log_incidence_mean = logx[(end - 7):end], nextwave = nothing,
        residual = false)
    @test short.log_incidence ≈ fc.log_incidence
    later = predict(curr, 3:20; log_incidence_mean = logx, nextwave = nothing, residual = false)
    @test later.anchor == 30 && all(≈(logx[end]), later[:log_incidence][:, 1] .-
                                               (log_incidence.(vec(curr.draws), 33) .-
                                                log_incidence.(vec(curr.draws), 30)))
    shifted = predict(curr, -7.5:1; log_incidence_mean = logx, nextwave = nothing, residual = false)
    @test all(≈((logx[end - 8] + logx[end - 7]) / 2), shifted[:log_incidence][:, 1])
    scalar = predict(curr, -7:1; log_incidence_mean = 5.0, nextwave = nothing, residual = false)
    @test all(≈(5.0), scalar[:log_incidence][:, 1])
end

@testset "the peak after the rate's zero crossing is the observed one" begin
    t, r = synthetic(θtrue, 50; rng = Xoshiro(66))
    model = WaveModel(; ndraws = 200, nchains = 2, prior = DefaultPrior(; duration = 65))
    curr = fit(model, CurrentWave(r, t); rng = Xoshiro(67))
    logx = log_incidence.(θtrue, t)
    pk = incidence_peak(predict(curr, 0:10; log_incidence_mean = logx, nextwave = nothing, residual = false))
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

# The series of a recipe, with the data's nested recipe expanded as Plots would.
function recipe(d, x)
    nested(s) = length(s.args) == 1 && only(s.args) isa EpiRates._DataPlot
    expand(s) = nested(s) ? RecipesBase.apply_recipe(copy(s.plotattributes), only(s.args)) : [s]
    return reduce(vcat, expand.(RecipesBase.apply_recipe(d, x)))
end

@testset "plot recipes" begin
    labels(series) = [get(x.plotattributes, :label, nothing) for x in series]
    model = WaveModel(; ndraws = 100, nchains = 2)
    post = fit(model, PastWave(past3[1].rate_mean, past3[1].t; T = past3[1].T, rate_std = 0.002);
        rng = Xoshiro(70))
    series = recipe(Dict{Symbol, Any}(), post)
    @test labels(series) == ["", "", "Data", "", "", "Estimate"]
    @test series[1].plotattributes[:fillrange] ≈ post.wave.rate_mean .+ 1.6448536269514722 * 0.002
    @test series[2].plotattributes[:fillrange] ≈ post.wave.rate_mean .+ 0.6744897501960817 * 0.002
    @test series[6].plotattributes[:seriescolor] == 1
    @test all(i -> series[i].plotattributes[:fillalpha] == 1 / 3, (1, 2, 4, 5))
    three = recipe(Dict{Symbol, Any}(:sig => [0.5, 0.8, 0.9, 0.9]), post)
    @test count(x -> haskey(x.plotattributes, :fillrange) && x.plotattributes[:seriescolor] == 1, three) == 3
    @test three[3].plotattributes[:fillalpha] == 1 / 4
    @test labels(recipe(Dict{Symbol, Any}(:sig => [0.9]), post)) ==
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

    fc = predict(curr, 0:20; log_incidence_mean = 0, nextwave = nothing)
    series = recipe(Dict{Symbol, Any}(:target => :rate), fc)
    @test labels(series) == ["Data", "", "", "Forecast"]         # the rates, without a real-time error
    @test series[1].args == (curr.wave.t, curr.wave.rate_mean)
    early = predict(curr, -7:20; log_incidence_mean = 0, nextwave = nothing)
    series = recipe(Dict{Symbol, Any}(), early)
    @test labels(series) == ["", "", "Estimate", "", "", "Forecast"]   # no data from a number
    @test series[3].args[1] == 23:30 && series[6].args[1] == 30:50
    @test series[3].plotattributes[:seriescolor] == 1 && series[6].plotattributes[:seriescolor] == 3
    @test series[3].plotattributes[:linewidth] == 3

    # The log incidence given as vectors is drawn behind, with its intervals, exact under the transform.
    logx = log(100) .+ log_incidence.(θtrue, t)
    s = collect(range(0.01, 0.05; length = 10))                # the last 10 days; earlier ones take s[1]
    fc = predict(curr, -7:20; log_incidence_mean = logx, log_incidence_std = s, nextwave = nothing)
    @test fc.data.t == t && fc.data.log_incidence_mean == logx
    @test fc.data.log_incidence_std == [fill(0.01, length(t) - 10); s]
    series = recipe(Dict{Symbol, Any}(), fc)
    @test labels(series) == ["", "", "Data", "", "", "Estimate", "", "", "Forecast"]
    @test series[3].args == (t, exp.(logx)) && series[3].plotattributes[:seriescolor] == :black
    @test series[1].args[2] ≈ exp.(logx .- 1.6448536269514722 .* fc.data.log_incidence_std)
    @test series[1].plotattributes[:fillrange] ≈ exp.(logx .+ 1.6448536269514722 .* fc.data.log_incidence_std)
    @test series[1].plotattributes[:seriescolor] == :lightgray
    logged = recipe(Dict{Symbol, Any}(:target => :log_incidence), fc)
    @test logged[3].args == (t, logx)
    @test predict(curr, -7:20; log_incidence_mean = logx[(end - 9):end], log_incidence_std = 0.02,
        nextwave = nothing).data.log_incidence_std == fill(0.02, 10)
end
