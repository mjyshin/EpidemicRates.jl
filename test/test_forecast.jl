@testset "forecast of the current wave and the next" begin
    h = 0:1:90
    fc = predict(CURR_PRIOR, h; logincidence_mean = LOGX30, rng = Xoshiro(64))
    @test size(fc.growth_rate) == (200, 91) && fc.t == 30 .+ h && fc.h == h
    @test fc.incidence == exp.(fc.logincidence)
    @test all(w -> !isempty(w) && first(first(w)) > 30, fc.nextwaves)     # the prior's next waves
    @test fc.wave.logincidence_mean == LOGX30 &&
          isnothing(CURR_PRIOR.wave.logincidence_mean)
    days = predict(CURR_PRIOR, 90; logincidence_mean = LOGX30, rng = Xoshiro(64))   # a number of days
    @test days.h == h && days.logincidence == fc.logincidence
    @test_throws DomainError predict(CURR_PRIOR, -7; logincidence_mean = LOGX30)

    # Without the residual or next waves, the wave is integrated exactly and ends at zero growth.
    exact = predict(
        CURR_PRIOR, h; logincidence_mean = LOGX30, nextwave = nothing, residual = false)
    θs = vec(CURR_PRIOR.wave_params)
    @test exact.logincidence ≈
          LOGX30[end] .+
          [logincidence(θ, s) - logincidence(θ, 30) for θ in θs, s in exact.t]
    @test all(d -> all(iszero, exact.growth_rate[d, exact.t .> duration(θs[d])]), eachindex(θs))

    # A fixed next wave starts where each draw's wave ends.
    ν = WaveParams(θtrue; A_peak = 0.03)
    fixed = predict(
        CURR_PRIOR, h; logincidence_mean = LOGX30, nextwave = ν, residual = false)
    j = findfirst(>(duration(θs[1])), fixed.t)
    @test fixed.growth_rate[1, j] ≈ growth_rate(ν, fixed.t[j] - duration(θs[1]))
    @test all(w -> all(((_, x),) -> x == ν, w), fixed.nextwaves)
end

@testset "the log incidence: from the wave, overridden, aligned" begin
    h = 0:20
    @test_throws ArgumentError predict(CURR_PRIOR, h)                          # none on the wave
    onwave = predict(CURR, h; rng = Xoshiro(1))
    @test onwave.logincidence ≈
          predict(CURR, h; logincidence_mean = LOGX30, logincidence_std = 0.05,
        rng = Xoshiro(1)).logincidence
    @test predict(
        CURR, h; logincidence_mean = LOGX30 .+ 1, logincidence_std = 0, residual = false,
        nextwave = nothing).logincidence ≈
          predict(CURR, h; logincidence_std = 0, residual = false,
        nextwave = nothing).logincidence .+ 1                                   # overrides the wave's
    @test std(predict(CURR, h; rng = Xoshiro(2)).logincidence[:, 1]) ≈ 0.05 rtol = 0.3

    n = length(T30)
    @test predict(CURR, h; logincidence_std = [0.01, 0.02]).wave.logincidence_std ==
          [fill(0.01, n - 1); 0.02]
    long = predict(CURR, h; logincidence_mean = [zeros(40); LOGX30],
        logincidence_std = [ones(40); fill(0.1, n)])
    @test long.wave.logincidence_mean == LOGX30 && all(==(0.1), long.wave.logincidence_std)   # clipped
    @test_throws DimensionMismatch predict(CURR, h; logincidence_mean = LOGX30[(end - 4):end])
    @test_throws DomainError predict(CURR, -31:1)
end

@testset "a forecast starts at its earliest horizon" begin
    θs = vec(CURR.wave_params)
    fc = predict(CURR, -7:20; logincidence_std = 0, nextwave = nothing, residual = false)
    @test fc.anchor == 23 && fc.t == 23:50 && all(≈(LOGX30[end - 7]), fc.logincidence[:, 1])
    @test fc.logincidence[:, 8] ≈
          LOGX30[end - 7] .+ logincidence.(θs, 30) .- logincidence.(θs, 23)
    later = predict(CURR, 3:20; logincidence_std = 0, nextwave = nothing, residual = false)
    @test later.anchor == 30 &&
          all(≈(LOGX30[end]), later.logincidence[:, 1] .-
                              (logincidence.(θs, 33) .- logincidence.(θs, 30)))
    shifted = predict(
        CURR, -7.5:1; logincidence_std = 0, nextwave = nothing, residual = false)
    @test all(≈((LOGX30[end - 8] + LOGX30[end - 7]) / 2), shifted.logincidence[:, 1])
end

@testset "the incidence peak" begin
    # A draw whose growth rate has crossed zero by the last observation peaks at the observed peak.
    θs = vec(CURR.wave_params)
    passed = [inflections(θ).T_zero ≤ 30 for θ in θs]
    obs = argmax(LOGX30)
    pk = predict(CURR, 0:40; logincidence_std = 0, nextwave = nothing, residual = false).incidence_peak
    @test all(!isnan, pk.time) && all(pk.time[.!passed] .> 30)
    @test all(==(T30[obs]), pk.time[passed]) && all(≈(exp(LOGX30[obs])), pk.value[passed])
    # Ahead of the zero crossing, the peak is the draw's own, at its zero crossing.
    ahead = .!passed
    @test all(pk.time[ahead] .≈ getfield.(inflections.(θs[ahead]), :T_zero))

    fixed = fixed_posterior(CURR.model, CURR.wave, WaveParams(θtrue; T_peak = 10, T_zero = 20), (ϵ = 0.004,))
    pk = predict(fixed, 0:10; nextwave = nothing, residual = false).incidence_peak
    @test all(==(T30[obs]), pk.time)                                           # passed: the observed one
end

@testset "the whole wave without horizons" begin
    w = PAST3[1]
    post = PAST3_POSTS[1]
    hind = predict(post; rng = Xoshiro(76))
    @test hind.t == w.t && hind.anchor == first(w.t) && hind.h == w.t .- w.T &&
          all(isempty, hind.nextwaves)
    @test size(hind.incidence) == (200, length(w))
    θs = vec(post.wave_params)
    exact = predict(post; logincidence_std = 0, residual = false)
    @test exact.logincidence ≈
          w.logincidence_mean[1] .+
          [logincidence(θ, s) - logincidence(θ, first(w.t)) for θ in θs, s in w.t]
    @test all(!isnan, exact.incidence_peak.time) && all(exact.incidence_peak.time .≤ w.T)

    # A past wave takes its own slice; a long vector is clipped only for the current wave.
    bare = PastWave(w; logincidence_mean = nothing)
    nolog = fixed_posterior(post.model, bare, θs[1], (ϵ = 0.002,); n = 10)
    @test_throws ArgumentError predict(nolog)
    @test_throws DimensionMismatch predict(nolog; logincidence_mean = [zeros(5);
                                                                       w.logincidence_mean])
    @test predict(nolog; logincidence_mean = w.logincidence_mean, residual = false).t == w.t
    whole = predict(CURR; logincidence_mean = [zeros(5); LOGX30], residual = false)
    @test whole.t == T30 && whole.wave.logincidence_mean == LOGX30
end

@testset "a past wave's horizons count back from its end" begin
    w = PAST3[1]
    post = PAST3_POSTS[1]
    θs = vec(post.wave_params)
    exact(h) = predict(post, h; logincidence_std = 0, residual = false)
    late = exact(-14)                                                          # a number: from -14 to 0
    @test late.h == -14:0 && late.t == w.T .+ (-14:0) && late.anchor == w.T - 14 &&
          all(isempty, late.nextwaves)
    @test late.growth_rate ≈ [growth_rate(θ, s) for θ in θs, s in late.t]       # nothing after the wave
    @test exact(-14:-2).t == w.T .+ (-14:-2) && exact(-14:-2).anchor == w.T - 14
    @test exact(-w.T + 0.5).t == w.T .+ (-floor(w.T - 0.5):0)                  # the grid keeps the end
    @test size(predict(post, -14; rng = Xoshiro(3)).incidence) == (length(post), 15)
    whole, daily = predict(post; logincidence_std = 0, residual = false), exact(-w.T)
    @test whole.t ⊆ daily.t &&                                                 # the whole wave, daily
          daily.logincidence[:, indexin(whole.t, daily.t)] ≈ whole.logincidence
    @test_throws DomainError predict(post, 0:10)                               # no waves after a past wave
    @test_throws DomainError predict(post, -1:1)
    @test_throws DomainError predict(post, 5)
    @test_throws DomainError predict(post, -w.T - 1)                           # before the wave start
    @test_throws ArgumentError predict(post, Float64[])
    @test_throws MethodError predict(post, -14; nextwave = nothing)            # it takes no nextwave
end

@testset "forecast properties and summaries" begin
    fc = predict(CURR, 0:20; nextwave = nothing)
    @test propertynames(fc) ==
          (:posterior, :wave, :h, :t, :anchor, :nextwaves, :growth_rate, :logincidence,
        :incidence, :incidence_peak)
    @test :draw_peaks in propertynames(fc, true) && length(fc.incidence_peak.time) == 200
    m, md = mean(fc), median(fc)
    @test keys(md) == (:growth_rate, :logincidence, :incidence) &&
          length(md.incidence) == length(fc.t)
    @test isapprox(md.incidence, exp.(md.logincidence); rtol = 1e-3)         # up to interpolation between draws
    @test m.incidence ≈ vec(mean(fc.incidence; dims = 1))
    q = quantile(fc, (0.05, 0.5, 0.95))
    @test size(q.growth_rate) == (length(fc.t), 3) &&
          all(q.incidence[:, 1] .≤ q.incidence[:, 2] .≤ q.incidence[:, 3])
    @test quantile(fc, 0.5).growth_rate == md.growth_rate == q.growth_rate[:, 2]
    @test_throws MethodError fc[:incidence]
    @test occursin("incidence_peak", sprint(show, MIME"text/plain"(), fc))
end

@testset "next waves drawn from the prior" begin
    rng = Xoshiro(68)
    for shared in (true, false)                       # one κ for all phases, or one per phase
        model = WaveModel(; shape = ContinuousShape(; shared), padding = NoPadding())
        p = EpidemicRates.marginals(DefaultPrior(), model, PAST3[1])
        θs = [EpidemicRates._draw_wave(rng, (model, p)) for _ in 1:50]
        @test all(θ -> θ.pre == θ.post == θ.A_onset == θ.A_end == 0, θs)
        @test all(θ -> allequal(θ.κ), θs) == shared
    end
    for shape in (ContinuousShape(0, 0.5), 1)
        model = WaveModel(; shape)
        p = EpidemicRates.marginals(DefaultPrior(), model, PAST3[1])
        θs = [EpidemicRates._draw_wave(rng, (model, p)) for _ in 1:200]
        @test all(θ -> issorted(values(inflections(θ))), θs)
        @test shape == 1 ? all(θ -> all(==(1), θ.κ), θs) : all(θ -> all(k -> 0 ≤ k ≤ 0.5, θ.κ), θs)
        @test all(θ -> θ.pre > 0 && θ.post > 0 && 0 < θ.A_onset < θ.A_peak, θs)   # padding by default
        @test all(θ -> θ.ramp == (0, 0), θs)                                 # straight ramps
    end
    for padding in (NoPadding(), ZeroPadding(), ConstantPadding(), LinearPadding(), CurvedPadding())
        model = WaveModel(; padding)                                  # the smooth shape
        p = EpidemicRates.marginals(DefaultPrior(), model, PAST3[1])
        θs = [EpidemicRates._draw_wave(rng, (model, p)) for _ in 1:50]
        @test all(θ -> θ.κ isa EpidemicRates.Slopes && issorted(values(inflections(θ))), θs)
        @test all(θ -> (θ.pre > 0) == !(padding isa NoPadding), θs)
        @test all(θ -> (θ.A_onset > 0) == !(padding isa Union{NoPadding, ZeroPadding}), θs)
        @test all(θ -> isnothing(θ.ramp) == !(padding isa Union{LinearPadding, CurvedPadding}), θs)
        padding isa LinearPadding && @test all(θ -> θ.ramp == (1, 1, 1), θs)
        padding isa CurvedPadding && @test all(θ -> length(θ.ramp) == 3 && all(s -> 0 ≤ s ≤ 2.1, θ.ramp), θs)
    end
end

@testset "a current wave of one or two observations" begin
    # `segment` starts the current wave at the first days of a new wave: it is fitted and forecast mostly
    # from its prior.
    for n in (1, 2)
        t = collect(0.5:1.0:(n - 0.5))
        w = CurrentWave(fill(0.003, n), t; logincidence_mean = fill(log(100), n), logincidence_std = 0.05)
        post = fit(WaveModel(; prior = PRIOR3), w; SMALL..., rng = Xoshiro(70 + n))
        fc = predict(post, 0:14; rng = Xoshiro(71))
        @test size(fc.growth_rate) == (length(post), 15) && all(isfinite, fc.logincidence)
        @test median(fc.growth_rate[:, end]) > 0                    # the wave grows, as its prior does
    end
end
