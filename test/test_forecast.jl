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
    @test fc.tanchor == 23 && fc.t == 23:50 && all(≈(LOGX30[end - 7]), fc.logincidence[:, 1])
    @test fc.logincidence[:, 8] ≈
          LOGX30[end - 7] .+ logincidence.(θs, 30) .- logincidence.(θs, 23)
    later = predict(CURR, 3:20; logincidence_std = 0, nextwave = nothing, residual = false)
    @test later.tanchor == 30 &&
          all(≈(LOGX30[end]), later.logincidence[:, 1] .-
                              (logincidence.(θs, 33) .- logincidence.(θs, 30)))
    shifted = predict(
        CURR, -7.5:1; logincidence_std = 0, nextwave = nothing, residual = false)
    @test all(≈((LOGX30[end - 8] + LOGX30[end - 7]) / 2), shifted.logincidence[:, 1])
end

@testset "the incidence peak" begin
    # Without the residual, each draw peaks at its own zero crossing, before the start or after it, on its
    # curve through the log incidence at the start.
    θs = vec(CURR.wave_params)
    pk = predict(CURR, 0:40; logincidence_std = 0, nextwave = nothing, residual = false).incidence_peak
    tz = [inflections(θ).T_zero for θ in θs]
    @test pk.time ≈ tz
    @test log.(pk.value) ≈ LOGX30[end] .+ logincidence.(θs, tz) .- logincidence.(θs, 30)

    fixed = fixed_posterior(CURR.model, CURR.wave, WaveParams(θtrue; T_peak = 10, T_zero = 20), (ϵ = 0.004,))
    pk = predict(fixed, 0:10; nextwave = nothing, residual = false).incidence_peak
    @test all(≈(20), pk.time)                                                  # passed: still its own
    # With the residual, a peak before the start is on the trajectory drawn back to the first observation:
    # it varies over the draws, as the observed maximum would not.
    post = PAST3_POSTS[1]
    late = predict(post, -15; rng = Xoshiro(77))
    ta = late.tanchor
    @test all(!isnan, late.incidence_peak.time) && all(<(ta), late.incidence_peak.time)
    @test std(late.incidence_peak.time) > 0 && std(log.(late.incidence_peak.value)) > 0
    @test covers(late.incidence_peak.time, PAST3[1].incidence_peak.time)
end

@testset "the observed peak of a past wave" begin
    # Where the rates cross zero at the highest point of their integral, as the model's incidence peaks.
    θ = WaveParams(θtrue; A_peak = 0.048, T_peak = 20, T = 66)                 # PAST3[1]
    w = PAST3[1]
    pk = w.incidence_peak
    @test pk.time ≈ inflections(θ).T_zero atol = 1
    k = searchsortedlast(w.t, pk.time)
    x = w.logincidence_mean[k:(k + 1)]                                          # interpolated between these
    @test minimum(x) ≤ log(pk.value) ≤ maximum(x)
    @test :incidence_peak in propertynames(w) && :incidence_peak ∉ propertynames(CURR.wave)
    @test isnan(PastWave(w.growth_rate_mean, w.t; T = w.T).incidence_peak.value)   # no log incidence
    @test PastWave(w.growth_rate_mean, w.t .+ 100; T = w.T).incidence_peak.time ≈ pk.time + 100
    rising = PastWave([0.02, 0.01, 0.01], 0:2; T = 3)
    @test isnan(rising.incidence_peak.time)                                    # no crossing in the wave
end

@testset "the whole wave without horizons" begin
    w = PAST3[1]
    post = PAST3_POSTS[1]
    hind = predict(post; rng = Xoshiro(76))
    @test hind.t == w.t && hind.tanchor == first(w.t) && hind.h == w.t .- w.T &&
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
    @test late.h == -14:0 && late.t == w.T .+ (-14:0) && late.tanchor == w.T - 14 &&
          all(isempty, late.nextwaves)
    @test late.growth_rate ≈ [growth_rate(θ, s) for θ in θs, s in late.t]       # nothing after the wave
    @test exact(-14:-2).t == w.T .+ (-14:-2) && exact(-14:-2).tanchor == w.T - 14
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
          (:posterior, :wave, :h, :t, :tanchor, :nextwaves, :growth_rate, :logincidence,
        :incidence, :incidence_peak, :trel)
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

@testset "Float32 storage" begin
    # A forecast from a Float32 posterior is computed in Float64 and stored in Float32.
    for post in (CURR, CURR_PRIOR)                                  # the default next wave, and a learned prior
        p32 = WavePosterior{Float32}(post)
        fc = predict(post, 0:21; logincidence_mean = LOGX30, logincidence_std = 0.05, rng = Xoshiro(81))
        fc32 = predict(p32, 0:21; logincidence_mean = LOGX30, logincidence_std = 0.05, rng = Xoshiro(81))
        @test fc32 isa WaveForecast{Float32} && fc isa WaveForecast{Float64}
        @test eltype(fc32.growth_rate) == eltype(fc32.logincidence) == eltype(fc32.incidence) == Float32
        @test fc32.h == fc.h && fc32.t == fc.t && fc32.tanchor == fc.tanchor
        @test fc32.logincidence ≈ fc.logincidence rtol = 1e-5
        @test fc32.growth_rate ≈ fc.growth_rate rtol = 1e-4
        @test length.(fc32.nextwaves) == length.(fc.nextwaves)
        @test all(ν -> ν isa Vector{Tuple{Float64, WaveParams{Float32}}}, fc32.nextwaves)
        @test median(fc32).incidence ≈ median(fc).incidence rtol = 1e-4
        @test quantile(fc32, [0.1, 0.9]).logincidence ≈ quantile(fc, [0.1, 0.9]).logincidence rtol = 1e-4
        peak, peak32 = fc.incidence_peak, fc32.incidence_peak
        @test all(isapprox.(peak32.time, peak.time; rtol = 1e-4, nans = true))
        @test all(isapprox.(peak32.value, peak.value; rtol = 1e-4, nans = true))
        # Converting a computed forecast rounds it; its posterior is converted too.
        conv = WaveForecast{Float32}(fc)
        @test conv isa WaveForecast{Float32} && conv.posterior isa WavePosterior{Float32}
        @test isnothing(conv.posterior.chain) && conv.wave === fc.wave && conv.t === fc.t
        @test conv.logincidence == Float32.(fc.logincidence) && conv.growth_rate == Float32.(fc.growth_rate)
        @test isequal(conv.draw_peaks, [(a, Float32(x)) for (a, x) in fc.draw_peaks])  # (NaN, -Inf) if no peak
        @test all(ν -> ν isa Vector{Tuple{Float64, WaveParams{Float32}}}, conv.nextwaves)
        @test length.(conv.nextwaves) == length.(fc.nextwaves)
        @test all(isapprox.(conv.incidence_peak.time, peak.time; rtol = 1e-4, nans = true))
        @test WaveForecast{Float64}(conv) isa WaveForecast{Float64}
    end
    # A past wave's forecast reaches its end, T, though its rounded durations sum to T only approximately.
    post = PAST3_POSTS[1]
    p32 = WavePosterior{Float32}(post)
    fc, fc32 = predict(post, -20; rng = Xoshiro(82)), predict(p32, -20; rng = Xoshiro(82))
    @test fc32.t == fc.t && last(fc32.t) == post.wave.tstart + post.wave.T
    @test fc32.logincidence ≈ fc.logincidence rtol = 1e-5
    @test all(isapprox.(fc32.incidence_peak.time, fc.incidence_peak.time; rtol = 1e-4, nans = true))
    @test predict(p32; rng = Xoshiro(83)) isa WaveForecast{Float32}          # the whole wave
end

@testset "absolute time" begin
    # A wave keeps the times it is given; the model works on the time since its start, so a wave shifted by a
    # whole number of days fits and forecasts the same, at shifted times.
    s = 100
    wave = CurrentWave(R30, T30 .+ s; tstart = s, logincidence_mean = LOGX30, logincidence_std = 0.05)
    @test wave.t == T30 .+ s && wave.tstart == s
    @test CurrentWave(R30, T30 .+ s).tstart == s                               # starts at its first time
    post = fit(WaveModel(; prior = DefaultPrior(; duration = 65)), wave; SMALL..., rng = Xoshiro(63))
    @test post[:A_peak] == CURR[:A_peak] && post[:T] == CURR[:T]
    fc, fc0 = predict(post, 0:21; rng = Xoshiro(84)), predict(CURR, 0:21; rng = Xoshiro(84))
    @test fc.t == fc0.t .+ s && fc.tanchor == fc0.tanchor + s && first(fc.t) == last(wave.t)
    @test fc.h == fc0.h && fc.logincidence == fc0.logincidence
    @test wave.trel == T30 && fc.trel == fc0.t && :trel in propertynames(wave) && :τ ∉ propertynames(wave)
    @test isequal(first.(fc.draw_peaks), first.(fc0.draw_peaks) .+ s)
    @test all(map((ν, ν0) -> first.(ν) == first.(ν0) .+ s, fc.nextwaves, fc0.nextwaves))
    @test isequal(fc.incidence_peak.time, fc0.incidence_peak.time .+ s)
    # A past wave ends at tstart + T; its horizons count back from there, down to the start.
    p = PAST3_POSTS[1]
    w = p.wave
    shifted = PastWave(w.growth_rate_mean, w.t .+ s; T = w.T, tstart = w.tstart + s,
        logincidence_mean = w.logincidence_mean, logincidence_std = w.logincidence_std)
    ps = EpidemicRates.WavePosterior(p.model, shifted, p.retcode, p.stats, p.chain, p.wave_params,
        p.residual_params)
    whole = predict(ps, -w.T; rng = Xoshiro(85))
    @test first(whole.t) == s && last(whole.t) == s + w.T
    @test whole.logincidence == predict(p, -w.T; rng = Xoshiro(85)).logincidence
    @test predict(ps; rng = Xoshiro(86)).t == shifted.t
    @test_throws ArgumentError PastWave([0.0, 0.0], [0, 3]; T = 2)              # beyond tstart + T
end
