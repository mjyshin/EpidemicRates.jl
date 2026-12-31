# A posterior with its wave replaced, to plot the same draws against other data.
const z90, z50 = 1.6448536269514722, 0.6744897501960817

@testset "a posterior: data, Estimate and Forecast" begin
    post = with_wave(PAST3_POSTS[1], PastWave(PAST3[1]; growth_rate_std = 0.002))
    series = recipe(post)
    @test labels(series) == ["", "", "Data", "", "", "Estimate"]
    @test series[1].plotattributes[:fillrange] ≈ post.wave.growth_rate_mean .+ z90 * 0.002   # widest first
    @test series[2].plotattributes[:fillrange] ≈ post.wave.growth_rate_mean .+ z50 * 0.002
    @test series[6].plotattributes[:seriescolor] == 1 &&
          series[6].plotattributes[:linewidth] == 3
    @test all(i -> series[i].plotattributes[:fillalpha] == 1 / 6, (1, 2)) &&
          all(i -> series[i].plotattributes[:fillalpha] == 1 / 3, (4, 5))
    three = recipe(post; intervals = [0.5, 0.8, 0.9, 0.9])
    @test count(
        s -> haskey(s.plotattributes, :fillrange) &&
             s.plotattributes[:seriescolor] == 1, three) == 3
    @test three[5].plotattributes[:fillalpha] == 1 / 4 &&
          three[1].plotattributes[:fillalpha] == 1 / 8

    series = recipe(CURR)
    @test labels(series) == ["Data", "", "", "Estimate", "", "", "", "Forecast"]   # no growth-rate error, no bands
    forecast = series[end - 1]                                   # the median; its legend entry is last
    @test forecast.plotattributes[:seriescolor] == 1 &&
          forecast.plotattributes[:linestyle] == :dot
    @test first(forecast.args[1]) == 30
    @test abs(last(forecast.args[1]) - median(vec(CURR[:T]))) ≤ 1
    @test allequal(round.(diff(forecast.args[1]); digits = 8))  # the GP residual on an even fine grid
    @test EpidemicRates._forecast_horizons(WhiteResidual(), CURR.wave, 5, 100, true) == 0:5  # white: the data's step
    band(next) = recipe(CURR; nextwave = next)[end - 2].plotattributes[:fillrange]
    @test band(WaveParams(θtrue; A_peak = 0.03)) != band(nothing)   # the plotted forecast uses the next wave
    smooth = only(filter(s -> get(s.plotattributes, :label, "") == "Estimate", recipe(CURR; residual = false)))
    tg, med = smooth.args
    @test length(tg) == 200 &&
          med ≈ [median([growth_rate(θ, s) for θ in vec(CURR.wave_params)]) for s in tg]
end

@testset "a forecast: the quantity, the split, the data" begin
    fc = predict(CURR, -7:20; nextwave = nothing)
    s = fc.wave.logincidence_std
    series = recipe(fc)                                          # the incidence by default
    @test labels(series) == ["", "", "Data", "", "", "Estimate", "", "", "", "Forecast"]
    @test series[6].args[1] == 23:30 && series[9].args[1] == 30:50
    # One colour; the Estimate solid, the Forecast dotted with bands at 2/3 of the opacity.
    @test series[6].plotattributes[:seriescolor] ==
          series[9].plotattributes[:seriescolor] == 1
    @test series[6].plotattributes[:linestyle] == :solid &&
          series[9].plotattributes[:linestyle] == :dot
    @test series[4].plotattributes[:fillalpha] == 1 / 3 &&
          series[7].plotattributes[:fillalpha] ≈ 2 / 9
    @test series[3].args == (T30, exp.(LOGX30)) &&
          series[3].plotattributes[:seriescolor] == :black
    @test series[1].args[2] ≈ exp.(LOGX30 .- z90 .* s) &&
          series[1].plotattributes[:fillrange] ≈ exp.(LOGX30 .+ z90 .* s)
    @test series[1].plotattributes[:seriescolor] == :black &&
          series[1].plotattributes[:fillalpha] == 1 / 6
    @test recipe(fc, :logincidence)[3].args == (T30, LOGX30)
    rates = recipe(fc, :growth_rate)
    @test labels(rates) == ["Data", "", "", "Estimate", "", "", "", "Forecast"]   # no growth-rate error, no bands
    @test rates[1].args == (T30, CURR.wave.growth_rate_mean)
    @test_throws ArgumentError recipe(fc, :T_zero)
    @test labels(recipe(predict(CURR, 0:20; nextwave = nothing))) ==
          ["", "", "Data", "", "", "", "Forecast"]
    @test labels(recipe(predict(PAST3_POSTS[1]))) == ["", "", "Data", "", "", "Estimate"]   # a hindcast
    late = recipe(predict(PAST3_POSTS[1], -14))                       # started late, within the data
    @test labels(late) == ["", "", "Data", "", "", "Estimate"]
    @test first(last(late).args) == PAST3[1].T .+ (-14:0)
end

@testset "every series carries the axis guides" begin
    # The guides are subplot attributes, which a series takes as they are when it is made: any one series that
    # misses them, when it is the only one drawn, leaves the axes unlabelled.
    past = PAST3_POSTS[1]
    guided(series) = !isempty(series) && all(series) do s
        haskey(s.plotattributes, :xguide) && haskey(s.plotattributes, :yguide) &&
            haskey(s.plotattributes, :legend)
    end
    for x in ((past,), (CURR,), (PAST3[1],), (PAST3[1], :incidence))
        @test guided(recipe(x...))
    end
    for fc in (predict(past), predict(past, -14), predict(past, 0),              # one time: the data alone
               predict(CURR, 0:20; nextwave = nothing), predict(CURR, 0; nextwave = nothing)),
        target in (:incidence, :logincidence, :growth_rate)
        @test guided(recipe(fc, target))
        @test guided(recipe(fc, target; samples = 3, intervals = false))
        @test guided(recipe(fc, target; data = false, intervals = false))      # nothing drawn but the axes
    end
    @test guided(recipe(past; data = false, intervals = false))
    @test labels(recipe(predict(past, 0); data = false)) == [""]               # an empty series, unlabelled
end

@testset "the y-axis is Plots' own" begin
    # No limits set, with bands or samples or neither: Plots spans every series, unless given `ylims`.
    fc = predict(CURR, 30; nextwave = nothing)
    ylims(series) = unique(get(s.plotattributes, :ylims, nothing) for s in series)
    for series in (recipe(fc), recipe(fc; samples = 10), recipe(fc; intervals = false, samples = 4),
        recipe(CURR; samples = 10))
        @test ylims(series) == [nothing]
    end
    @test ylims(recipe(fc; samples = 10, ylims = (0, 1))) == [(0, 1)]
end

@testset "a posterior's samples run on through the last observation" begin
    # The Estimate's and the Forecast's samples are one draw of the residual, meeting at the last observation.
    series = filter(s -> get(s.plotattributes, :linewidth, nothing) == 0.5, recipe(CURR; samples = 8))
    (te, ye), (tf, yf) = series[1].args, series[2].args
    ends = findall(isnan, te) .- 1                       # each sample's last point, before its NaN
    starts = [1; findall(isnan, tf)[1:(end - 1)] .+ 1]
    @test te[ends] == tf[starts] && ye[ends] ≈ yf[starts]
end

@testset "a user's label names the plot once" begin
    fc = predict(CURR, -7:20; nextwave = nothing)
    lab = "Wave 1"
    # On the Forecast's median (dotted) if any, or else the Estimate's; or else the samples, or else the data.
    @test labels(recipe(fc; label = lab)) == ["", "", "", "", "", "", "", "", "", lab]
    @test labels(recipe(fc; label = lab, intervals = false, samples = 4)) ==
          ["", "", "", "", lab]
    @test labels(recipe(fc; label = lab, intervals = false)) == [lab]
    @test labels(recipe(CURR; label = lab)) == ["", "", "", "", "", "", "", lab]
    @test labels(recipe(predict(CURR, 0:20; nextwave = nothing); label = lab)) ==
          ["", "", "", "", "", "", lab]                                # a forecast alone
    @test labels(recipe(PAST3_POSTS[1]; label = lab)) == ["", "", "", lab]   # rates without error bands
    hindcast = predict(PAST3_POSTS[1])
    @test labels(recipe(hindcast; label = lab)) == ["", "", "", "", "", lab]  # its Forecast is a point
    @test labels(recipe(hindcast; label = lab, intervals = false, samples = 4)) ==
          ["", "", lab]   # dots, samples, the entry
    @test count(!isempty, labels(recipe(fc, :growth_rate; label = lab))) ==
          count(!isempty, labels(recipe(fc, :logincidence; label = lab))) == 1   # every quantity
    # The Forecast's median is as light as its bands, with its legend entry on an empty series of full
    # opacity, so that every entry is opaque; the Estimate's median keeps its full opacity and its entry.
    series = recipe(fc)
    entry(name) = findfirst(s -> s.plotattributes[:label] == name, series)
    i = entry("Forecast")
    @test series[i - 1].plotattributes[:linealpha] ≈ 2 / 3 &&
          series[i - 1].plotattributes[:label] == ""
    @test series[i].plotattributes[:linealpha] == 1 && all(isnan, series[i].args[2])
    @test series[i].plotattributes[:linestyle] == :dot
    @test get(series[entry("Estimate")].plotattributes, :linealpha, 1) == 1
    i = findfirst(==(lab), labels(recipe(fc; label = lab)))
    @test recipe(fc; label = lab)[i].plotattributes[:linealpha] == 1   # a user's label too
end

@testset "samples and toggles" begin
    fc = predict(CURR, -7:20; nextwave = nothing)

    # samples draws thin lines behind the bands, spread over the draws, with opacity √(2/samples).
    series = recipe(fc; samples = 16)
    @test labels(series) ==
          ["", "", "Data", "", "", "", "Estimate", "", "", "", "", "Forecast"]
    lines = series[4]
    @test lines.plotattributes[:linealpha] ≈ √2 / 4 &&
          lines.plotattributes[:linewidth] == 0.5
    x, y = lines.args
    @test count(isnan, x) == 16 && length(x) == 16 * (8 + 1)
    @test y[1:8] == fc.incidence[1, 1:8] && y[(end - 8):(end - 1)] == fc.incidence[end, 1:8]
    @test length(recipe(fc; samples = true)[4].args[1]) == 200 * 9
    @test_throws ArgumentError recipe(fc; samples = 201)

    # intervals: () the median alone, false neither (the label then on an empty series of full opacity), a
    # number one band.
    @test labels(recipe(fc; intervals = ())) == ["Data", "Estimate", "", "Forecast"]
    alone = recipe(fc; intervals = false, samples = 4)
    @test labels(alone) == ["Data", "", "Estimate", "", "Forecast"]
    @test alone[3].plotattributes[:linealpha] == 1 && all(isnan, alone[3].args[2])
    @test alone[3].plotattributes[:seriescolor] == alone[2].plotattributes[:seriescolor] ==
          1
    @test alone[5].plotattributes[:linestyle] == :dot &&
          !haskey(alone[4].plotattributes, :linestyle)
    @test alone[2].plotattributes[:linealpha] ≈ alone[4].plotattributes[:linealpha] ≈ √2 / 2   # alike
    @test labels(recipe(fc; intervals = false)) == ["Data"]
    one = recipe(fc; intervals = 0.9)
    @test labels(one) == ["", "Data", "", "Estimate", "", "", "Forecast"] &&
          one[3].plotattributes[:fillalpha] == 1 / 2
    @test labels(recipe(fc; intervals = true)) == labels(recipe(fc))
    @test_throws DomainError recipe(fc; intervals = [0.5, 1.2])
    @test labels(recipe(fc; intervals = 0)) == labels(recipe(fc; intervals = 0.0)) ==
          labels(recipe(fc; intervals = ()))   # zero width
    @test labels(recipe(fc; intervals = [0, 0.9])) == labels(recipe(fc; intervals = 0.9))
    @test_throws DomainError recipe(fc; intervals = -0.1)

    # data: true at the levels of intervals, its own levels, () or 0 the dots alone, false none.
    @test labels(recipe(fc; data = false)) == ["", "", "Estimate", "", "", "", "Forecast"]
    @test labels(recipe(fc; data = ())) == labels(recipe(fc; data = 0)) ==
          ["Data", "", "", "Estimate", "", "", "", "Forecast"]
    own = recipe(fc; data = 0.9)
    @test labels(own) == ["", "Data", "", "", "Estimate", "", "", "", "Forecast"]
    @test own[1].plotattributes[:fillrange] ≈
          exp.(LOGX30 .+ z90 .* fc.wave.logincidence_std)
    @test labels(recipe(fc; intervals = 0.9)) ==
          ["", "Data", "", "Estimate", "", "", "Forecast"]   # data follow
    @test labels(recipe(fc; intervals = false, data = [0.5, 0.9])) == ["", "", "Data"]
    @test labels(recipe(fc; intervals = false, samples = 5, data = false)) ==
          ["", "Estimate", "", "Forecast"]
    @test labels(recipe(CURR; data = false)) == ["", "", "Estimate", "", "", "", "Forecast"]
    @test_throws DomainError recipe(fc; data = 1.5)
    @test labels(recipe(CURR; samples = 10, intervals = ())) ==
          ["Data", "", "Estimate", "", "", "Forecast"]
end

@testset "colours: color the model, markercolor the data" begin
    fc = predict(CURR, -7:20; nextwave = nothing)
    colour(series, name) = [s.plotattributes[:seriescolor]
                            for s in series if s.plotattributes[:label] == name]
    series = recipe(fc; seriescolor = 2, samples = 4)              # Plots turns `color` into `seriescolor`
    @test all(s -> s.plotattributes[:seriescolor] == 2, series[4:7])   # samples, bands, median
    @test all(s -> s.plotattributes[:seriescolor] == 2, series[8:end])  # and the Forecast
    @test all(s -> s.plotattributes[:seriescolor] == :black, series[1:3])   # and the data theirs
    series = recipe(fc; markercolor = :red)
    @test all(s -> s.plotattributes[:seriescolor] == :red, series[1:3])
    @test series[1].plotattributes[:fillcolor] == :red              # the bands follow the dots
    @test colour(series, "Estimate") == [1]
    @test colour(recipe(CURR; seriescolor = :purple), "Estimate") == [:purple]
    @test colour(recipe(CURR; seriescolor = :purple), "Forecast") == [:purple]
    # `linecolor` and `fillcolor` take the place of `color` for the model's lines or bands, not the data's.
    isband(s) = haskey(s.plotattributes, :fillrange)
    series = recipe(fc; seriescolor = 2, linecolor = :red, fillcolor = :green, samples = 4)
    model = series[4:end]
    @test all(s -> s.plotattributes[:seriescolor] == :green, filter(isband, model))
    @test all(s -> s.plotattributes[:seriescolor] == :red, filter(!isband, model))
    @test all(s -> s.plotattributes[:seriescolor] == :black, series[1:3]) &&
          series[1].plotattributes[:fillcolor] == :black
    @test !any(s -> haskey(s.plotattributes, :linecolor), series)   # not passed on to the data
    wave = recipe(CURR.wave, :incidence; seriescolor = :green)              # a wave's `color` is its data's
    @test all(s -> s.plotattributes[:seriescolor] == :green, wave)
end

@testset "opacities: the user's alphas scale the recipes'" begin
    fc = predict(CURR, -7:20; nextwave = nothing)
    alphas(series, k) = [get(s.plotattributes, k, nothing) for s in series]
    base = recipe(fc)
    half = recipe(fc; fillalpha = 0.5)                     # Plots turns `fα` into `fillalpha`
    @test alphas(half, :fillalpha)[[1, 4, 7]] ≈ alphas(base, :fillalpha)[[1, 4, 7]] ./ 2
    @test alphas(half, :linealpha) == alphas(base, :linealpha)
    more = recipe(fc; seriesalpha = 1.5)                   # and `alpha`, `α` into `seriesalpha`: all of them
    @test more[9].plotattributes[:linealpha] ≈ 1           # the Forecast's median, 2/3 × 1.5
    @test more[6].plotattributes[:linealpha] == 1          # the Estimate's, capped at 1
    @test alphas(more, :fillalpha)[[1, 4, 7]] ≈ alphas(base, :fillalpha)[[1, 4, 7]] .* 1.5
    @test !any(s -> haskey(s.plotattributes, :seriesalpha), more)   # not passed on to set them all
    lines = recipe(fc; seriesalpha = 1.5, fillalpha = 1)   # a specific opacity replaces `alpha`
    @test alphas(lines, :fillalpha) == alphas(base, :fillalpha) && lines[9].plotattributes[:linealpha] ≈ 1
    @test recipe(fc; seriesalpha = 0.5, markeralpha = 1)[3].plotattributes[:markeralpha] == 1
    @test recipe(fc; samples = 4, linealpha = 0.5)[4].plotattributes[:linealpha] ≈ 0.5 * √2 / 2
    @test recipe(fc; markeralpha = 0.5)[3].plotattributes[:markeralpha] == 0.5
    wave = recipe(CURR.wave, :incidence; seriesalpha = 0.5)
    @test wave[1].plotattributes[:fillalpha] ≈ 1 / 12 && wave[end].plotattributes[:markeralpha] == 0.5
    @test_throws ArgumentError recipe(fc; fillalpha = -1)
end

@testset "a wave: its data, as in a forecast's plot" begin
    w = PastWave(PAST3[1]; growth_rate_std = 0.002)
    series = recipe(w)
    @test labels(series) == ["", "", "Data"]
    dots = series[3]
    @test dots.args == (w.t, w.growth_rate_mean)
    @test dots.plotattributes[:seriestype] == :scatter && dots.plotattributes[:seriescolor] == :black
    @test dots.plotattributes[:yguide] == "Growth rate" &&
          dots.plotattributes[:xguide] == "Time"
    @test series[1].plotattributes[:fillrange] ≈ w.growth_rate_mean .+ z90 * 0.002   # widest first
    @test series[2].plotattributes[:fillrange] ≈ w.growth_rate_mean .+ z50 * 0.002
    @test all(i -> series[i].plotattributes[:fillalpha] == 1 / 6, (1, 2))   # as the forecast's data's bands
    @test all(i -> series[i].plotattributes[:seriescolor] == :black, (1, 2))
    # The same series as the data of a forecast of the wave.
    fc = predict(PAST3_POSTS[1])
    @test [s.args for s in recipe(fc.wave, :incidence)] == [s.args for s in recipe(fc)[1:3]]

    inc = recipe(w, :incidence)                                       # exp of the log incidence's intervals
    @test inc[3].args[2] ≈ exp.(w.logincidence_mean) &&
          inc[3].plotattributes[:yguide] == "Incidence"
    @test inc[1].plotattributes[:fillrange] ≈ exp.(w.logincidence_mean .+ z90 * 0.05)
    @test recipe(w, :logincidence)[3].args[2] == w.logincidence_mean
    @test labels(recipe(PAST3[1])) == ["Data"]                          # no error, no bands
    @test labels(recipe(w; intervals = false)) == labels(recipe(w; intervals = ())) ==
          ["Data"]
    @test labels(recipe(w; intervals = 0.9)) == ["", "Data"]

    cw = CURR.wave
    @test recipe(cw, :growth_rate)[end].args == (cw.t, cw.growth_rate_mean)
    custom = recipe(cw, :incidence; label = "Current", seriescolor = :red,
        markersize = 4)   # Plots turns `color` into `seriescolor`
    @test labels(custom) == ["", "", "Current"] &&
          all(s -> s.plotattributes[:seriescolor] == :red, custom)
    @test custom[3].plotattributes[:markersize] == 4
    @test_throws ArgumentError recipe(CURR_PRIOR.wave, :incidence)   # no log incidence
    @test_throws ArgumentError recipe(w, :rate)
end

@testset "the user's times" begin
    w = PAST3[1]
    dates = Date(2020, 3, 1) .+ Day.(Int.(w.t))
    at = recipe(dates, w, :incidence)                                  # a wave, at its observations' dates
    @test last(at).args == (dates, exp.(w.logincidence_mean)) && last(at).plotattributes[:xguide] == "Time"
    @test only(recipe(dates, w)).args == (dates, w.growth_rate_mean)    # the growth rate by default
    @test_throws DimensionMismatch recipe(dates[2:end], w)

    fc = predict(CURR, -7:20; nextwave = nothing)
    when = Date(2020, 4, 1) .+ Day.(-7:20)
    clock, user = recipe(fc), recipe(when, fc)
    @test length(user) == length(clock) - 3                            # all but the data's three series
    @test isequal([s.args[2] for s in user], [s.args[2] for s in clock[4:end]])   # the same values,
    @test all(s -> eltype(s.args[1]) == Date, user)                    # at the dates
    @test labels(user) == labels(clock)[4:end]
    @test recipe(when, fc, :growth_rate)[end - 1].args[2] == recipe(fc, :growth_rate)[end - 1].args[2]
    @test_throws DimensionMismatch recipe(when[2:end], fc)
    @test_throws ArgumentError recipe(when, fc; data = true)           # the data have the wave's times
    @test labels(recipe(when, fc; data = false)) == labels(user)

    # Samples are a series a draw on dates, which cannot hold the NaN that joins them on numbers.
    ns = count(s -> get(s.plotattributes, :linewidth, nothing) == 0.5, recipe(when, fc; samples = 4))
    @test ns == 2 * 4                                                  # the Estimate's and the Forecast's
    @test count(s -> get(s.plotattributes, :linewidth, nothing) == 0.5, recipe(fc; samples = 4)) == 2
    hours = DateTime(2020, 4, 1) .+ Dates.Hour.(0:(length(fc.t) - 1))
    @test all(s -> eltype(s.args[1]) == DateTime, recipe(hours, fc))
    numbers = 100 .+ fc.t                                              # or any numbers
    @test recipe(numbers, fc)[end - 1].args[1] == numbers[findlast(≤(last(fc.wave.t)), fc.t):end]   # its median
end

@testset "trel: the time since the start" begin
    # On a wave shifted 100 days, trel = true draws every series 100 days earlier, at the model's times.
    cw = CURR.wave
    shifted = CurrentWave(cw.growth_rate_mean, cw.t .+ 100; tstart = 100,
        logincidence_mean = cw.logincidence_mean, logincidence_std = cw.logincidence_std)
    post = with_wave(CURR, shifted)
    xs(series) = [s.args[1] for s in series]
    abs_, rel = recipe(post), recipe(post; trel = true)
    @test length(abs_) == length(rel) && all(xs(abs_) .≈ [x .+ 100 for x in xs(rel)])
    @test xs(rel) ≈ xs(recipe(CURR))                                       # as the unshifted wave's
    @test rel[end].plotattributes[:xguide] == "Time since the start" &&
          abs_[end].plotattributes[:xguide] == "Time"
    fc = predict(post, -7:20; nextwave = nothing)
    for q in (:incidence, :growth_rate)
        a, r = recipe(fc, q), recipe(fc, q; trel = true)
        @test labels(a) == labels(r) && all(xs(a) .≈ [x .+ 100 for x in xs(r)])
        @test first(xs(r)) == shifted.trel                                  # the data
    end
    w = PastWave(PAST3[1].growth_rate_mean, PAST3[1].t .+ 100; T = PAST3[1].T, tstart = 100)
    @test only(recipe(w; trel = true)).args[1] == PAST3[1].t &&
          only(recipe(w)).args[1] == w.t
    @test_throws ArgumentError recipe(w.t, w; trel = true)                  # the user's times
    @test_throws ArgumentError recipe(fc.t, fc; trel = true)
end

@testset "Float32 storage" begin
    # Plots of Float32 posteriors and forecasts draw the same series as their Float64 originals.
    p32 = WavePosterior{Float32}(CURR)
    @test labels(recipe(p32)) == labels(recipe(CURR))
    fc32 = predict(p32, 14; rng = Xoshiro(84))
    @test labels(recipe(fc32)) == labels(recipe(predict(CURR, 14; rng = Xoshiro(84))))
    @test labels(recipe(fc32, :growth_rate)) == labels(recipe(predict(CURR, 14; rng = Xoshiro(84)), :growth_rate))
end
