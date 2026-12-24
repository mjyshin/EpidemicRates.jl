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

@testset "samples over bands do not widen the y-axis" begin
    fc = predict(CURR, 30; nextwave = nothing)
    ylims(series) = unique(get(s.plotattributes, :ylims, nothing) for s in series)
    @test ylims(recipe(fc)) == ylims(recipe(fc; intervals = false, samples = 4)) == [nothing]
    lo, hi = only(ylims(recipe(fc; samples = 10)))
    X = fc.incidence[:, fc.t .≥ fc.wave.tlast]
    @test lo ≤ minimum(quantile(c, 0.05) for c in eachcol(X)) &&
          hi ≥ maximum(quantile(c, 0.95) for c in eachcol(X))
    @test hi < maximum(X)                                  # the extreme draws lie outside
    @test lo ≤ minimum(exp.(fc.wave.logincidence_mean))   # the data inside
    @test ylims(recipe(fc; samples = 10, ylims = (0, 1))) == [(0, 1)]   # the user's own
    @test only(ylims(recipe(CURR; samples = 10))) isa Tuple   # the posterior's rates too
    @test ylims(recipe(CURR)) == [nothing]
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

    # samples draws thin lines behind the bands, spread over the draws, with opacity 1/√samples.
    series = recipe(fc; samples = 16)
    @test labels(series) ==
          ["", "", "Data", "", "", "", "Estimate", "", "", "", "", "Forecast"]
    lines = series[4]
    @test lines.plotattributes[:linealpha] == 1 / 4 &&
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
    @test alone[2].plotattributes[:linealpha] == 1 / 2 &&
          alone[4].plotattributes[:linealpha] ≈ 1 / 3   # Forecast's lighter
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
    wave = recipe(CURR.wave, :incidence; fillcolor = :green)
    @test wave[1].plotattributes[:seriescolor] == :green && wave[end].plotattributes[:seriescolor] == 1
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
    @test recipe(fc; samples = 4, linealpha = 0.5)[4].plotattributes[:linealpha] ≈ 0.5 / 2
    @test recipe(fc; markeralpha = 0.5)[3].plotattributes[:markeralpha] == 0.5
    wave = recipe(CURR.wave, :incidence; seriesalpha = 0.5)
    @test wave[1].plotattributes[:fillalpha] ≈ 1 / 6 && wave[end].plotattributes[:linealpha] == 0.5
    @test_throws ArgumentError recipe(fc; fillalpha = -1)
end

@testset "a wave: its data as an Estimate" begin
    w = PastWave(PAST3[1]; growth_rate_std = 0.002)
    series = recipe(w)
    @test labels(series) == ["", "", "Data"]
    line = series[3]
    @test line.args == (w.t, w.growth_rate_mean)
    @test line.plotattributes[:linewidth] == 3 && line.plotattributes[:seriescolor] == 1
    @test line.plotattributes[:yguide] == "Growth rate" &&
          line.plotattributes[:xguide] == "Time since wave start"
    @test series[1].plotattributes[:fillrange] ≈ w.growth_rate_mean .+ z90 * 0.002   # widest first
    @test series[2].plotattributes[:fillrange] ≈ w.growth_rate_mean .+ z50 * 0.002
    @test all(i -> series[i].plotattributes[:fillalpha] == 1 / 3, (1, 2))   # as the Estimate's bands
    @test all(i -> series[i].plotattributes[:seriescolor] == 1, (1, 2))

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
        linewidth = 2)   # Plots turns `color` into `seriescolor`
    @test labels(custom) == ["", "", "Current"] &&
          all(s -> s.plotattributes[:seriescolor] == :red, custom)
    @test custom[3].plotattributes[:linewidth] == 2
    @test_throws ArgumentError recipe(CURR_PRIOR.wave, :incidence)   # no log incidence
    @test_throws ArgumentError recipe(w, :rate)
end
