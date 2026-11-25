## Plotting ##

# Recipes for Plots.jl: `plot(post)` and `plot(fc)`, with the Estimate solid and the Forecast dotted (short
# dashes at its width), its bands lighter, as observed and projected are drawn in weather, climate and
# central-bank fan charts, both in colour 1 (or the `color` given), and the data in black (or the `markercolor`
# given), its error bands in the same colour as its dots. `intervals` gives the coverage levels of the central
# intervals drawn as bands around the median (`true` the default levels, `()` or `0` the median only, `false`
# neither), each with opacity 1/(number of levels + 1) so that they stack, and `samples` the number of
# draws drawn as thin lines (`true` all, `false` none), with opacity 1/√samples. `data` draws the data as
# dots over the intervals of their error: `true` at the levels of `intervals`, a level or levels of its
# own, `()` or `0` the dots alone, `false` no data. Plural, as Base's `dims` and
# SciML's `idxs`: one or several.

# Not `levels`, which Plots reserves for contours and validates on every series.
const _INTERVALS = [0.5, 0.9]

# The interval levels, widest first; `nothing` for no median and no bands.
_levels(intervals::Bool) = intervals ? _levels(_INTERVALS) : nothing
# A level of 0 is the zero-width interval, the median alone, which is drawn anyway.
function _levels(intervals)
    lv = sort(unique(Float64[x for x in intervals]); rev = true)
    all(0 .≤ lv .< 1) || throw(DomainError(intervals, "intervals must lie in [0, 1)."))
    return filter(>(0), lv)
end

_alpha(levels) = 1 / (length(levels) + 1)

# The user's `color` (an alias of `seriescolor`) is the Estimate's, so it is taken off the attributes that
# every series inherits, where it would colour the data and the Forecast too. `markercolor` colours the data.
_take_color!(d) = pop!(d, :seriescolor, 1)

# The Forecast's bands, at this fraction of the Estimate's opacity: lighter, but as easy to read.
const _FORECAST_FADE = 2 / 3

# The levels of the data's error bands, or `nothing` for no data.
_data_levels(data::Bool, lv) = data ? something(lv, Float64[]) : nothing
_data_levels(data, _) = _levels(data)

function _nsamples(samples, n)
    samples isa Bool && return samples ? n : 0
    0 ≤ samples ≤ n ||
        throw(ArgumentError("samples = $samples is outside 0:$n, the number of draws."))
    return Int(samples)
end

# Data as dots over the central intervals of its error at the levels, mapped by the monotone `f` (`exp` for
# the incidence, so that the intervals stay exact). The bands take the dots' colour at half the opacity of
# the model's, so that black data sit lighter than the model behind it.
struct _DataPlot{F}
    t::Vector{Float64}
    mean::Vector{Float64}
    std::Vector{Float64}
    f::F
    levels::Vector{Float64}
end
function _DataPlot(t, mean, std, f, levels)
    _DataPlot(collect(Float64, t), collect(Float64, mean),
        collect(Float64, std), f, isnothing(levels) ? Float64[] : levels)
end

@recipe function f(d::_DataPlot)
    c = get(plotattributes, :markercolor, :black)
    if any(>(0), d.std)
        for p in d.levels
            z = quantile(Normal(), (1 + p) / 2)
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := d.f.(d.mean .+ z .* d.std)
                fillalpha --> _alpha(d.levels) / 2
                seriescolor := c
                fillcolor := c
                d.t, d.f.(d.mean .- z .* d.std)
            end
        end
    end
    @series begin
        seriestype := :scatter
        label := "Data"
        markersize --> 2
        markerstrokewidth --> 0
        seriescolor := c
        d.t, d.f.(d.mean)
    end
end

# Draws × times trajectories `X` at times `t`: `k` of the draws as thin lines (spread evenly over the draws,
# so over every chain), then the bands at the levels and the median, labelled `name`. An Estimate is solid; a
# Forecast dotted, its bands and samples lighter (the samples stay solid, since dots at their width are noise).
# With samples alone the label goes on an empty series of full opacity, since a legend entry takes its series'
# opacity.
struct _Trajectories{C}
    t::Vector{Float64}
    X::Matrix{Float64}
    color::C
    name::String
    levels::Union{Nothing, Vector{Float64}}
    k::Int
    forecast::Bool
end

_linestyle(tr::_Trajectories) = tr.forecast ? :dot : :solid
_fade(tr::_Trajectories) = tr.forecast ? _FORECAST_FADE : 1

@recipe function f(tr::_Trajectories)
    t, X, k = tr.t, tr.X, tr.k
    if k > 0
        rows = unique(round.(Int, range(1, size(X, 1); length = k)))
        @series begin
            seriescolor := tr.color
            linewidth --> 0.5
            linealpha --> _fade(tr) / sqrt(length(rows))
            label := ""
            repeat([t; NaN], length(rows)),
            vec([permutedims(X[rows, :]); fill(NaN, 1, length(rows))])
        end
        if isnothing(tr.levels)
            @series begin
                seriescolor := tr.color
                label := tr.name
                linealpha := 1
                linestyle := _linestyle(tr)
                [first(t)], [NaN]
            end
        end
    end
    # No early `return` here: inside a recipe it would drop the series already made.
    if !isnothing(tr.levels)
        for p in tr.levels
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := [quantile(c, (1 + p) / 2) for c in eachcol(X)]
                fillalpha --> _alpha(tr.levels) * _fade(tr)
                seriescolor := tr.color
                t, [quantile(c, (1 - p) / 2) for c in eachcol(X)]
            end
        end
        @series begin
            label := tr.name
            linewidth --> 3
            linestyle := _linestyle(tr)
            seriescolor := tr.color
            t, [median(c) for c in eachcol(X)]
        end
    end
end

# The rates of each draw at times `t`: the four-phase wave, plus the residual conditioned on the wave's data.
function _rates(post, t, residual)
    R = [growth_rate(θ, s) for θ in vec(post.wave_params), s in t]
    residual || return R
    return R .+ _residual_paths(Random.default_rng(), post.model.residual, post, t)
end

# The times at which to draw the estimate: a fine grid, or the observations for white noise.
function _estimate_times(r, w, tend, npoints, residual)
    residual && r isa WhiteResidual ? w.t[w.t .≤ tend] :
    collect(range(0, tend; length = npoints))
end

# The horizons of a plotted forecast: the observations' step for white noise, which has no meaning between
# them, and a fine grid otherwise.
function _forecast_horizons(r, w, hmax, npoints, residual)
    residual && r isa WhiteResidual && return collect(0:_step(w):max(hmax, _step(w)))
    return collect(range(0, hmax; length = npoints))
end

# A current wave's forecast continues each draw into the waves after it, as `predict` does; past its own
# end a draw would otherwise contribute a rate of zero. `residual = false` draws the four-phase wave r(t; θ)
# alone, without the residual f.
@recipe function f(post::WavePosterior; intervals = _INTERVALS,
        samples = false, data = true, npoints = 200,
        nextwave = _with_wave(post.model.prior, post), residual = true)
    w = post.wave
    lv = _levels(intervals)
    k = _nsamples(samples, length(post))
    c = _take_color!(plotattributes)
    xguide --> "Time since wave start"
    yguide --> "Growth rate"
    legend --> :topright
    dl = _data_levels(data, lv)
    if !isnothing(dl)
        @series begin
            _DataPlot(w.t, w.growth_rate_mean, w.growth_rate_std, identity, dl)
        end
    end
    tend = w isa PastWave ? w.T : w.tlast
    tg = _estimate_times(post.model.residual, w, tend, npoints, residual)
    @series begin
        _Trajectories(tg, _rates(post, tg, residual), c, "Estimate", lv, k, false)
    end
    if w isa CurrentWave
        h = _forecast_horizons(
            post.model.residual, w, max(0, median(vec(post[:T])) - w.tlast), npoints,
            residual)
        fc = _forecast(post, w.tlast .+ h, w.tlast; nextwave, residual)
        @series begin
            _Trajectories(fc.t, fc.growth_rate, c, "Forecast", lv, k, true)
        end
    end
end

function _forecast_data(fc, target, levels)
    isnothing(levels) && return nothing
    w = fc.wave
    target === :growth_rate &&
        return _DataPlot(w.t, w.growth_rate_mean, w.growth_rate_std, identity, levels)
    isnothing(w.logincidence_mean) && return nothing
    f = target === :incidence ? exp : identity
    return _DataPlot(w.t, w.logincidence_mean, w.logincidence_std, f, levels)
end

const _GUIDES = (
    growth_rate = "Growth rate", logincidence = "Log incidence", incidence = "Incidence")

# `plot(fc)` draws the incidence and `plot(fc, :growth_rate)` or `plot(fc, :logincidence)` the others.
# Split at the last observation: an Estimate where a forecast that starts earlier overlaps the data, and
# the Forecast after it, sharing the point at the split. Behind them, the data: the wave's growth rates or
# its log incidence.
@recipe f(fc::WaveForecast) = (fc, :incidence)

@recipe function f(fc::WaveForecast, target::Symbol;
        intervals = _INTERVALS, samples = false, data = true)
    target in keys(_GUIDES) ||
        throw(ArgumentError("plot a forecast's :growth_rate, :logincidence or \
        :incidence, not :$target."))
    X = getproperty(fc, target)
    lv = _levels(intervals)
    k = _nsamples(samples, size(X, 1))
    c = _take_color!(plotattributes)
    dp = _forecast_data(fc, target, _data_levels(data, lv))
    if !isnothing(dp)
        @series begin
            dp
        end
    end
    j = findlast(≤(_tend(fc.wave)), fc.t)
    segments = isnothing(j) || j == 1 ? [(1:length(fc.t), "Forecast", true)] :
               [(1:j, "Estimate", false), (j:length(fc.t), "Forecast", true)]
    xguide --> "Time since wave start"
    yguide --> _GUIDES[target]
    legend --> :topright
    for (idx, name, forecast) in segments
        length(idx) < 2 && continue
        @series begin
            _Trajectories(fc.t[idx], X[:, idx], c, name, lv, k, forecast)
        end
    end
end
