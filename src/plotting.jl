## Plotting ##

# Recipes for Plots.jl: `plot(post)` and `plot(fc)`, with the Estimate solid and the Forecast dotted (short
# dashes at its width), its bands lighter, as observed and projected are drawn in weather, climate and
# central-bank fan charts, both in colour 1 (or the `color` given, with `linecolor` and `fillcolor` for the
# lines or the bands alone), and the data in black (or the `markercolor` given), its error bands in the same
# colour as its dots. `intervals` gives the coverage levels of the central intervals drawn as bands around the
# median (`true` the default levels, `()` or `0` the median only, `false` neither), each with opacity 1/(number
# of levels + 1) so that they stack, and `samples` the number of draws drawn as thin lines (`true` all, `false`
# none), with opacity 1/√samples; over bands, they do not widen the y-axis, which spans the bands and the data
# unless `ylims` is given. `data` draws the data as dots over the intervals of their error: `true` at the
# levels of `intervals`, a level or levels of its own, `()` or `0` the dots alone, `false` no data. Plural, as
# Base's `dims` and SciML's `idxs`: one or several. A `label` given by the user names the plot by a single
# legend entry: on the Forecast's median if there is one (the dotted line, which marks a current wave), or else
# the Estimate's, or else on the samples, or else on the data; without it, the entries are "Data", "Estimate"
# and "Forecast". The opacities are relative, each capped at 1: `alpha` (`α`) scales them all, and `linealpha`,
# `markeralpha` and `fillalpha` (`fα`) take its place for the lines, the markers and the bands, as in Plots. So
# `fα = 0.5` halves every band, and `alpha = 1.5, fα = 1` brings out the lines and markers alone.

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

# The user's opacities as factors on the recipes' own, taken off the attributes that every series inherits,
# where Plots would set them absolutely. Plots has resolved the aliases: `alpha` and `α` arrive as `seriesalpha`,
# `fα` as `fillalpha`. A specific opacity replaces `alpha` for its part, as in Plots.
struct _Opacity
    line::Float64
    marker::Float64
    fill::Float64
end
function _take_opacity!(d)
    f = map((:seriesalpha, :linealpha, :markeralpha, :fillalpha)) do k
        a = pop!(d, k, nothing)
        isnothing(a) || a isa Real && a ≥ 0 ||
            throw(ArgumentError("$k = $a is not a nonnegative number."))
        a
    end
    all_ = something(f[1], 1)
    return _Opacity(something(f[2], all_), something(f[3], all_), something(f[4], all_))
end
_line(o::_Opacity, a) = min(1, o.line * a)
_marker(o::_Opacity, a) = min(1, o.marker * a)
_fill(o::_Opacity, a) = min(1, o.fill * a)

# The user's `color` (an alias of `seriescolor`) is the model's, its lines and bands, and `linecolor` and
# `fillcolor` take its place for the lines or the bands, as in Plots. They are taken off the attributes that
# every series inherits, where they would colour the data too. `markercolor` colours the data, its dots and
# their error bands.
struct _Colors{L, F}
    line::L
    fill::F
end
function _take_color!(d)
    c = pop!(d, :seriescolor, 1)
    return _Colors(something(pop!(d, :linecolor, nothing), c), something(pop!(d, :fillcolor, nothing), c))
end

# The Forecast's bands, samples and median, at this fraction of the Estimate's opacity: lighter, but as easy
# to read.
const _FORECAST_FADE = 2 / 3

# The levels of the data's error bands, or `nothing` for no data.
_data_levels(data::Bool, lv) = data ? something(lv, Float64[]) : nothing
_data_levels(data, _) = _levels(data)

# The legend entries of the data and of each set of trajectories in order, from the user's `label`, taken
# off the attributes that every series inherits. Without one, each part is named; with one, only the last
# trajectories drawn, the Forecast's if any (their median, or their samples), or else the data.
function _labels!(d, names, drawn)
    lab = pop!(d, :label, nothing)
    isnothing(lab) && return "Data", names
    drawn || return lab, fill("", length(names))
    return "", [i == lastindex(names) ? lab : "" for i in eachindex(names)]
end

# With samples over bands, the y-axis spans the widest band and the data with its error bands, not the
# samples, whose extreme draws would squash the bands; widened by 3% each side, as Plots widens its own. The
# user's `ylims` replaces it, and `ylims = :auto` spans every series again. `nothing` without bands or samples,
# or without a range to span.
function _band_ylims(Xs, levels, k, dp)
    (k > 0 && !isnothing(levels) && !isempty(levels)) || return nothing
    p = first(levels)
    lo, hi = Inf, -Inf
    for X in Xs, c in eachcol(X)
        lo, hi = min(lo, quantile(c, (1 - p) / 2)), max(hi, quantile(c, (1 + p) / 2))
    end
    if !isnothing(dp)
        z = isempty(dp.levels) || !any(>(0), dp.std) ? 0.0 :
            quantile(Normal(), (1 + first(dp.levels)) / 2)
        lo = min(lo, minimum(dp.f.(dp.mean .- z .* dp.std)))
        hi = max(hi, maximum(dp.f.(dp.mean .+ z .* dp.std)))
    end
    isfinite(lo) && isfinite(hi) && hi > lo || return nothing     # nothing drawn, or a single value
    pad = 0.03 * (hi - lo)
    return (lo - pad, hi + pad)
end

function _nsamples(samples, n)
    samples isa Bool && return samples ? n : 0
    0 ≤ samples ≤ n ||
        throw(ArgumentError("samples = $samples is outside 0:$n, the number of draws."))
    return Int(samples)
end

# Data as dots over the central intervals of its error at the levels, mapped by the monotone `f` (`exp` for
# the incidence, so that the intervals stay exact). The bands take the dots' colour at half the opacity of
# the model's, so that black data sit lighter than the model behind it.
struct _DataPlot{X, F, L}
    t::X
    mean::Vector{Float64}
    std::Vector{Float64}
    f::F
    levels::Vector{Float64}
    label::L
    opacity::_Opacity
end
function _DataPlot(t, mean, std, f, levels, label, opacity)
    _DataPlot(collect(t), collect(Float64, mean),
        collect(Float64, std), f, isnothing(levels) ? Float64[] : levels, label, opacity)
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
                fillalpha := _fill(d.opacity, _alpha(d.levels) / 2)
                seriescolor := c
                fillcolor := c
                d.t, d.f.(d.mean .- z .* d.std)
            end
        end
    end
    @series begin
        seriestype := :scatter
        label := d.label
        markersize --> 2
        markerstrokewidth --> 0
        markeralpha := _marker(d.opacity, 1)
        seriescolor := c
        d.t, d.f.(d.mean)
    end
end

# An empty series, for a plot that draws nothing else, to carry the axis guides and limits.
struct _Axes end
@recipe function f(::_Axes)
    seriestype := :path
    label := ""
    Float64[], Float64[]
end

# Draws × times trajectories `X` at times `t`: `k` of the draws as thin lines (spread evenly over the draws,
# so over every chain), then the bands at the levels and the median, labelled `name`. An Estimate is solid; a
# Forecast dotted, its bands, samples and median lighter (the samples stay solid, since dots at their width are
# noise). A legend entry takes its series' opacity, so a lighter median, or samples alone, put their label on
# an empty series of full opacity.
struct _Trajectories{X, M <: AbstractMatrix{<:Real}, C, N}
    t::X
    X::M                # Float32 from a Float32 forecast
    color::C
    name::N
    levels::Union{Nothing, Vector{Float64}}
    k::Int
    forecast::Bool
    opacity::_Opacity
end

_linestyle(tr::_Trajectories) = tr.forecast ? :dot : :solid
_fade(tr::_Trajectories) = tr.forecast ? _FORECAST_FADE : 1

@recipe function f(tr::_Trajectories)
    t, X, k = tr.t, tr.X, tr.k
    if k > 0
        rows = unique(round.(Int, range(1, size(X, 1); length = k)))
        # One series of all the draws, split by NaN, on a numeric axis; one series a draw on another, such as
        # dates, which cannot hold a NaN.
        for (x, y) in (eltype(t) <: Real ?
                       ((repeat([t; NaN], length(rows)),
                         vec([permutedims(X[rows, :]); fill(NaN, 1, length(rows))])),) :
                       ((t, X[r, :]) for r in rows))
            @series begin
                seriescolor := tr.color.line
                linewidth --> 0.5
                linealpha := _line(tr.opacity, _fade(tr) / sqrt(length(rows)))
                label := ""
                x, y
            end
        end
        if isnothing(tr.levels)
            @series begin
                seriescolor := tr.color.line
                label := tr.name
                linealpha := _line(tr.opacity, 1)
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
                fillalpha := _fill(tr.opacity, _alpha(tr.levels) * _fade(tr))
                seriescolor := tr.color.fill
                t, [quantile(c, (1 - p) / 2) for c in eachcol(X)]
            end
        end
        # A faded median takes its legend entry from an empty series of full opacity, as the samples do.
        faded = _fade(tr) < 1 && !isempty(tr.name)
        @series begin
            label := faded ? "" : tr.name
            linewidth --> 3
            linealpha := _line(tr.opacity, _fade(tr))
            linestyle := _linestyle(tr)
            seriescolor := tr.color.line
            t, [median(c) for c in eachcol(X)]
        end
        if faded
            @series begin
                label := tr.name
                linewidth --> 3
                linealpha := _line(tr.opacity, 1)
                linestyle := _linestyle(tr)
                seriescolor := tr.color.line
                [first(t)], [NaN]
            end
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
    o = _take_opacity!(plotattributes)
    data_label, names = _labels!(plotattributes,
        w isa CurrentWave ? ["Estimate", "Forecast"] : ["Estimate"], !isnothing(lv) ||
            k > 0)
    xguide --> "Time since wave start"
    yguide --> "Growth rate"
    legend --> :topright
    dl = _data_levels(data, lv)
    dp = _wave_data(w.t, w, :growth_rate, dl, data_label, o)
    tend = w isa PastWave ? w.T : w.tlast
    tg = _estimate_times(post.model.residual, w, tend, npoints, residual)
    R = _rates(post, tg, residual)
    fc = nothing
    if w isa CurrentWave
        h = _forecast_horizons(
            post.model.residual, w, max(0, median(vec(post[:T])) - w.tlast), npoints,
            residual)
        fc = _forecast(post, w.tlast .+ h, w.tlast; nextwave, residual)
    end
    # Before the series, which take the attributes as they are when made.
    yl = _band_ylims(isnothing(fc) ? [R] : [R, fc.growth_rate], lv, k, dp)
    isnothing(yl) || (ylims --> yl)
    if !isnothing(dp)
        @series begin
            dp
        end
    end
    if isnothing(dp) && isnothing(lv) && k == 0
        @series begin
            _Axes()
        end
    end
    @series begin
        _Trajectories(tg, R, c, names[1], lv, k, false, o)
    end
    if !isnothing(fc)
        @series begin
            _Trajectories(fc.t, fc.growth_rate, c, names[2], lv, k, true, o)
        end
    end
end

const _GUIDES = (
    growth_rate = "Growth rate", logincidence = "Log incidence", incidence = "Incidence")

function _check_target(target, what)
    target in keys(_GUIDES) ||
        throw(ArgumentError("plot a $what's :growth_rate, :logincidence or :incidence, not :$target."))
end

# The data of the wave `w` as the quantity `target` at the times `x`, the same in every plot: `nothing` without
# levels (no data) or without the log incidence it needs.
function _wave_data(x, w, target, levels, label, opacity)
    isnothing(levels) && return nothing
    μ, σ = target === :growth_rate ? (w.growth_rate_mean, w.growth_rate_std) :
           (w.logincidence_mean, w.logincidence_std)
    isnothing(μ) && return nothing
    return _DataPlot(x, μ, σ, target === :incidence ? exp : identity, levels, label, opacity)
end

# The times on the wave clock, `t` of a forecast or a wave, for the plots given no times of the user's.
struct _WaveClock{V}
    t::V
end
_times(x::_WaveClock) = x.t
_times(x) = x
_xguide(::_WaveClock) = "Time since wave start"
_xguide(_) = "Time"

function _check_times(x, n, what)
    length(x) == n ||
        throw(DimensionMismatch("$(length(x)) times for $n $what; give one time for each."))
end

# `plot(fc)` draws the incidence and `plot(fc, :growth_rate)` or `plot(fc, :logincidence)` the others, on the
# wave clock. Split at the last observation: an Estimate where a forecast that starts earlier overlaps the
# data, and the Forecast after it, sharing the point at the split. Behind them, the data: the wave's growth
# rates or its log incidence. `plot(t, fc)` draws the same at the user's times `t`, one for each of `fc.t`
# (dates, say), without the data, whose times are the wave's: add them with `plot!(tw, fc.wave, target)`.
# With samples, the y-axis spans the cast's bands alone: give `ylims` to fit data added after.
@recipe f(fc::WaveForecast) = (fc, :incidence)
@recipe f(fc::WaveForecast, target::Symbol) = (_WaveClock(fc.t), fc, target)
@recipe f(x::AbstractVector, fc::WaveForecast) = (x, fc, :incidence)

@recipe function f(x::Union{AbstractVector, _WaveClock}, fc::WaveForecast, target::Symbol;
        intervals = _INTERVALS, samples = false, data = nothing)
    _check_target(target, "forecast")
    clock = x isa _WaveClock
    if !clock
        _check_times(x, length(fc.t), "forecast times")
        something(data, false) === false ||
            throw(ArgumentError("the data are at the wave's times, not the forecast's; add them with \
            plot!(tw, fc.wave, :$target), one time in tw for each observation."))
    end
    data = something(data, clock)
    xs = _times(x)
    X = getproperty(fc, target)
    lv = _levels(intervals)
    k = _nsamples(samples, size(X, 1))
    c = _take_color!(plotattributes)
    o = _take_opacity!(plotattributes)
    j = findlast(≤(_tend(fc.wave)), fc.t)
    n = length(fc.t)
    segments = isnothing(j) || j == 1 ? [(1:n, "Forecast", true)] :
               [(1:j, "Estimate", false), (j:n, "Forecast", true)]
    # A segment of one time draws nothing, as the Forecast of a hindcast, which ends at the wave's end; the
    # label goes on the segments drawn.
    filter!(s -> length(first(s)) ≥ 2, segments)
    data_label, names = _labels!(plotattributes, [s[2] for s in segments],
        !isempty(segments) && (!isnothing(lv) || k > 0))
    # Before the series, which take the attributes as they are when made: a forecast of one time draws the
    # data alone, which must carry them.
    xguide --> _xguide(x)
    yguide --> _GUIDES[target]
    legend --> :topright
    dp = _wave_data(fc.wave.t, fc.wave, target, _data_levels(data, lv), data_label, o)
    yl = _band_ylims([X[:, first(s)] for s in segments], lv, k, dp)
    isnothing(yl) || (ylims --> yl)
    if !isnothing(dp)
        @series begin
            dp
        end
    end
    if isnothing(dp) && (isempty(segments) || isnothing(lv) && k == 0)
        @series begin
            _Axes()
        end
    end
    for ((idx, _, forecast), name) in zip(segments, names)
        @series begin
            _Trajectories(xs[idx], X[:, idx], c, name, lv, k, forecast, o)
        end
    end
end

# `plot(w)` draws a wave's growth rates and `plot(w, :logincidence)` or `plot(w, :incidence)` its log
# incidence or incidence on the wave clock, with the quantities and guides of `plot(fc, target)`, as the data
# of `plot(fc)`: dots over central intervals of their error at the levels of `intervals` (from
# `growth_rate_std` or `logincidence_std`; none where it is zero), in black or the `color` (or
# `markercolor`) given, and labelled "Data" or the `label` given. `plot(t, w)` draws them at the user's times
# `t`, one for each observation.
@recipe f(w::AbstractWave) = (w, :growth_rate)
@recipe f(w::AbstractWave, target::Symbol) = (_WaveClock(w.t), w, target)
@recipe f(x::AbstractVector, w::AbstractWave) = (x, w, :growth_rate)

@recipe function f(x::Union{AbstractVector, _WaveClock}, w::AbstractWave, target::Symbol;
        intervals = _INTERVALS)
    _check_target(target, "wave")
    x isa _WaveClock || _check_times(x, length(w), "observations")
    target === :growth_rate || !isnothing(w.logincidence_mean) ||
        throw(ArgumentError("the wave has no log incidence to plot as :$target; give logincidence_mean."))
    o = _take_opacity!(plotattributes)
    c = pop!(plotattributes, :seriescolor, nothing)
    isnothing(c) || (markercolor --> c)
    lab = pop!(plotattributes, :label, "Data")
    xguide --> _xguide(x)
    yguide --> _GUIDES[target]
    legend --> :topright
    @series begin
        _wave_data(_times(x), w, target, something(_data_levels(intervals, _levels(intervals)), Float64[]),
            lab, o)
    end
end
