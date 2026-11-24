## Plotting ##

# Recipes for Plots.jl: `plot(post)` and `plot(fc)`, with the Estimate in colour 1 and the Forecast in
# colour 3 (colour 2 is left for held-out data). Bands are central posterior intervals at the
# levels `sig`, as in TimeSeriesDecompositions, each with opacity 1/(number of levels + 1) so that they stack.

_alpha(sig) = 1 / (length(unique(sig)) + 1)

# Data as dots over the central intervals of its error at the levels `sig`, in light grey, mapped by the
# monotone `f` (`exp` for the incidence, so that the intervals stay exact).
struct _DataPlot{F}
    t::Vector{Float64}
    mean::Vector{Float64}
    std::Vector{Float64}
    f::F
    sig::Vector{Float64}
end
_DataPlot(t, mean, std, f, sig) = _DataPlot(collect(Float64, t), collect(Float64, mean),
    collect(Float64, std), f, collect(Float64, sig))

@recipe function f(d::_DataPlot)
    if any(>(0), d.std)
        for p in sort(unique(d.sig); rev = true)
            z = quantile(Normal(), (1 + p) / 2)
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := d.f.(d.mean .+ z .* d.std)
                fillalpha --> _alpha(d.sig)
                seriescolor --> :lightgray
                d.t, d.f.(d.mean .- z .* d.std)
            end
        end
    end
    @series begin
        seriestype := :scatter
        label := "Data"
        markersize --> 2
        markerstrokewidth --> 0
        seriescolor --> :black
        d.t, d.f.(d.mean)
    end
end

function _bands(X, sig)
    med = [median(c) for c in eachcol(X)]
    bands = map(sort(unique(sig); rev = true)) do p
        lo = [quantile(c, (1 - p) / 2) for c in eachcol(X)]
        hi = [quantile(c, (1 + p) / 2) for c in eachcol(X)]
        (lo, hi)
    end
    return med, bands
end

# The rates of each draw at times `t`: the four-phase wave, plus the residual conditioned on the wave's data.
function _rates(post, t, residual)
    R = [growth_rate(θ, s) for θ in vec(post.wave_params), s in t]
    residual || return R
    return R .+ _residual_paths(Random.default_rng(), post.model.residual, post, t)
end

# The times at which to draw the estimate: a fine grid, or the observations for white noise.
_estimate_times(r, w, tend, npoints, residual) =
    residual && r isa WhiteResidual ? w.t[w.t .≤ tend] : collect(range(0, tend; length = npoints))

# The horizons of a plotted forecast: the observations' step for white noise, which has no meaning between
# them, and a fine grid otherwise.
function _forecast_horizons(r, w, hmax, npoints, residual)
    residual && r isa WhiteResidual && return collect(0:_step(w):max(hmax, _step(w)))
    return collect(range(0, hmax; length = npoints))
end

# A current wave's forecast continues each draw into the waves after it, as `predict` does; past its own
# end a draw would otherwise contribute a rate of zero. `residual = false` draws the four-phase wave r(t; θ)
# alone, without the residual f.
@recipe function f(post::WavePosterior; sig = [0.5, 0.9], npoints = 200,
        nextwave = _with_wave(post.model.prior, post), residual = true)
    w = post.wave
    xguide --> "Time since wave start"
    yguide --> "Growth rate"
    legend --> :topright
    @series begin
        _DataPlot(w.t, w.growth_rate_mean, w.growth_rate_std, identity, sig)
    end
    tend = w isa PastWave ? w.T : w.tlast
    tg = _estimate_times(post.model.residual, w, tend, npoints, residual)
    segments = [(tg, _rates(post, tg, residual), 1, "Estimate")]
    if w isa CurrentWave
        h = _forecast_horizons(post.model.residual, w, max(0, median(vec(post[:T])) - w.tlast), npoints,
            residual)
        fc = _forecast(post, w.tlast .+ h, w.tlast; nextwave, residual)
        push!(segments, (fc.t, fc.growth_rate, 3, "Forecast"))
    end
    for (tg, rates, color, name) in segments
        med, bands = _bands(rates, sig)
        for (lo, hi) in bands
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := hi
                fillalpha --> _alpha(sig)
                seriescolor --> color
                tg, lo
            end
        end
        @series begin
            label := name
            linewidth --> 3
            seriescolor --> color
            tg, med
        end
    end
end

function _forecast_data(fc, target, sig)
    w = fc.wave
    target === :growth_rate && return _DataPlot(w.t, w.growth_rate_mean, w.growth_rate_std, identity, sig)
    isnothing(w.logincidence_mean) && return nothing
    f = target === :incidence ? exp : identity
    return _DataPlot(w.t, w.logincidence_mean, w.logincidence_std, f, sig)
end

const _GUIDES = (growth_rate = "Growth rate", logincidence = "Log incidence", incidence = "Incidence")

# `plot(fc)` draws the incidence and `plot(fc, :growth_rate)` or `plot(fc, :logincidence)` the others.
# Split at the last observation: an Estimate where a forecast that starts earlier overlaps the data, and
# the Forecast after it, sharing the point at the split. Behind them, the data: the wave's growth rates or
# its log incidence.
@recipe f(fc::WaveForecast) = (fc, :incidence)

@recipe function f(fc::WaveForecast, target::Symbol; sig = [0.5, 0.9])
    target in keys(_GUIDES) || throw(ArgumentError("plot a forecast's :growth_rate, :logincidence or \
        :incidence, not :$target."))
    X = getproperty(fc, target)
    data = _forecast_data(fc, target, sig)
    if !isnothing(data)
        @series begin
            data
        end
    end
    k = findlast(≤(_tend(fc.wave)), fc.t)
    segments = isnothing(k) || k == 1 ? [(1:length(fc.t), 3, "Forecast")] :
               [(1:k, 1, "Estimate"), (k:length(fc.t), 3, "Forecast")]
    xguide --> "Time since wave start"
    yguide --> _GUIDES[target]
    legend --> :topright
    for (idx, color, name) in segments
        length(idx) < 2 && continue
        med, bands = _bands(X[:, idx], sig)
        for (lo, hi) in bands
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := hi
                fillalpha --> _alpha(sig)
                seriescolor --> color
                fc.t[idx], lo
            end
        end
        @series begin
            label := name
            linewidth --> 3
            seriescolor --> color
            fc.t[idx], med
        end
    end
end
