## Plotting ##

# Recipes for Plots.jl: `plot(post)` and `plot(fc)`. Bands are central posterior intervals at the
# levels `sig`, as in TimeSeriesDecompositions.

function _bands(X, sig)
    med = [median(c) for c in eachcol(X)]
    bands = map(sort(collect(sig); rev = true)) do p
        lo = [quantile(c, (1 - p) / 2) for c in eachcol(X)]
        hi = [quantile(c, (1 + p) / 2) for c in eachcol(X)]
        (lo, hi)
    end
    return med, bands
end

_rates(post, t) = [growth_rate(θ, s) for θ in vec(post.draws), s in t]

@recipe function f(post::WavePosterior; sig = [0.5, 0.9], npoints = 200, inflections = true)
    w = post.wave
    xguide --> "Time since wave start"
    yguide --> "Growth rate"
    legend --> :topright
    if any(>(0), w.rate_std)
        @series begin
            seriestype := :path
            label := ""
            linewidth := 0
            fillrange := w.rate_mean .+ w.rate_std
            fillalpha --> 0.15
            seriescolor --> :gray
            w.t, w.rate_mean .- w.rate_std
        end
    end
    @series begin
        seriestype := :scatter
        label := "Data"
        markersize --> 2
        markerstrokewidth --> 0
        seriescolor --> :black
        w.t, w.rate_mean
    end
    tend = w isa PastWave ? w.T : w.tlast
    segments = [(range(0, tend; length = npoints), 1, "Estimate")]
    if w isa CurrentWave
        push!(segments, (range(w.tlast, max(w.tlast, median(vec(post[:T]))); length = npoints), 2,
            "Forecast"))
    end
    for (tg, color, name) in segments
        med, bands = _bands(_rates(post, tg), sig)
        for (lo, hi) in bands
            @series begin
                seriestype := :path
                label := ""
                linewidth := 0
                fillrange := hi
                fillalpha --> 0.25
                seriescolor --> color
                tg, lo
            end
        end
        @series begin
            label := name
            linewidth --> 2
            seriescolor --> color
            tg, med
        end
    end
    if inflections
        @series begin
            seriestype := :vline
            label := "Inflections"
            linestyle --> :dash
            seriescolor --> :gray
            [median(vec(post[k])) for k in _INFLECTIONS if k !== :T || w isa CurrentWave]
        end
    end
end

const _GUIDES = (rate = "Growth rate", log_incidence = "Log incidence", incidence = "Incidence")

@recipe function f(fc::WaveForecast; target = :incidence, sig = [0.5, 0.9])
    med, bands = _bands(fc[target], sig)
    xguide --> "Time since wave start"
    yguide --> _GUIDES[target]
    legend --> :topright
    for (lo, hi) in bands
        @series begin
            seriestype := :path
            label := ""
            linewidth := 0
            fillrange := hi
            fillalpha --> 0.25
            seriescolor --> 2
            fc.t, lo
        end
    end
    @series begin
        label := "Forecast"
        linewidth --> 2
        seriescolor --> 2
        fc.t, med
    end
end
