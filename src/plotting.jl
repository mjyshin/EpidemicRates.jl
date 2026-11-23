## Plotting ##

# Recipes for Plots.jl: `plot(post)` and `plot(fc)`. Bands are central posterior intervals at the
# levels `sig`, as in TimeSeriesDecompositions.

function _bands(X, sig)
    med = [median(c) for c in eachcol(X)]
    bands = map(sort(collect(sig); rev = true)) do p
        lo = [quantile(c, (1 - p) / 2) for c in eachcol(X)]
        hi = [quantile(c, (1 + p) / 2) for c in eachcol(X)]
        (p, lo, hi)
    end
    return med, bands
end

@recipe function f(post::WavePosterior; sig = [0.5, 0.9], npoints = 200, inflections = true)
    w = post.wave
    tmax = w isa PastWave ? w.T : w.tlast
    tg = range(0, tmax; length = npoints)
    med, bands = _bands([growth_rate(θ, t) for θ in vec(post.draws), t in tg], sig)
    xguide --> "time since the wave start"
    yguide --> "growth rate"
    legend --> :topright
    for (p, lo, hi) in bands
        @series begin
            seriestype := :path
            label := "$(round(Int, 100p))%"
            linewidth := 0
            fillrange := hi
            fillalpha --> 0.25
            seriescolor --> 1
            tg, lo
        end
    end
    @series begin
        label := "median"
        linewidth --> 2
        seriescolor --> 1
        tg, med
    end
    @series begin
        seriestype := :scatter
        label := "rates"
        markersize --> 2
        seriescolor --> :black
        if any(>(0), w.rate_std)
            yerror := w.rate_std
        end
        w.t, w.rate_mean
    end
    if inflections
        @series begin
            seriestype := :vline
            label := "inflections"
            linestyle --> :dash
            seriescolor --> :gray
            [median(vec(post[k])) for k in _INFLECTIONS if k !== :T || w isa CurrentWave]
        end
    end
end

@recipe function f(fc::WaveForecast; target = :incidence, sig = [0.5, 0.9])
    med, bands = _bands(fc[target], sig)
    xguide --> "time since the wave start"
    yguide --> replace(string(target), "_" => " ")
    legend --> :topright
    for (p, lo, hi) in bands
        @series begin
            seriestype := :path
            label := "$(round(Int, 100p))%"
            linewidth := 0
            fillrange := hi
            fillalpha --> 0.25
            seriescolor --> 2
            fc.t, lo
        end
    end
    @series begin
        label := "median"
        linewidth --> 2
        seriescolor --> 2
        fc.t, med
    end
end
