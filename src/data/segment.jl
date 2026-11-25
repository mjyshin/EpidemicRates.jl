## Segmentation ##

"""
    Waves

The waves of one series, from [`segment`](@ref):

- `past::Vector{PastWave}`: the finished waves, oldest first;
- `current::CurrentWave`: the wave in progress at the end of the series;
- `starts`: the start time of every wave, in the units of the input times.

The waves are on the wave clock, `t = 0` at the start. Each wave's `i` holds the positions of its
observations in the input series, to slice other series aligned with it. Each wave's data come from the
keywords of `segment`; replace them afterwards with, e.g., `CurrentWave(waves.current; growth_rate_std)`.
"""
struct Waves{P <: PastWave, C <: CurrentWave}
    past::Vector{P}
    current::C
    starts::Vector{Float64}
end

Base.length(waves::Waves) = length(waves.past) + 1

function Base.show(io::IO, ::MIME"text/plain", waves::Waves)
    println(io, "Waves with ", length(waves.past), " past waves and a current wave")
    for w in waves.past
        println(io, "  ", w)
    end
    print(io, "  ", waves.current)
end

"""
    segment(growth_rate_mean, t = 1:length(growth_rate_mean); growth_rate_std = 0, logincidence_mean = nothing,
            logincidence_std = 0, min_duration = 0, starts = nothing)

Split a growth-rate series `growth_rate_mean` observed at times `t` into waves at the minima of the log
incidence: the times where the rate crosses zero upwards, interpolated linearly between observations.
Return a [`Waves`](@ref) of the past waves between consecutive starts and the current wave after the
last; observations before the first start are dropped.

- `t`: increasing numeric times, by default the indices; give them when observations are missing.
- `growth_rate_std`: the revision standard deviation of the rates, the `growth_rate_std` of each wave. A
  number applies to every rate. A vector shorter than the series covers its last observations, and the
  rates before them take its first value: give the real-time error by lag, ending at the analysis date.
- `logincidence_mean`, `logincidence_std`: the estimated log incidence at the times `t` and its standard
  deviation (aligned to the end as `growth_rate_std` is), which [`predict`](@ref) starts a forecast from.
  Given `logincidence_mean`, each past wave also gets its `wave_size`: the trapezoidal integral of the
  incidence between its start and the next, interpolated linearly at the starts as `T` is.
- `min_duration`: starts closer than this are merged by keeping the deepest minimum of the log incidence,
  the integral of the rates.
- `starts`: the wave starts themselves, in the units of `t`, in place of the zero crossings.
"""
function segment(r::AbstractVector{<:Real},
        t::AbstractVector{<:Real} = 1:length(r); growth_rate_std = 0,
        logincidence_mean = nothing, logincidence_std = 0, min_duration::Real = 0, starts = nothing)
    n = length(r)
    n ≥ 2 || throw(ArgumentError("a series needs at least two observations."))
    length(t) == n || throw(DimensionMismatch("t has $(length(t)) entries and r has $n."))
    issorted(t; lt = ≤) || throw(ArgumentError("times must be strictly increasing."))
    min_duration ≥ 0 ||
        throw(DomainError(min_duration, "min_duration must be non-negative."))
    t, r = collect(Float64, t), collect(Float64, r)
    σ = _align_end(growth_rate_std, n, :growth_rate_std)
    isnothing(logincidence_mean) || length(logincidence_mean) == n ||
        throw(DimensionMismatch(
            "logincidence_mean has $(length(logincidence_mean)) entries and the growth rates $n."))
    x = isnothing(logincidence_mean) ? nothing : collect(Float64, logincidence_mean)
    s_x = _align_end(logincidence_std, n, :logincidence_std)
    slice(v, i) = isnothing(v) ? nothing : v[i]
    if isnothing(starts)
        s = _upcrossings(t, r)
        s = _separate(s, _interpolate(t, _cumtrapz(t, r), s), min_duration)
    else
        s = sort!(collect(Float64, starts))
        s = s[first(t) .≤ s .≤ last(t)]
    end
    isempty(s) && throw(ArgumentError("no wave start found in the series."))
    first_index = [searchsortedfirst(t, x) for x in s]
    size = isnothing(x) ? fill(nothing, length(s) - 1) :
           diff(_interpolate(t, _cumtrapz(t, exp.(x)), s))
    indices = [(first_index[k]):(k < length(s) ? first_index[k + 1] - 1 : n)
               for k in eachindex(s)]
    past = map(1:(length(s) - 1)) do k
        i = indices[k]
        PastWave(r[i], t[i] .- s[k]; T = s[k + 1] - s[k], growth_rate_std = σ[i],
            logincidence_mean = slice(x, i), logincidence_std = s_x[i], wave_size = size[k], start = s[k], i)
    end
    i = last(indices)
    current = CurrentWave(
        r[i], t[i] .- last(s); tlast = last(t) - last(s), growth_rate_std = σ[i],
        logincidence_mean = slice(x, i), logincidence_std = s_x[i], start = last(s), i)
    return Waves(past, current, s)
end

_align_end(x::Real, n, _) = fill(Float64(x), n)
function _align_end(x::AbstractVector, n, name)
    m = length(x)
    1 ≤ m ≤ n || throw(DimensionMismatch("$name has $m entries; expected 1 to $n."))
    return [fill(Float64(first(x)), n - m); x]
end

function _upcrossings(t, r)
    s = Float64[]
    for i in 1:(length(r) - 1)
        r[i] < 0 ≤ r[i + 1] && push!(s, t[i] + (t[i + 1] - t[i]) * r[i] / (r[i] - r[i + 1]))
    end
    return s
end

function _cumtrapz(t, r)
    R = zeros(length(r))
    for i in 2:length(r)
        R[i] = R[i - 1] + (t[i] - t[i - 1]) * (r[i] + r[i - 1]) / 2
    end
    return R
end

function _interpolate(t, y, s)
    return map(s) do x
        i = clamp(searchsortedlast(t, x), 1, length(t) - 1)
        y[i] + (y[i + 1] - y[i]) * (x - t[i]) / (t[i + 1] - t[i])
    end
end

# Keep the deepest minima first, dropping any within `min_duration` of one already kept.
function _separate(s, depth, min_duration)
    kept = Int[]
    for i in sortperm(depth)
        all(k -> abs(s[i] - s[k]) ≥ min_duration, kept) && push!(kept, i)
    end
    return s[sort!(kept)]
end
