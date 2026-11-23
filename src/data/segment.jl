## Segmentation ##

"""
    WaveHistory

The waves of one series, from [`segment`](@ref):

- `complete::Vector{CompleteWave}`: the finished waves, oldest first;
- `ongoing::OngoingWave`: the wave in progress at the end of the series;
- `starts`: the start time of every wave, in the units of the input times.

The waves are on the wave clock: `t = 0` at the start, which is the `start` field of each wave.
"""
struct WaveHistory{C <: CompleteWave, O <: OngoingWave}
    complete::Vector{C}
    ongoing::O
    starts::Vector{Float64}
end

Base.length(h::WaveHistory) = length(h.complete) + 1

function Base.show(io::IO, ::MIME"text/plain", h::WaveHistory)
    println(io, "WaveHistory with ", length(h.complete), " complete waves and an ongoing wave")
    for w in h.complete
        println(io, "  ", w)
    end
    print(io, "  ", h.ongoing)
end

"""
    segment(r; t = 1:length(r), logx = nothing, σ = 0, bias = 0, min_duration = 0, starts = nothing)

Split a growth-rate series `r` observed at times `t` into waves at the minima of the log incidence: the
times where `r` crosses zero upwards, interpolated linearly between observations. Return a
[`WaveHistory`](@ref) of the complete waves between consecutive starts and the ongoing wave after the
last; observations before the first start are dropped. The `start` of each wave is its time in `t`.

- `t`: increasing numeric times, by default the indices; give them when observations are missing.
- `logx`: the log incidence at `t`, to rank minima by depth. Without it, `r` is integrated.
- `σ`, `bias`: the revision error of each rate, as in [`CompleteWave`](@ref), a number or a vector.
- `min_duration`: starts closer than this are merged by keeping the deepest minimum.
- `starts`: the wave starts themselves, in the units of `t`, in place of the zero crossings.
"""
function segment(r::AbstractVector{<:Real}; t::AbstractVector{<:Real} = 1:length(r), logx = nothing,
        σ = 0, bias = 0, min_duration::Real = 0, starts = nothing)
    n = length(r)
    n ≥ 2 || throw(ArgumentError("a series needs at least two observations."))
    length(t) == n || throw(DimensionMismatch("t has $(length(t)) entries and r has $n."))
    issorted(t; lt = ≤) || throw(ArgumentError("times must be strictly increasing."))
    min_duration ≥ 0 || throw(DomainError(min_duration, "min_duration must be non-negative."))
    t, r = collect(Float64, t), collect(Float64, r)
    σ, bias = _fill(σ, n, :σ), _fill(bias, n, :bias)
    if isnothing(starts)
        s = _upcrossings(t, r)
        depth = _interpolate(t, isnothing(logx) ? _cumtrapz(t, r) : _fill(logx, n, :logx), s)
        s = _separate(s, depth, min_duration)
    else
        s = sort!(collect(Float64, starts))
        s = s[first(t) .≤ s .≤ last(t)]
    end
    isempty(s) && throw(ArgumentError("no wave start found in the series."))
    complete = map(zip(s[1:(end - 1)], s[2:end])) do (a, b)
        i = searchsortedfirst(t, a):(searchsortedfirst(t, b) - 1)
        CompleteWave(t[i] .- a, r[i]; T = b - a, σ = σ[i], bias = bias[i], start = a)
    end
    i = searchsortedfirst(t, last(s)):n
    ongoing = OngoingWave(t[i] .- last(s), r[i]; tlast = last(t) - last(s), σ = σ[i], bias = bias[i],
        start = last(s))
    return WaveHistory(complete, ongoing, s)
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
