## Segmentation ##

"""
    Waves

The waves of one series, from [`segment`](@ref):

- `past::Vector{PastWave}`: the finished waves, oldest first;
- `current::CurrentWave`: the wave in progress at the end of the series;
- `starts`: the start time of every wave, in the units of the input times;
- `indices`: the positions in the input series of the observations of every wave, the current one last,
  to slice other series aligned with it.

The waves are on the wave clock, `t = 0` at the start, and carry no revision error; add it with, e.g.,
`CurrentWave(waves.current; σ)`.
"""
struct Waves{P <: PastWave, C <: CurrentWave}
    past::Vector{P}
    current::C
    starts::Vector{Float64}
    indices::Vector{UnitRange{Int}}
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
    segment(r, t = 1:length(r); min_duration = 0, starts = nothing)

Split a growth-rate series `r` observed at times `t` into waves at the minima of the log incidence: the
times where `r` crosses zero upwards, interpolated linearly between observations. Return a
[`Waves`](@ref) of the past waves between consecutive starts and the current wave after the
last; observations before the first start are dropped.

- `t`: increasing numeric times, by default the indices; give them when observations are missing. Note
  the order, rates first, unlike [`PastWave`](@ref)`(t, r)`.
- `min_duration`: starts closer than this are merged by keeping the deepest minimum of the log incidence,
  the integral of `r`.
- `starts`: the wave starts themselves, in the units of `t`, in place of the zero crossings.
"""
function segment(r::AbstractVector{<:Real}, t::AbstractVector{<:Real} = 1:length(r); min_duration::Real = 0,
        starts = nothing)
    n = length(r)
    n ≥ 2 || throw(ArgumentError("a series needs at least two observations."))
    length(t) == n || throw(DimensionMismatch("t has $(length(t)) entries and r has $n."))
    issorted(t; lt = ≤) || throw(ArgumentError("times must be strictly increasing."))
    min_duration ≥ 0 || throw(DomainError(min_duration, "min_duration must be non-negative."))
    t, r = collect(Float64, t), collect(Float64, r)
    if isnothing(starts)
        s = _upcrossings(t, r)
        s = _separate(s, _interpolate(t, _cumtrapz(t, r), s), min_duration)
    else
        s = sort!(collect(Float64, starts))
        s = s[first(t) .≤ s .≤ last(t)]
    end
    isempty(s) && throw(ArgumentError("no wave start found in the series."))
    first_index = [searchsortedfirst(t, x) for x in s]
    indices = [(first_index[k]):(k < length(s) ? first_index[k + 1] - 1 : n) for k in eachindex(s)]
    past = map(1:(length(s) - 1)) do k
        i = indices[k]
        PastWave(t[i] .- s[k], r[i]; T = s[k + 1] - s[k], start = s[k])
    end
    i = last(indices)
    current = CurrentWave(t[i] .- last(s), r[i]; tlast = last(t) - last(s), start = last(s))
    return Waves(past, current, s, indices)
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
