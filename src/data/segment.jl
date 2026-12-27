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
            logincidence_std = 0, min_prominence = 0, min_duration = 0, starts = nothing)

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
- `min_prominence`: drop the starts whose minimum of the log incidence, the integral of the rates, is
  less deep than this on either side: the topographic prominence, the rise to the highest point before
  the log incidence falls below the minimum again or the series ends. It is in log units, so `log(1.25)`
  keeps the minima that the incidence rises 25% above on both sides. The lowest minimum since the last
  start counts before it has risen that much, as soon as the incidence fell that much into it, while the
  incidence has not fallen below it since and the rate at the last observation is ≥ 0: a new wave is the
  current wave from its first days, and merges back into the wave before otherwise. The default `0`
  keeps every start; raise it until shallow dips stop splitting waves.
- `min_duration`: starts closer than this, after `min_prominence`, are merged by keeping the deepest
  minimum of the log incidence.
- `starts`: the wave starts themselves, in the units of `t`, in place of the zero crossings.
"""
function segment(r::AbstractVector{<:Real},
        t::AbstractVector{<:Real} = 1:length(r); growth_rate_std = 0,
        logincidence_mean = nothing, logincidence_std = 0, min_prominence::Real = 0,
        min_duration::Real = 0, starts = nothing)
    n = length(r)
    n ≥ 2 || throw(ArgumentError("a series needs at least two observations."))
    length(t) == n || throw(DimensionMismatch("t has $(length(t)) entries and r has $n."))
    issorted(t; lt = ≤) || throw(ArgumentError("times must be strictly increasing."))
    min_duration ≥ 0 ||
        throw(DomainError(min_duration, "min_duration must be non-negative."))
    min_prominence ≥ 0 ||
        throw(DomainError(min_prominence, "min_prominence must be non-negative."))
    t, r = collect(Float64, t), collect(Float64, r)
    σ = _align_end(growth_rate_std, n, :growth_rate_std)
    isnothing(logincidence_mean) || length(logincidence_mean) == n ||
        throw(DimensionMismatch(
            "logincidence_mean has $(length(logincidence_mean)) entries and the growth rates $n."))
    x = isnothing(logincidence_mean) ? nothing : collect(Float64, logincidence_mean)
    s_x = _align_end(logincidence_std, n, :logincidence_std)
    slice(v, i) = isnothing(v) ? nothing : v[i]
    if isnothing(starts)
        R = _cumtrapz(t, r)
        s, j = _upcrossings(t, r)
        keep = _prominent(R, j, min_prominence)
        _keep_last!(keep, R, r, j, min_prominence)
        s = _separate(s[keep], _interpolate(t, R, s[keep]), min_duration)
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
    past = PastWave{Float64}[]                     # typed, for a series with one start and no past wave
    for k in 1:(length(s) - 1)
        i = indices[k]
        push!(past, PastWave(r[i], t[i] .- s[k]; T = s[k + 1] - s[k], growth_rate_std = σ[i],
            logincidence_mean = slice(x, i), logincidence_std = s_x[i], wave_size = size[k], start = s[k], i))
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

# The upward zero crossings of the rates and the index before each.
function _upcrossings(t, r)
    s, j = Float64[], Int[]
    for i in 1:(length(r) - 1)
        if r[i] < 0 ≤ r[i + 1]
            push!(s, t[i] + (t[i + 1] - t[i]) * r[i] / (r[i] - r[i + 1]))
            push!(j, i)
        end
    end
    return s, j
end

# Whether each crossing's minimum of the log incidence `R` has a prominence of at least `min_prominence`.
# Crossings on one flat stretch of R share its minimum: the first of them keeps it, with its own start.
function _prominent(R, j, min_prominence)
    (iszero(min_prominence) || isempty(j)) && return trues(length(j))
    keep = falses(length(j))
    last_m = 0
    for (n, i) in enumerate(j)
        m = _trough(R, i)
        m == last_m && continue
        last_m = m
        keep[n] = _is_prominent(R, m, min_prominence)
    end
    return keep
end

# The minimum of `R` at the crossing between grid points i and i + 1: the lower of the two, at the first
# point of a flat stretch.
function _trough(R, i)
    m = R[i] ≤ R[i + 1] ? i : i + 1
    while m > 1 && R[m - 1] == R[m]
        m -= 1
    end
    return m
end

# Whether the topographic prominence of `R` at the minimum `m` reaches `p`: on each side, the rise to the
# highest point before R falls below R[m] or the series ends. Of two equal minima the later counts as the
# deeper, so the earlier is bounded by the rise between them. A side without observations has risen by
# zero, as has a side where R falls at once: across a rate positive for one observation alone, the
# trapezoidal R can fall on both sides of the crossing, which is then not prominent. Each side stops once
# it has risen by `p`, so a long trend is not scanned to its end.
_is_prominent(R, m, p) = _rises_before(R, m, p) && _rises_after(R, m, p)

_rises_before(R, m, p) = _rises(R, m, p, (m - 1):-1:1, <)
function _rises_after(R, m, p)
    e = m                                           # the end of a flat minimum
    while e < length(R) && R[e + 1] == R[m]
        e += 1
    end
    return _rises(R, m, p, (e + 1):length(R), ≤)
end
function _rises(R, m, p, ks, below)
    for k in ks
        below(R[k], R[m]) && return false
        R[k] - R[m] ≥ p && return true
    end
    return false
end

# The latest wave starts before its rise reaches `p`, at the lowest minimum of the log incidence since the
# last start: if the log incidence fell by `p` into it, has not fallen below it since, and the rate at the
# last observation is ≥ 0. The latest wave is then the current one from its first days, instead of the end
# of the wave before; rates that cross zero more than once at the minimum do not matter, and a dip during
# the rise of a wave has not fallen by `p`. A rise smaller than `p` that has turned down is a rebound, not a
# new wave, as with the interior rule. On a flat minimum the start is the first crossing's, as in
# `_prominent`.
function _keep_last!(keep, R, r, j, p)
    (iszero(p) || isempty(j) || last(r) < 0) && return keep
    after = something(findlast(keep), 0) + 1        # the crossings since the last start
    after > length(j) && return keep
    k = after - 1 + argmin([R[_trough(R, i)] for i in view(j, after:length(j))])   # the first, on a tie
    m = _trough(R, j[k])
    after > 1 && _trough(R, j[after - 1]) == m && return keep    # the last start's own flat minimum
    all(≥(R[m]), view(R, m:length(R))) && _rises_before(R, m, p) && (keep[k] = true)
    return keep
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
