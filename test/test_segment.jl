using QuadGK: quadgk

# Three waves on the index grid, starting at fractional indices, after the end of an earlier wave.
# r has a kink at each start, so the linear interpolation of a crossing is off by up to ~0.06 steps.
const waves3 = [
    WaveParams(; A_peak = 0.05, A_trough = 0.04, T_peak = 20, T_zero = 38, T_trough = 52,
        T = 64.4),
    WaveParams(;
        A_peak = 0.06, A_trough = 0.05, T_peak = 18, T_zero = 35, T_trough = 50, T = 70.2),
    WaveParams(;
        A_peak = 0.04, A_trough = 0.04, T_peak = 22, T_zero = 40, T_trough = 55, T = 80)]
const starts3 = cumsum([10.3, duration(waves3[1]), duration(waves3[2])])

function series(n)
    return map(1:n) do x
        x < starts3[1] &&
            return growth_rate(waves3[1], duration(waves3[1]) - (starts3[1] - x))
        k = findlast(≤(x), starts3)
        growth_rate(waves3[k], x - starts3[k])
    end
end

@testset "segment at the upward zero crossings" begin
    r = series(181)
    waves = segment(r)
    @test length(waves) == 3
    @test waves.starts ≈ starts3 atol = 0.1
    @test [w.T for w in waves.past] ≈ duration.(waves3[1:2]) atol = 0.1
    @test last(waves.current.t) - waves.current.tstart ≈ 181 - starts3[3] atol = 0.1
    @test [w.i for w in waves.past] == [11:74, 75:144] && waves.current.i == 145:181
    @test waves.past[1].t == 11:74 && waves.past[1].tstart == waves.starts[1]   # the input times
    @test waves.past[2].growth_rate_mean == r[75:144]
    @test waves.past[2].tstart == waves.starts[2]
    @test all(w -> all(iszero, w.growth_rate_std), waves.past)
    @test segment(r, 1:181).starts == waves.starts
    @test sprint(show, MIME"text/plain"(), waves) isa String
end

@testset "segment merges starts closer than min_duration" begin
    r = series(181)
    r[130:131] .= 1e-4                          # a shallow dip after the trough of wave 2
    r[132:133] .= -1e-4
    @test length(segment(r).starts) == 4
    @test segment(r; min_duration = 30).starts ≈ starts3 atol = 0.1
end

@testset "segment drops starts at shallow minima" begin
    r = series(181)
    r[130:131] .= 1e-4                          # a dip 2e-4 deep in the log incidence
    r[132:133] .= -1e-4
    @test segment(r; min_prominence = 0.01).starts ≈ starts3 atol = 0.1
    # The prominences are 0.19, 0.67 and 0.99; the first is bounded by the start of the series, which the
    # log incidence rises only 0.19 above.
    @test segment(series(181); min_prominence = 0.3).starts ≈ starts3[2:3] atol = 0.1
    # Five days into wave 3 the incidence has barely risen, but it fell into the start and the rates have
    # stayed positive since: wave 3 is the current wave.
    early = segment(series(150); min_prominence = 0.1)
    @test early.starts ≈ starts3 atol = 0.1
    @test last(early.current.t) - early.current.tstart ≈ 150 - starts3[3] atol = 0.1
    @test last(early.past).T ≈ starts3[3] - starts3[2] atol = 0.1
    @test segment(series(150)).starts ≈ starts3 atol = 0.1     # the default keeps every start
    @test_throws DomainError segment(r; min_prominence = -1)
end

@testset "a crossing without a trough of its own is not prominent" begin
    # A rate positive for one observation: the log incidence, integrated by the trapezoid, falls on both
    # sides of the crossing, so the crossing has no minimum. Real-time rates near zero do this.
    blip = [fill(-0.01, 20); -0.0044; 0.0013; -0.0018; fill(-0.01, 10); fill(0.02, 30)]
    w = segment(blip; min_prominence = 0.1)
    @test only(w.starts) ≈ 33 + 1 / 3                               # the real trough, not the blip
    @test length(segment(blip).starts) == 2                          # the default keeps both crossings
    # A flat stretch of the log incidence, from rates that cancel: the second crossing's minimum is the
    # first's plateau, so it counts once.
    flat = [fill(-0.02, 10); -0.01; 0.01; -0.01; 0.01; fill(0.03, 20)]
    w = segment(flat; min_prominence = 0.1)
    @test only(w.starts) ≈ 11.5
    # The same blip after a real trough, which Peaks.jl measured as 2.5e-4 prominent: any min_prominence
    # above zero now drops it.
    w = segment([fill(-0.01, 15); fill(0.02, 15); fill(-0.01, 10); 0.0013; -0.0018; fill(-0.01, 10);
        fill(0.02, 20)]; min_prominence = 1e-4)
    @test w.starts ≈ [15 + 1 / 3, 52 + 1 / 3]
    # Two equal minima: the later counts as the deeper, so the earlier is bounded by the rise between them.
    R = [5.0, 0, 3, 0, 5]
    @test !EpidemicRates._is_prominent(R, 2, 3.5) && EpidemicRates._is_prominent(R, 2, 3)
    @test EpidemicRates._is_prominent(R, 4, 5) && !EpidemicRates._is_prominent(R, 4, 5.5)
    @test EpidemicRates._is_prominent([5.0, 1, 0, 0, 0, 4], 3, 4)  # a flat minimum, measured past its end
    # A minimum at the last observation has not risen on its right, so it is not prominent; it starts the
    # current wave because the rate is positive there, and not once the rate is negative again.
    @test length(segment([fill(-0.02, 5); fill(0.02, 10); fill(-0.02, 20); 0.001]; min_prominence = 0.01).starts) == 2
    @test length(segment([fill(-0.02, 5); fill(0.02, 10); fill(-0.02, 20); 0.001; -0.001];
        min_prominence = 0.01).starts) == 1
end

@testset "the last start counts while the rates stay positive" begin
    # The rate turns negative again after the crossing: a dip, and wave 2 goes on.
    r = series(150)
    r[end] = -1e-3
    @test segment(r; min_prominence = 0.1).starts ≈ starts3[1:2] atol = 0.1
    # A dip during the rise of a wave: the incidence did not fall into it, so it starts no wave.
    rise = [fill(-0.02, 15); fill(0.02, 10); -0.001; fill(0.01, 5)]
    @test only(segment(rise; min_prominence = 0.1).starts) ≈ 15.5
    @test length(segment(rise).starts) == 2                          # the default keeps every start
    # Two crossings on one flat minimum at the end: one start.
    @test only(segment([fill(0.02, 5); fill(-0.02, 10); -0.01; 0.01; -0.01; 0.01; 0.02];
        min_prominence = 0.1).starts) ≈ 16.5
    # Rates that cross zero again at the minimum: the start is the minimum's, and no wave is lost.
    r = series(150)
    r[ceil(Int, starts3[3]) + 1] = -1e-4
    @test segment(r; min_prominence = 0.1).starts ≈ starts3 atol = 0.1
    wobble = [fill(0.02, 20); fill(-0.02, 20); -0.002; 0.001; -0.0005; 0.002; 0.004; 0.004]
    @test only(segment(wobble; min_prominence = 0.1).starts) ≈ 41 + 2 / 3
    # A shallow dip just after a start not yet prominent: one wave, from the start.
    @test only(segment([fill(-0.02, 15); fill(0.02, 3); fill(-0.01, 2); fill(0.01, 3)];
        min_prominence = 0.1).starts) ≈ 15.5
    # Given starts are kept as they are.
    @test segment(series(150); starts = starts3[1:2]).starts ≈ starts3[1:2]
end

@testset "a series with one start has no past waves" begin
    w = segment([fill(-0.02, 5); fill(0.02, 10)])
    @test isempty(w.past) && w.past isa Vector{<:PastWave} && length(w) == 1
    @test only(w.starts) ≈ 5.5
end

@testset "segment with missing observations" begin
    r = series(181)
    keep = setdiff(1:181, [9, 10, 11, 12, 40, 41, 75, 120])
    waves = segment(r[keep], keep)
    @test waves.starts ≈ starts3 atol = 0.5          # a gap straddles the first crossing
    @test keep[waves.past[2].i] == setdiff(76:144, [120])
    @test last(waves.current.t) == 181 && waves.current.tstart == waves.starts[3]
    @test_throws ArgumentError segment(r[keep], reverse(keep))
    @test_throws DimensionMismatch segment(r, 1:10)
end

@testset "segment at given starts" begin
    r = series(181)
    g = segment(r; starts = [90.0, 20.0, 500.0])
    @test g.starts == [20.0, 90.0]
    @test g.past[1].T == 70 && g.past[1].t == 20:89 && g.past[1].tstart == 20
    @test_throws ArgumentError segment(fill(0.01, 50))
    @test_throws ArgumentError segment([0.1])
    @test_throws DomainError segment(r; min_duration = -1)
end

@testset "growth_rate_std is aligned to the end of the series" begin
    r = series(181)
    waves = segment(r; growth_rate_std = [0.001, 0.002, 0.003])
    @test all(==(0.001), waves.past[1].growth_rate_std)
    @test waves.current.growth_rate_std[(end - 2):end] == [0.001, 0.002, 0.003]
    @test all(==(0.001), waves.current.growth_rate_std[1:(end - 3)])
    @test all(==(0.004), segment(r; growth_rate_std = 0.004).current.growth_rate_std)
    s = collect(range(0.001, 0.01; length = 181))
    @test segment(r; growth_rate_std = s).past[2].growth_rate_std == s[75:144]
    @test_throws DimensionMismatch segment(r; growth_rate_std = zeros(182))
    @test_throws DimensionMismatch segment(r; growth_rate_std = Float64[])
end

@testset "the log incidence is cut with the rates" begin
    r = series(181)
    x = cumsum(r)
    waves = segment(r; logincidence_mean = x, logincidence_std = [0.01, 0.02])
    @test waves.past[2].logincidence_mean == x[75:144] &&
          waves.current.logincidence_mean == x[145:181]
    @test waves.current.logincidence_std[(end - 1):end] == [0.01, 0.02]
    @test all(==(0.01), waves.past[1].logincidence_std)
    @test isnothing(segment(r).current.logincidence_mean) &&
          all(iszero, segment(r).current.logincidence_std)
    @test_throws DimensionMismatch segment(r; logincidence_mean = x[2:end])
    @test_throws DimensionMismatch segment(r; logincidence_mean = x, logincidence_std = zeros(182))
    @test_throws DomainError CurrentWave([0.1, 0.2], [0, 1]; logincidence_mean = [1, 2], logincidence_std = -1)
    w = CurrentWave(waves.current; logincidence_std = 0.05)
    @test w.logincidence_mean == waves.current.logincidence_mean &&
          all(==(0.05), w.logincidence_std)
end

@testset "segment measures the size of each past wave" begin
    # The exact log incidence of series(181): each wave's closed form, continued from the end of the last
    # (flat before the first start, where the rate is near zero).
    level = cumsum([log(100); [logincidence(θ, duration(θ)) for θ in waves3[1:2]]])
    logx(s) = (k = something(findlast(≤(s), starts3), 1);
        level[k] + logincidence(waves3[k], s - starts3[k]))
    x = logx.(1:181)
    waves = segment(series(181); logincidence_mean = x)
    exact = [quadgk(s -> exp(logx(s)), starts3[k], starts3[k + 1])[1] for k in 1:2]
    @test [w.wave_size for w in waves.past] ≈ exact rtol = 2e-3   # trapezoid on days, starts off by < 0.1
    @test all(isnothing, w.wave_size for w in segment(series(181)).past)
    @test PastWave(waves.past[1]; growth_rate_bias = 0).wave_size == waves.past[1].wave_size
    @test isnothing(PastWave(waves.past[1]; wave_size = nothing).wave_size)
    @test_throws DomainError PastWave([0.1, -0.1], [0, 1]; T = 2, wave_size = 0)
end

@testset "revision error is replaced afterwards" begin
    waves = segment(series(181))
    s = collect(range(0.001, 0.01; length = 181))
    w = CurrentWave(waves.current; growth_rate_std = s[waves.current.i])
    @test w.growth_rate_std == s[145:181] &&
          w.growth_rate_mean == waves.current.growth_rate_mean &&
          w.t == waves.current.t && w.tstart == waves.current.tstart
    @test w.i == waves.current.i && PastWave(waves.past[1]; growth_rate_bias = 0).i == 11:74
    c = PastWave(waves.past[1]; growth_rate_bias = 0.001)
    @test all(==(0.001), c.growth_rate_bias) && c.T == waves.past[1].T &&
          c.tstart == waves.past[1].tstart
    @test_throws DimensionMismatch CurrentWave(waves.current; growth_rate_std = s)
end

@testset "a wave built by hand indexes itself" begin
    @test PastWave([0.1, 0.2, -0.1], [0, 1, 2]; T = 3).i == 1:3
    @test CurrentWave([0.1, 0.2], [0, 1]; i = 5:6).i == 5:6
    @test_throws DimensionMismatch CurrentWave([0.1, 0.2], [0, 1]; i = 5:7)
end
