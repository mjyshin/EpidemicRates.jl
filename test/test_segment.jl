# Three waves on the index grid, starting at fractional indices, after the end of an earlier wave.
# r has a kink at each start, so the linear interpolation of a crossing is off by up to ~0.06 steps.
const waves3 = [WaveParams(; A_peak = 0.05, A_trough = 0.04, T_peak = 20, T_zero = 38, T_trough = 52,
                    T = 64.4),
    WaveParams(; A_peak = 0.06, A_trough = 0.05, T_peak = 18, T_zero = 35, T_trough = 50, T = 70.2),
    WaveParams(; A_peak = 0.04, A_trough = 0.04, T_peak = 22, T_zero = 40, T_trough = 55, T = 80)]
const starts3 = cumsum([10.3, duration(waves3[1]), duration(waves3[2])])

function series(n)
    return map(1:n) do x
        x < starts3[1] && return growth_rate(waves3[1], duration(waves3[1]) - (starts3[1] - x))
        k = findlast(≤(x), starts3)
        growth_rate(waves3[k], x - starts3[k])
    end
end

@testset "segment at the upward zero crossings" begin
    r = series(181)
    h = segment(r)
    @test length(h) == 3
    @test h.starts ≈ starts3 atol = 0.1
    @test [w.T for w in h.complete] ≈ duration.(waves3[1:2]) atol = 0.1
    @test h.ongoing.tlast ≈ 181 - starts3[3] atol = 0.1
    @test h.indices == [11:74, 75:144, 145:181]
    @test h.complete[1].t == (11:74) .- h.starts[1]
    @test h.complete[2].r == r[75:144]
    @test h.complete[2].start == h.starts[2]
    @test all(w -> all(iszero, w.σ), h.complete)
    @test segment(1:181, r).starts == h.starts
    @test sprint(show, MIME"text/plain"(), h) isa String
end

@testset "segment merges starts closer than min_duration" begin
    r = series(181)
    r[130:131] .= 1e-4                          # a shallow dip after the trough of wave 2
    r[132:133] .= -1e-4
    @test length(segment(r).starts) == 4
    @test segment(r; min_duration = 30).starts ≈ starts3 atol = 0.1
end

@testset "segment with missing observations" begin
    r = series(181)
    keep = setdiff(1:181, [9, 10, 11, 12, 40, 41, 75, 120])
    h = segment(keep, r[keep])
    @test h.starts ≈ starts3 atol = 0.5          # a gap straddles the first crossing
    @test keep[h.indices[2]] == setdiff(76:144, [120])
    @test h.ongoing.tlast ≈ 181 - h.starts[3]
    @test_throws ArgumentError segment(reverse(keep), r[keep])
    @test_throws DimensionMismatch segment(1:10, r)
end

@testset "segment at given starts" begin
    r = series(181)
    g = segment(r; starts = [90.0, 20.0, 500.0])
    @test g.starts == [20.0, 90.0]
    @test g.complete[1].T == 70 && g.complete[1].t == 0:69
    @test_throws ArgumentError segment(fill(0.01, 50))
    @test_throws ArgumentError segment([0.1])
    @test_throws DomainError segment(r; min_duration = -1)
end

@testset "revision error is added to a wave afterwards" begin
    h = segment(series(181))
    σ = collect(range(0.001, 0.01; length = 181))
    w = OngoingWave(h.ongoing; σ = σ[last(h.indices)])
    @test w.σ == σ[145:181] && w.r == h.ongoing.r && w.tlast == h.ongoing.tlast
    c = CompleteWave(h.complete[1]; bias = 0.001)
    @test all(==(0.001), c.bias) && c.T == h.complete[1].T && c.start == h.complete[1].start
    @test_throws DimensionMismatch OngoingWave(h.ongoing; σ = σ)
end
