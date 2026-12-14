using EpidemicRates: KAPPA_RANGE, _profile
using ForwardDiff: ForwardDiff
using QuadGK: quadgk

# Eq. (2) of Shin, Paireau & Cauchemez (2026).
function paper_rate(t, A_p, A_t, T_p, T_z, T_tr, T)
    t ≤ T_p && return A_p * sin(π / 2 * t / T_p)
    t ≤ T_z && return A_p * cos(π / 2 * (t - T_p) / (T_z - T_p))
    t ≤ T_tr && return -A_t * sin(π / 2 * (t - T_z) / (T_tr - T_z))
    return -A_t * cos(π / 2 * (t - T_tr) / (T - T_tr))
end

const θ0 = WaveParams(;
    A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54,
    T = 65)

@testset "parameters" begin
    @test inflections(θ0) ==
          (T_onset = 0.0, T_peak = 21.0, T_zero = 39.0, T_trough = 54.0, T_end = 65.0, T = 65.0)
    @test θ0.Δ == (21.0, 18.0, 15.0, 11.0)
    @test duration(θ0) == 65
    @test WaveParams(; A_peak = 0.045, A_trough = 0.043, Δ = (21, 18, 15, 11)).Δ == θ0.Δ
    @test rate_peak(θ0) == (time = 21.0, value = 0.045)
    @test rate_trough(θ0) == (time = 54.0, value = -0.043)
    @test_throws ArgumentError WaveParams(; A_peak = 1, A_trough = 1, T_peak = 1)
    @test_throws ArgumentError WaveParams(; A_peak = 1, A_trough = 1, Δ = (1, 1, 1, 1), T = 4)
    @test_throws DomainError WaveParams(; A_peak = -1, A_trough = 1, Δ = (1, 1, 1, 1))
    @test_throws DomainError WaveParams(; A_peak = 1, A_trough = 1, T_peak = 2, T_zero = 1,
        T_trough = 3, T = 4)
    @test_throws DomainError WaveParams(; A_peak = 1, A_trough = 1, Δ = (1, 1, 1, 1), κ = 1.5)
    @test sprint(show, θ0) isa String
end

@testset "copy with replaced fields" begin
    @test WaveParams(θ0) === θ0
    θ = WaveParams(θ0; A_peak = 0.05, κ = 0)
    @test (θ.A_peak, θ.A_trough, θ.Δ, θ.κ) == (0.05, 0.043, θ0.Δ, (0.0, 0.0, 0.0, 0.0))
    @test inflections(WaveParams(θ0; T_zero = 42)) ==
          (T_onset = 0.0, T_peak = 21.0, T_zero = 42.0, T_trough = 54.0, T_end = 65.0, T = 65.0)
    @test WaveParams(θ0; Δ1 = 25, Δ4 = 5).Δ == (25.0, 18.0, 15.0, 5.0)
    @test WaveParams(θ0; Δ = (1, 2, 3, 4)).Δ == (1.0, 2.0, 3.0, 4.0)
    @test_throws ArgumentError WaveParams(θ0; T_zero = 42, Δ1 = 25)
    @test_throws ArgumentError WaveParams(θ0; nope = 1)
    @test_throws DomainError WaveParams(θ0; T_zero = 60)
    @test (@allocated WaveParams(θ0; T_zero = 42)) == 0
end

@testset "κ = 1 is the paper's model" begin
    for t in range(0, 65; length = 301)
        @test growth_rate(θ0, t) ≈ paper_rate(t, 0.045, 0.043, 21, 39, 54, 65) atol = 1e-15
    end
    @test growth_rate(θ0, -1) == 0
    @test growth_rate(θ0, 70) == 0
end

# κ = -1: each quarter sine of Eq. (2) reflected through the midpoint of its phase.
function reflected_rate(t, A_p, A_t, T_p, T_z, T_tr, T)
    t ≤ T_p && return A_p * (1 - cos(π / 2 * t / T_p))
    t ≤ T_z && return A_p * (1 - sin(π / 2 * (t - T_p) / (T_z - T_p)))
    t ≤ T_tr && return -A_t * (1 - cos(π / 2 * (t - T_z) / (T_tr - T_z)))
    return -A_t * (1 - sin(π / 2 * (t - T_tr) / (T - T_tr)))
end

@testset "κ = -1 is the reflected sinusoids" begin
    θ = WaveParams(θ0; κ = -1)
    for t in range(0, 65; length = 301)
        @test growth_rate(θ, t) ≈ reflected_rate(t, 0.045, 0.043, 21, 39, 54, 65) atol = 1e-15
    end
    u = range(0, 1; length = 101)
    for κ in (0.3, 0.7, 1.0)
        @test _profile.(u, -κ) ≈ 1 .- _profile.(1 .- u, κ)
    end
end

@testset "phases II and IV use the reflection g(1 - u)" begin
    for κ in (-1.0, 0.3)
        θ = WaveParams(; A_peak = 1, A_trough = 1, Δ = (1, 1, 1, 1), κ)
        @test growth_rate(θ, 1.5) ≈ _profile(0.5, κ)
        @test growth_rate(θ, 3.25) ≈ -_profile(0.75, κ)
        @test !(growth_rate(θ, 1.5) ≈ 1 - _profile(0.5, κ))
    end
end

@testset "profile is monotone on KAPPA_RANGE" begin
    u = range(0, 1; length = 201)
    for κ in (KAPPA_RANGE..., 0.0, 0.5)
        @test all(diff(_profile.(u, κ)) .≥ -1e-12)
    end
    @test !all(diff(_profile.(u, 1.05)) .≥ 0)
    @test !all(diff(_profile.(u, -1.05)) .≥ 0)
end

@testset "logincidence is the closed-form integral" begin
    for κ in (-1.0, -0.6, 0.0, 0.4, 1.0)
        θ = WaveParams(;
            A_peak = 0.05, A_trough = 0.03, T_peak = 10, T_zero = 30, T_trough = 45,
            T = 80, κ)
        for t in (0.0, 5.0, 10.0, 22.0, 30.0, 40.0, 45.0, 60.0, 80.0, 95.0)
            exact, _ = quadgk(s -> growth_rate(θ, s), 0, t; rtol = 1e-12)
            @test logincidence(θ, t) ≈ exact atol = 1e-10
        end
    end
end

# The wave with padding held before the onset and after the end, a curvature per phase, and levels.
const θ6 = WaveParams(; A_peak = 0.05, A_trough = 0.03, A_onset = 0.01, A_end = 0.006, T_onset = 8,
    T_peak = 18, T_zero = 38, T_trough = 53, T_end = 70, T = 80, κ = (1.0, 0.4, -0.6, -1.0))

@testset "onset, end and levels" begin
    @test inflections(θ6) ==
          (T_onset = 8.0, T_peak = 18.0, T_zero = 38.0, T_trough = 53.0, T_end = 70.0, T = 80.0)
    @test θ6.Δ == (10.0, 20.0, 15.0, 17.0) && (θ6.pre, θ6.post) == (8.0, 10.0)
    @test WaveParams(; A_peak = 0.05, A_trough = 0.03, A_onset = 0.01, A_end = 0.006,
        Δ = (8, 10, 20, 15, 17, 10), κ = θ6.κ) == θ6
    @test duration(θ6) == 80 && rate_peak(θ6) == (time = 18.0, value = 0.05)
    @test all(==(0.01), growth_rate.(θ6, 0:0.5:8))                    # constant before the onset
    @test all(==(-0.006), growth_rate.(θ6, 70.5:0.5:80))              # and after the end
    @test growth_rate(θ6, 81) == 0 && growth_rate(θ6, -1) == 0
    @test growth_rate(θ6, 18) ≈ 0.05 && abs(growth_rate(θ6, 38)) < 1e-15 &&
          growth_rate(θ6, 53) ≈ -0.03 && growth_rate(θ6, 70) ≈ -0.006
    @test growth_rate(θ6, 8 + 1e-9) ≈ 0.01 atol = 1e-9                # continuous at the onset
    @test issorted(growth_rate.(θ6, 8:0.5:18)) && issorted(growth_rate.(θ6, 53:0.5:70))

    # Each phase follows the profile of its own κ, from the level to the amplitude.
    u = 0.3
    @test growth_rate(θ6, 8 + 10u) ≈ 0.01 + 0.04 * _profile(u, 1.0)
    @test growth_rate(θ6, 18 + 20u) ≈ 0.05 * _profile(1 - u, 0.4)
    @test growth_rate(θ6, 38 + 15u) ≈ -0.03 * _profile(u, -0.6)
    @test growth_rate(θ6, 53 + 17u) ≈ -0.006 - 0.024 * _profile(1 - u, -1.0)

    for t in (0.0, 5.0, 8.0, 12.0, 30.0, 45.0, 60.0, 70.0, 75.0, 80.0, 95.0)
        exact, _ = quadgk(s -> growth_rate(θ6, s), 0, t; rtol = 1e-12)
        @test logincidence(θ6, t) ≈ exact atol = 1e-10
        exact, _ = quadgk(s -> incidence(θ6, s; anchor = (12, 300)), 0, t; rtol = 1e-13)
        @test cumulative_incidence(θ6, t; anchor = (12, 300)) ≈ exact rtol = 1e-10
    end

    # No padding and zero levels are the four phases; one κ is four equal ones.
    θ4 = WaveParams(θ0; T_onset = 0, T_end = 65)
    @test θ4 == θ0 && WaveParams(θ0; κ = (1, 1, 1, 1)) == θ0
    @test WaveParams(θ6; Δ = (1, 2, 3, 4)).Δ == (1.0, 2.0, 3.0, 4.0) &&
          WaveParams(θ6; Δ = (1, 2, 3, 4)).pre == 8
    @test inflections(WaveParams(θ6; T_onset = 10)).T_onset == 10
    @test_throws DomainError WaveParams(θ6; A_onset = 0.06)           # above the peak
    @test_throws DomainError WaveParams(θ6; A_end = -0.01)
    @test_throws DomainError WaveParams(θ6; κ = (1, 1, 1, 2))
    @test occursin("κ = (1.0, 0.4, -0.6, -1.0)", sprint(show, θ6)) &&
          occursin("T_onset = 8.0", sprint(show, θ6)) && !occursin("T_onset", sprint(show, θ0))

    f(x) = logincidence(WaveParams(x[1], x[2], Tuple(x[3:8]), Tuple(x[9:12]), (x[13], x[14])), 66.0)
    x = [0.05, 0.03, 8.0, 10.0, 20.0, 15.0, 17.0, 10.0, 0.9, 0.4, -0.6, -0.8, 0.01, 0.006]
    h = 1e-6
    fd = [(f(x .+ h .* (eachindex(x) .== i)) - f(x .- h .* (eachindex(x) .== i))) / 2h
          for i in eachindex(x)]
    @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1e-6
end

@testset "ramped padding" begin
    θ = WaveParams(θ6; ramp = (1.0, -0.6))
    @test θ.ramp == (1.0, -0.6) && WaveParams(θ6; ramp = 0).ramp == (0.0, 0.0)
    @test growth_rate(θ, 0) == 0 && abs(growth_rate(θ, 80)) < 1e-15        # from and to a zero rate
    @test growth_rate(θ, 8) ≈ 0.01 && growth_rate(θ, 70) ≈ -0.006            # the levels at the joints
    # The ramps follow g_κ mirrored: κ = 1 slow to fast into the onset, fast to slow out of the end.
    u = 0.3
    @test growth_rate(θ, 8u) ≈ 0.01 * (1 - _profile(1 - u, 1.0))
    @test growth_rate(θ, 70 + 10u) ≈ -0.006 * (1 - _profile(u, -0.6))
    @test growth_rate(θ, 4) < 0.005 < growth_rate(WaveParams(θ; ramp = (-1.0, -0.6)), 4)
    lin = WaveParams(θ6; ramp = 0)
    @test growth_rate(lin, 2) ≈ 0.01 * 2 / 8 && growth_rate(lin, 75) ≈ -0.006 / 2   # straight ramps
    for θr in (θ, lin), t in (0.0, 3.0, 8.0, 12.0, 45.0, 70.0, 74.0, 80.0, 95.0)
        exact, _ = quadgk(s -> growth_rate(θr, s), 0, t; rtol = 1e-12)
        @test logincidence(θr, t) ≈ exact atol = 1e-10
        exact, _ = quadgk(s -> incidence(θr, s; anchor = (12, 300)), 0, t; rtol = 1e-13)
        @test cumulative_incidence(θr, t; anchor = (12, 300)) ≈ exact rtol = 1e-10
    end
    @test_throws DomainError WaveParams(θ6; ramp = (1.0, 1.5))
    @test occursin("ramp = (1.0, -0.6)", sprint(show, θ)) && !occursin("ramp", sprint(show, θ6))

    f(x) = logincidence(WaveParams(x[1], x[2], Tuple(x[3:8]), 0.5, (x[9], x[10]), (x[11], x[12])), 76.0)
    x = [0.05, 0.03, 8.0, 10.0, 20.0, 15.0, 17.0, 10.0, 0.01, 0.006, 0.7, -0.4]
    h = 1e-6
    fd = [(f(x .+ h .* (eachindex(x) .== i)) - f(x .- h .* (eachindex(x) .== i))) / 2h
          for i in eachindex(x)]
    @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1e-6
end

@testset "incidence and its peak" begin
    @test incidence(θ0, 10; anchor = (10, 250)) ≈ 250
    @test incidence(θ0, 0) == 1
    peak = incidence_peak(θ0; anchor = (0, 100))
    @test peak.time == 39
    @test all(incidence(θ0, t; anchor = (0, 100)) ≤ peak.value + 1e-12 for t in 0:0.5:65)
end

@testset "cumulative incidence" begin
    for κ in (-1.0, -0.6, 0.0, 0.4, 1.0)
        θ = WaveParams(;
            A_peak = 0.05, A_trough = 0.03, T_peak = 10, T_zero = 30, T_trough = 45,
            T = 80, κ)
        for t in (5.0, 22.0, 45.0, 80.0, 95.0)              # within phases, at a boundary, past the end
            exact, _ = quadgk(s -> incidence(θ, s; anchor = (12, 300)), 0, t; rtol = 1e-13)
            @test cumulative_incidence(θ, t; anchor = (12, 300)) ≈ exact rtol = 1e-10
        end
    end
    @test cumulative_incidence(θ0, 0) == 0
    @test_throws DomainError cumulative_incidence(θ0, -1)
    f(x) = cumulative_incidence(WaveParams(x[1], x[2], (x[3], x[4], x[5], x[6]), x[7]), 70.0)
    x = [0.05, 0.03, 10.0, 20.0, 15.0, 35.0, 0.6]
    h = 1e-6
    fd = [(f(x .+ h .* (1:7 .== i)) - f(x .- h .* (1:7 .== i))) / 2h for i in 1:7]
    @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1e-6
end

@testset "gradients" begin
    f(x) = logincidence(WaveParams(x[1], x[2], (x[3], x[4], x[5], x[6]), x[7]), 33.0)
    x = [0.05, 0.03, 10.0, 20.0, 15.0, 35.0, 0.6]
    g = ForwardDiff.gradient(f, x)
    h = 1e-6
    fd = [(f(x .+ h .* (1:7 .== i)) - f(x .- h .* (1:7 .== i))) / 2h for i in 1:7]
    @test g ≈ fd rtol = 1e-6
end

@testset "shape specifications" begin
    @test WaveModel(; shape = 1).shape == FixedShape(1.0)
    @test WaveModel().shape isa SmoothShape && WaveModel().padding isa LinearPadding
    @test WaveModel(WaveModel(); shape = 0.5).shape == FixedShape(0.5)
    @test WaveModel(; shape = (1, 0, 0, -1)).shape == FixedShape((1, 0, 0, -1))
    @test FixedShape(0.5).κ == (0.5, 0.5, 0.5, 0.5)
    @test !ContinuousShape().shared && ContinuousShape(; shared = true).shared
    @test WaveModel(WaveModel(); padding = NoPadding()).padding isa NoPadding
    @test_throws DomainError FixedShape(2)
    @test_throws DomainError FixedShape((1, 0, 0, 2))
    @test_throws ArgumentError FixedShape((1, 0))
    @test_throws DomainError ContinuousShape(0.5, 0.2)
end

@testset "smooth shape" begin
    Slopes = EpidemicRates.Slopes
    for κ in (Slopes(0.0, 0.3, 0.0), Slopes(1.0, 1.5, 1.0), Slopes(2.1, 4.0, 0.3)),
        (pre, post, lv) in ((10.0, 12.0, (0.03, 0.02)), (2.0, 3.0, (0.08, 0.05)), (10.0, 12.0, (0.0, 0.0)),
            (0.0, 0.0, (0.0, 0.0))),
        rp in (nothing, 1.0, (0.4, 2.0, 1.2))

        θ = WaveParams(0.25, 0.2, (pre, 14.0, 16.0, 11.0, 13.0, post), κ, lv, rp)
        k = inflections(θ)
        r = s -> growth_rate(θ, s)
        @test r(0) ≈ (isnothing(rp) ? lv[1] : 0) atol = 1e-14            # ramps start from zero
        rp == 1.0 && pre > 0 && @test r(pre / 3) ≈ lv[1] / 3                 # straight ramps
        @test growth_rate(θ, k.T_peak) ≈ 0.25 && growth_rate(θ, k.T_trough) ≈ -0.2 &&
              abs(growth_rate(θ, k.T_zero)) < 1e-12
        pre > 0 && @test r(k.T_onset) ≈ lv[1] && r(k.T_end) ≈ -lv[2]
        @test all(diff(r.(0:0.01:k.T_peak)) .≥ -1e-12)                      # monotone rise
        for t in (1.0, 5.0, 10.0, 17.0, 31.0, 45.0, 55.0, 64.0, 70.0, 90.0)
            exact, _ = quadgk(r, 0, t; rtol = 1e-12)
            @test logincidence(θ, t) ≈ exact atol = 1e-8
        end
        for tj in values(k)[1:5]                                  # no kink at a joint inside the wave
            0 < tj < k.T || continue
            h = 1e-5
            @test abs((r(tj) - r(tj - h)) / h - (r(tj + h) - r(tj)) / h) < 1e-6
        end
    end
    # With padding, the slopes at the onset and end come from it, and only s_zero is shown.
    θ = WaveParams(0.25, 0.2, (10.0, 14.0, 16.0, 11.0, 13.0, 12.0), Slopes(1.0, 1.5, 1.0), (0.03, 0.02), 1)
    @test occursin("κ = (s_zero = 1.5), ramp = linear", sprint(show, θ))
    @test θ.ramp == (1, 1, 1)
    # A ramp's slope at the onset is phase I's slope there.
    c = WaveParams(θ; ramp = (0.5, 1.8, 0.7))
    h = 1e-6
    @test (growth_rate(c, 10) - growth_rate(c, 10 - h)) / h ≈ 1.8 * 0.03 / 10 rtol = 1e-4
    @test (growth_rate(c, 10 + h) - growth_rate(c, 10)) / h ≈ 1.8 * 0.03 / 10 rtol = 1e-4
    @test (growth_rate(c, h) - growth_rate(c, 0)) / h ≈ 0.5 * 0.03 / 10 rtol = 1e-4
    @test_throws DomainError WaveParams(θ; ramp = (1.0, -0.6))           # two curvatures are for κ
    @test_throws DomainError WaveParams(θ; ramp = (1.0, 2.5, 1.0))
    @test occursin("s_onset = 0.4", sprint(show, WaveParams(0.25, 0.2, (14.0, 16.0, 11.0, 13.0),
        Slopes(0.4, 1.5, 1.0))))
    @test_throws DomainError WaveParams(0.25, 0.2, (14.0, 16.0, 11.0, 13.0), Slopes(3.0, 1.0, 1.0))
    @test_throws DomainError WaveParams(0.25, 0.2, (14.0, 16.0, 11.0, 13.0), Slopes(1.0, 0.0, 1.0))

    f(x) = logincidence(WaveParams(x[1], x[2], Tuple(x[3:8]), Slopes(1.0, x[9], 1.0), (x[10], x[11]),
        (x[12], x[13], x[14])), 66.0)
    x = [0.25, 0.2, 10.0, 14.0, 16.0, 11.0, 13.0, 12.0, 1.3, 0.03, 0.02, 0.6, 1.4, 0.8]
    h = 1e-6
    fd = [(f(x .+ h .* (eachindex(x) .== i)) - f(x .- h .* (eachindex(x) .== i))) / 2h
          for i in eachindex(x)]
    @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1e-6
end
