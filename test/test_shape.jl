using EpidemicRates: KAPPA_RANGE, _profile, coords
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
    @test inflections(θ0) == (T_peak = 21.0, T_zero = 39.0, T_trough = 54.0, T = 65.0)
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
    @test (θ.A_peak, θ.A_trough, θ.Δ, θ.κ) == (0.05, 0.043, θ0.Δ, 0.0)
    @test inflections(WaveParams(θ0; T_zero = 42)) ==
          (T_peak = 21.0, T_zero = 42.0, T_trough = 54.0, T = 65.0)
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

@testset "coordinates" begin
    @test coords(Durations(), θ0) == (Δ1 = 21.0, Δ2 = 18.0, Δ3 = 15.0, Δ4 = 11.0)
    @test coords(InflectionTimes(), θ0) == inflections(θ0)
    c = coords(Fractions(), θ0)
    @test sum(c.fractions) ≈ 1
    @test c.T == 65
    a = coords(Areas(), θ0)
    @test a.rise ≈ logincidence(θ0, 39)
    @test all(EpidemicRates._amplitudes(Areas(), a, θ0.Δ, θ0.κ) .≈ (θ0.A_peak, θ0.A_trough))
end

@testset "shape specifications" begin
    @test WaveModel(; shape = 1).shape == FixedShape(1.0)
    @test WaveModel().shape isa ContinuousShape
    @test WaveModel(WaveModel(); shape = DiscreteShape()).shape isa DiscreteShape
    @test_throws DomainError FixedShape(2)
    @test_throws ArgumentError DiscreteShape([0.0, 0.0])
    @test_throws DomainError ContinuousShape(0.5, 0.2)
end
