using Distributions: logpdf
using DynamicPPL: logjoint, returned

@testset "wave validation" begin
    @test_throws DimensionMismatch PastWave([0.0], [0, 1]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [1, 0]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [0, 3]; T = 2)
    @test_throws ArgumentError CurrentWave([0.0, 0.0], [0, 3]; tlast = 2)
    @test_throws DomainError CurrentWave([0.0, 0.0], [0, 1]; growth_rate_std = -1)
    @test_throws DomainError fit(WaveModel(), PAST3[1]; ndraws = 0)
    @test_throws DomainError fit(WaveModel(), PAST3[1]; nchains = 0)
end

@testset "posterior interface" begin
    post = PAST3_POSTS[1]
    @test PAST3_POSTS isa Vector{<:WavePosterior}                    # fit broadcasts over waves
    @test size(post) == (100, 2) && length(post) == 200 &&
          post.stats == (divergences = post.stats.divergences,
              ndraws = 100, nchains = 2) && post.retcode isa Symbol
    @test keys(post) ==
          (:A_peak, :A_trough, :T_peak, :T_zero, :T_trough, :T, :p_peak, :p_zero, :p_trough,
           :κ, :ϵ, :l)                    # the default GP residual's l
    @test size(post[:T_zero]) == (100, 2) && all(≈(post.wave.T), post[:T])   # a past wave's T is observed
    @test post[:T_zero] == map(θ -> inflections(θ).T_zero, post.wave_params)
    @test post[:ϵ] == map(p -> p.ϵ, post.residual_params)
    @test_throws ArgumentError post[:nope]
    @test post[:l] == map(p -> p.l, post.residual_params)
    @test post[:p_zero] ≈ post[:T_zero] ./ post[:T] && post[:p_peak] ≈ post[:T_peak] ./ post[:T_zero]
    @test post[:p_trough] ≈ (post[:T_trough] .- post[:T_zero]) ./ (post[:T] .- post[:T_zero])

    # Fields: the record of the fit and the draws as objects; quantities are indexed by name.
    @test propertynames(post) ==
          (:model, :wave, :retcode, :stats, :chain, :wave_params, :residual_params)
    @test post.wave_params isa Matrix{<:WaveParams} &&
          size(post.residual_params) == size(post)
    @test !hasproperty(post, :ϵ) && !hasproperty(post, :draws)

    m = median(post)
    @test keys(m) == keys(post) && m.ϵ == median(vec(post[:ϵ])) &&
          m.T_zero == median(vec(post[:T_zero]))
    @test mean(post).A_peak ≈ mean(post[:A_peak])
    q = quantile(post, (0.1, 0.9))
    @test keys(q) == keys(post) && q.T_zero == quantile(vec(post[:T_zero]), [0.1, 0.9])
    @test quantile(post, 0.5) == m

    d = rand(Xoshiro(1), post)
    @test d isa eltype(post) &&
          any(
        i -> post.wave_params[i].A_peak == d.A_peak && post.residual_params[i].ϵ == d.ϵ,
        eachindex(post.wave_params))
    @test length(rand(Xoshiro(2), post, 5)) == 5 && eltype(rand(post, 3)) == eltype(post)

    rh, es = rhat(post), ess(post)
    @test keys(rh) == keys(post) && isnan(rh.T) && isnan(es.T) &&
          all(isfinite, filter(!isnan, collect(rh)))
    s = summarystats(post)
    @test s.name == collect(keys(post)) && s.q50 ≈ collect(values(m)) &&
          isequal(s.rhat, collect(values(rh)))
    @test keys(summarystats(post; quantiles = (0.1, 0.25))) ==
          (:name, :mean, :std, :q10, :q25, :ess, :rhat)
    text = sprint(show, MIME"text/plain"(), post)
    @test all(k -> occursin(string(":", k), text), keys(post)) &&
          occursin("residual_params", text)

    fixed = fit(WaveModel(; shape = 1, residual = WhiteResidual()), PAST3[1]; ndraws = 50, nchains = 2,
        rng = Xoshiro(41))
    @test all(==(1), fixed[:κ]) && isnan(rhat(fixed).κ)
    @test :l ∉ keys(fixed)
    @test_throws ArgumentError fixed[:l]                               # a white residual has no lengthscale
end

@testset "prior from past waves" begin
    @test keys(PRIOR3.marginals) == (:A_peak, :A_trough, :T, :p_peak, :p_zero, :p_trough, :ϵ, :l, :κ)
    @test PRIOR3.marginals.p_zero isa Beta
    @test (minimum(PRIOR3.marginals.κ), maximum(PRIOR3.marginals.κ)) == (-1, 1)
    κs = reduce(vcat, [p[:κ] for p in PAST3_POSTS])
    @test mean(PRIOR3.marginals.κ) ≈ mean(κs) atol = 0.02
    @test length(EpidemicRates._with_wave(PRIOR3, CURR_PRIOR).waves.draws) == 4
    @test all(>(30), CURR_PRIOR[:T])                                  # censored at the last observation

    w = CURR_PRIOR.wave
    @test_throws ArgumentError fit(WaveModel(), w)                    # a current wave needs a duration prior
    @test_throws ArgumentError fit(WaveModel(; prior = IndependentPrior()), w)
    white = fit(IndependentPrior(), PAST3_POSTS[1:2]; model = WaveModel(; residual = WhiteResidual()))
    @test !haskey(white.marginals, :l)
    @test_throws ArgumentError fit(WaveModel(; prior = white), w)     # no l for the default GP residual
    fixed = fit(IndependentPrior(), PAST3_POSTS[1:2]; model = WaveModel(; shape = 1))
    @test !haskey(fixed.marginals, :κ)                               # a fixed κ has no marginal
    @test_throws ArgumentError fit(WaveModel(; prior = fixed), w)     # but a continuous κ needs one
end

@testset "DefaultPrior's spread is the coefficient of variation" begin
    w = PAST3[1]
    for spread in (0.1, 1.0)
        m = EpidemicRates.marginals(
            DefaultPrior(; spread), WaveModel(;
                residual = GPResidual()), w)
        @test all(std(m[k]) / mean(m[k]) ≈ spread
        for k in (:A_peak, :A_trough, :T, :ϵ, :l))
        @test median(m[:l]) ≈ w.T / 12 && median(m[:T]) ≈ w.T
        @test all(k -> m[k] == Beta(2, 2), (:p_peak, :p_zero, :p_trough))  # centred on equal phases
    end
end

@testset "prior on the wave size" begin
    sizes = [2000.0, 3000.0, 4500.0]
    sized = [with_wave(p, PastWave(p.wave; wave_size = s))
             for (p, s) in zip(PAST3_POSTS, sizes)]
    prior = fit(IndependentPrior(), sized)
    @test prior.marginals.wave_size == fit(LogNormal, sizes)          # one size per wave
    @test !haskey(fit(IndependentPrior(), [sized[1]; PAST3_POSTS[2:3]]).marginals, :wave_size)
    @test haskey(EpidemicRates._with_wave(prior, CURR_PRIOR).marginals, :wave_size)
    legacy = fit(IndependentPrior(; wave_size = false), sized)           # the model without the size
    @test !haskey(legacy.marginals, :wave_size) && legacy.marginals == PRIOR3.marginals
    @test !haskey(EpidemicRates._with_wave(legacy, CURR_PRIOR).marginals, :wave_size)

    # With an exact level, the size enters as the density of the log size, logpdf(d, s) + log s. The size is
    # the observed incidence to the last observation (a trapezoid, as `segment` measures past waves), plus the
    # model's incidence from there to the wave's end, through the last observed level (as `predict` continues).
    exact = CurrentWave(R30, T30; logincidence_mean = LOGX30, logincidence_std = 0)
    model = WaveModel(; prior)
    x = rand(Xoshiro(3), turing_model(model, exact))
    unsized = WaveModel(; prior = legacy)
    r = returned(turing_model(model, exact), x)
    θ = WaveParams(r.A_peak, r.A_trough, r.Δ, r.κ)
    X30 = exp.(LOGX30)
    observed = first(T30) * first(X30) +
               sum(diff(T30) .* (X30[2:end] .+ X30[1:(end - 1)]) ./ 2)
    anchor = (last(T30), last(X30))
    s = observed + cumulative_incidence(θ, duration(θ); anchor) -
        cumulative_incidence(θ, last(T30); anchor)
    @test logjoint(turing_model(model, exact), x) -
          logjoint(turing_model(unsized, exact), x) ≈
          logpdf(prior.marginals.wave_size, s) + log(s)
    @test logjoint(turing_model(model, CurrentWave(R30, T30)), x) ==       # no log incidence: no size
          logjoint(turing_model(unsized, CurrentWave(R30, T30)), x)

    # When the log incidence is the model's own, the size is the model's whole-wave size, as before.
    own = log(100) .+ [logincidence(θ, t) for t in T30]
    w_own = CurrentWave(R30, T30; logincidence_mean = own)
    ls = EpidemicRates._log_wave_size(w_own, r.A_peak, r.A_trough, r.Δ, θ.κ, last(own),
        EpidemicRates._log_observed_size(w_own))
    @test exp(ls) ≈ cumulative_incidence(θ, duration(θ); anchor = (0, 100)) rtol = 1e-3

    # A prior on much larger waves than this one makes the fitted wave last longer.
    truth = cumulative_incidence(θtrue, duration(θtrue); anchor = (0, 100))
    big = IndependentPrior(merge(PRIOR3.marginals, (; wave_size = ln(10truth, 0.1))))
    w = CurrentWave(R30, T30; logincidence_mean = LOGX30, logincidence_std = 0.05)
    post = fit(WaveModel(; prior = big), w; SMALL..., rng = Xoshiro(65))
    @test median(post[:T]) > median(CURR_PRIOR[:T]) + 10
    @test "Parameter(logincidence_last_z)" in string.(keys(post.chain))    # the last level is sampled
end
