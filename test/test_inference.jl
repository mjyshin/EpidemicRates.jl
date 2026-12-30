using Distributions: logpdf
using DynamicPPL: logjoint, returned

@testset "wave validation" begin
    @test_throws DimensionMismatch PastWave([0.0], [0, 1]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [1, 0]; T = 2)
    @test_throws ArgumentError PastWave([0.0, 0.0], [0, 3]; T = 2)
    @test_throws ArgumentError CurrentWave([0.0, 0.0], [0, 3]; tstart = 1)   # starts after its first time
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
          (:A_peak, :A_trough, :A_onset, :A_end, :T_onset, :T_peak, :T_zero, :T_trough, :T_end, :T,
           :p_onset, :p_end, :p_peak, :p_zero, :p_trough, :q_onset, :q_end, :s_zero, :ϵ,
           :l)                            # the default GP residual's l
    @test all(θ -> θ.ramp == (1, 1, 1), post.wave_params)         # straight ramps by default
    @test size(post[:T_zero]) == (100, 2) && all(≈(post.wave.T), post[:T])   # a past wave's T is observed
    @test post[:T_zero] == map(θ -> inflections(θ).T_zero, post.wave_params)
    @test post[:ϵ] == map(p -> p.ϵ, post.residual_params)
    @test_throws ArgumentError post[:nope]
    @test post[:l] == map(p -> p.l, post.residual_params)
    # The fractions nest: the onset in the wave, the end in the rest, and the phases within the four.
    @test post[:p_onset] ≈ post[:T_onset] ./ post[:T] &&
          post[:p_end] ≈ (post[:T_end] .- post[:T_onset]) ./ (post[:T] .- post[:T_onset])
    @test post[:p_zero] ≈ (post[:T_zero] .- post[:T_onset]) ./ (post[:T_end] .- post[:T_onset]) &&
          post[:p_peak] ≈ (post[:T_peak] .- post[:T_onset]) ./ (post[:T_zero] .- post[:T_onset])
    @test post[:p_trough] ≈ (post[:T_trough] .- post[:T_zero]) ./ (post[:T_end] .- post[:T_zero])
    @test post[:q_onset] ≈ post[:A_onset] ./ post[:A_peak] && post[:q_end] ≈ post[:A_end] ./ post[:A_trough]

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
    @test all(k -> all(==(1), fixed[k]) && isnan(rhat(fixed)[k]), (:κ1, :κ2, :κ3, :κ4))
    @test :l ∉ keys(fixed)
    @test_throws ArgumentError fixed[:l]                               # a white residual has no lengthscale

    # Without padding: the four phases span the wave; a shared κ is one coordinate.
    four = fit(WaveModel(; shape = ContinuousShape(; shared = true), padding = NoPadding(),
            residual = WhiteResidual()), PAST3[1]; ndraws = 50, nchains = 2, rng = Xoshiro(42))
    @test keys(four) == (:A_peak, :A_trough, :T_peak, :T_zero, :T_trough, :T, :p_peak, :p_zero,
        :p_trough, :κ1, :κ2, :κ3, :κ4, :ϵ)
    @test four[:κ1] == four[:κ2] == four[:κ3] == four[:κ4]
    @test all(θ -> θ.pre == θ.post == θ.A_onset == θ.A_end == 0, four.wave_params)
    @test post[:p_zero] != post[:T_zero] ./ post[:T]                   # the onset moves the phases
    @test four[:p_zero] ≈ four[:T_zero] ./ four[:T]
    @test keys(EpidemicRates.marginals(DefaultPrior(), four.model, PAST3[1])) ==
          (:A_peak, :A_trough, :T, :p_peak, :p_zero, :p_trough, :ϵ, :κ)
    @test WaveModel(four.model; padding = LinearPadding()) isa
          WaveModel{<:Any, <:Any, <:Any, LinearPadding}

    # Each padding has its own coordinates; curved ramps sample their slopes under the smooth shape and their
    # curvatures under the κ shapes; held rates have none.
    for (shape, padding, keys_pad, quantities) in (
        (SmoothShape(), ZeroPadding(), (:p_onset, :p_end), ()),
        (SmoothShape(), ConstantPadding(), (:p_onset, :p_end, :q_onset, :q_end), (:q_onset, :q_end)),
        (SmoothShape(), CurvedPadding(), (:q_onset, :μ_edge, :μ_onset, :μ_end), (:s_edge, :s_onset, :s_end)),
        (0.5, CurvedPadding(), (:q_onset, :κ_onset, :κ_end), (:κ_onset, :κ_end)))
        m = WaveModel(; shape, padding, residual = WhiteResidual())
        @test all(in(keys(EpidemicRates.marginals(DefaultPrior(), m, PAST3[1]))), keys_pad)
        pz = fit(m, PAST3[1]; ndraws = 30, nchains = 2, rng = Xoshiro(43))
        @test all(in(keys(pz)), quantities)
        inside = shape isa SmoothShape ? (k -> 0 ≤ k ≤ 2.1) : (k -> -1 ≤ k ≤ 1)
        @test padding isa CurvedPadding ? all(θ -> all(inside, θ.ramp), pz.wave_params) :
              all(θ -> isnothing(θ.ramp), pz.wave_params)
        padding isa ZeroPadding && @test all(θ -> θ.A_onset == θ.A_end == 0 && θ.pre > 0, pz.wave_params)
        shape isa SmoothShape && padding isa CurvedPadding &&
            @test pz[:s_onset] == map(θ -> θ.ramp[2], pz.wave_params)
    end
    smooth4 = fit(WaveModel(; padding = NoPadding(), residual = WhiteResidual()), PAST3[1]; ndraws = 30,
        nchains = 2, rng = Xoshiro(44))
    @test (:s_onset, :s_zero, :s_end) ⊆ keys(smooth4)                  # sampled without padding
end

@testset "prior from past waves" begin
    @test keys(PRIOR3.marginals) == (:A_peak, :A_trough, :T, :p_onset, :p_end, :p_peak, :p_zero,
        :p_trough, :q_onset, :q_end, :ϵ, :l, :s_zero)
    @test PRIOR3.marginals.p_zero isa Beta
    @test all(d -> d isa Beta && d.α ≥ 1 && d.β ≥ 1,                 # shapes floored at 1
        PRIOR3.marginals[(:p_onset, :p_end, :p_peak, :p_zero, :p_trough, :q_onset, :q_end)])
    s = reduce(vcat, [vec(p[:s_zero]) for p in PAST3_POSTS])
    @test PRIOR3.marginals.s_zero isa LogNormal && median(PRIOR3.marginals.s_zero) ≈ exp(mean(log.(s)))
    # A κ shape fits each κ by a Beta on its interval, and curved padding its ramps' curvatures likewise.
    κpost = fit(WaveModel(; shape = ContinuousShape(), padding = CurvedPadding(), residual = WhiteResidual()),
        PAST3[1]; ndraws = 30, nchains = 2, rng = Xoshiro(45))
    κprior = fit(IndependentPrior(), [κpost])
    for k in (:κ1, :κ2, :κ3, :κ4, :κ_onset, :κ_end)
        @test (minimum(κprior.marginals[k]), maximum(κprior.marginals[k])) == (-1, 1)
        @test mean(κprior.marginals[k]) ≈ mean(κpost[k]) atol = 0.03
    end
    @test length(EpidemicRates._with_wave(PRIOR3, CURR_PRIOR).waves.draws) == 4
    @test all(>(30), CURR_PRIOR[:T])                                  # censored at the last observation

    w = CURR_PRIOR.wave
    @test_throws ArgumentError fit(WaveModel(), w)                    # a current wave needs a duration prior
    @test_throws ArgumentError fit(WaveModel(; prior = IndependentPrior()), w)
    # A learned prior is over the parameters of the model its waves were fitted with: one model for all of
    # them, and the same model for the wave it is placed on.
    @test_throws ArgumentError fit(IndependentPrior(), [PAST3_POSTS[1]; κpost])
    @test_throws ArgumentError WaveModel(; prior = PRIOR3, residual = WhiteResidual())
    @test_throws ArgumentError WaveModel(; prior = PRIOR3, shape = 1)
    @test_throws ArgumentError WaveModel(; prior = PRIOR3, padding = NoPadding())
    @test_throws ArgumentError WaveModel(; prior = PRIOR3, residual = GPResidual(; l = 5))
    @test WaveModel(WaveModel(); prior = PRIOR3).prior === PRIOR3     # the model the waves were fitted with
    @test !haskey(κprior.marginals, :l)                                # a white residual has no lengthscale
    # A prior built from marginals carries no model: any model whose coordinates it has.
    @test_throws ArgumentError fit(WaveModel(; prior = IndependentPrior(κprior.marginals)), w)   # needs s_zero
    @test WaveModel(; prior = IndependentPrior(PRIOR3.marginals), residual = WhiteResidual()) isa WaveModel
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
    θ = WaveParams(r.A_peak, r.A_trough, r.Δ, r.κ, r.lv[1:2], r.lv[3])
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
        EpidemicRates._log_observed_size(w_own), r.lv)
    @test exp(ls) ≈ cumulative_incidence(θ, duration(θ); anchor = (0, 100)) rtol = 1e-3

    # A prior on much larger waves than this one makes the fitted wave last longer.
    truth = cumulative_incidence(θtrue, duration(θtrue); anchor = (0, 100))
    big = IndependentPrior(merge(PRIOR3.marginals, (; wave_size = ln(10truth, 0.1))))
    w = CurrentWave(R30, T30; logincidence_mean = LOGX30, logincidence_std = 0.05)
    post = fit(WaveModel(; prior = big), w; SMALL..., rng = Xoshiro(65))
    @test median(post[:T]) > median(CURR_PRIOR[:T]) + 10
    @test "Parameter(logincidence_last_z)" in string.(keys(post.chain))    # the last level is sampled
end

@testset "Float32 storage" begin
    post = PAST3_POSTS[1]
    p32 = WavePosterior{Float32}(post)
    @test p32 isa WavePosterior{Float32}
    @test eltype(p32.wave_params) <: WaveParams{Float32}
    @test isnothing(p32.chain)                                      # the chain is dropped
    @test p32.model === post.model && p32.wave === post.wave        # shared, not copied
    @test p32.retcode === post.retcode && p32.stats == post.stats
    @test keys(p32) == keys(post) && size(p32) == size(post)
    for k in keys(post)
        @test eltype(p32[k]) == Float32
        @test p32[k] ≈ post[k] rtol = 1e-6
    end
    @test eltype(p32) == NamedTuple{keys(post), NTuple{length(keys(post)), Float32}}
    @test rand(Xoshiro(1), p32) isa eltype(p32)
    @test median(p32).T_zero ≈ median(post).T_zero rtol = 1e-6
    # A past wave's T is the sum of its rounded durations, still constant to the stored precision.
    @test isnan(rhat(p32).T) && isnan(ess(p32).T)
    @test rhat(p32).T_zero ≈ rhat(post).T_zero rtol = 1e-3
    @test occursin("—", sprint(show, MIME"text/plain"(), p32))
    back = WavePosterior{Float64}(p32)                              # a round trip keeps the rounded draws
    @test back isa WavePosterior{Float64} && back[:A_peak] == Float64.(p32[:A_peak])
    @test back.wave_params == map(WaveParams{Float64}, p32.wave_params)
    @test WaveParams{Float32}(θtrue) isa WaveParams{Float32}
    @test inflections(WaveParams{Float32}(θtrue)).T_zero ≈ inflections(θtrue).T_zero rtol = 1e-6

    # A prior learned from Float32 posteriors, alone or mixed with Float64 ones, is the Float64 prior.
    for posts in (WavePosterior{Float32}.(PAST3_POSTS), [WavePosterior{Float32}(post); PAST3_POSTS[2:3]])
        prior = fit(IndependentPrior(), posts)
        @test keys(prior.marginals) == keys(PRIOR3.marginals)
        for k in keys(PRIOR3.marginals)
            @test typeof(prior.marginals[k]) == typeof(PRIOR3.marginals[k])
            @test mean(prior.marginals[k]) ≈ mean(PRIOR3.marginals[k]) rtol = 1e-3
            @test std(prior.marginals[k]) ≈ std(PRIOR3.marginals[k]) rtol = 1e-3
        end
    end
end
