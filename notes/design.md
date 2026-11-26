# EpidemicRates.jl: refactoring design (rev. 3, 2026-11-23)

This package implements Shin, Paireau & Cauchemez (2026), *Epidemics* 55, 100908: a four-phase growth-rate wave
model, priors learned from past waves, and real-time forecasting. This note is a plan for rewriting it to the
standard of the user's refactored packages (TimeSeriesDecompositions, DelayDynamics, QuantileDistributions) and
of SciML / JuliaGPs / Turing / MLJ / Lux.

Rev. 2 includes an external critical review of rev. 1. The rev-1 mistakes that review found are listed in §11,
so they are not reintroduced.

## 0. Status before the refactor

Done on 2026-11-23 (uncommitted):
- **Compat bounds.** They were pinned to exact patch versions; they are now semver ranges. `LinearAlgebra = "1.12.0"`
  contradicted `julia = "1.10"` and is now `"1"`.
- **Package versions.** Turing 0.42.9 → 0.49.0, Distributions 0.25.135, StatsBase 0.34.14, KernelDensity 0.6.13,
  Parameters 0.13.1.
- **Minimal port for Turing ≥ 0.48.** Turing removed per-variable `MH(:x => proposal)`. `get_sampler` now builds
  `Gibbs(:x => MH(σ²·I₁), ...)`: a random walk in linked space, with default scales resized for that space.
  `returned(model, chain)` now returns a `DimMatrix`, so it is wrapped in `Array`.
- **Supported Julia versions.** The package supports LTS (1.10) and the current release (1.13), like its sibling packages.
  - Compat is `julia = "1.10"`. Check locally with `julia +1.10` and `julia +release`. The CI matrix is `1.10`/`1.13`/`pre`.
  - Turing, DynamicPPL and Bijectors need ≥ 1.10.8, which the resolver enforces.
  - No language features newer than 1.10 (e.g. `public`). Use SciMLPublic's `@public`, as DelayDynamics does.
  - Verified: the same versions and the same posterior on 1.10.12 and 1.13.0.
- **Synthetic check.** On a wave-3-like truth with noise sd 0.002, both `legacy_past` and `sample_past` recover the
  truth: `T_zero` 90% CI [38.6, 39.4], truth 39.

**Performance baseline.** Measured after compilation, on one synthetic wave, with 4 seeds for NUTS. The priors
differ: the legacy ϵ prior is informative.

| | per log-density evaluation | wall time | min bulk ESS / s |
|---|---|---|---|
| legacy Gibbs (single-site RW-MH) | 68 µs | 13.8 s / 3000 it | ≈ 17 |
| prototype (one vector, NUTS, ForwardDiff) | 1.2 µs | 0.2 s / 2500 it | ≈ 5000–6900 |

**Turing vs AdvancedHMC** (measured 2026-11-23; `scratchpad/cmp/`; same wave, same prior, same posterior):
- **Load time:** `using Turing` takes 1.9 s; the AdvancedHMC stack takes 0.7 s.
- **Time-to-first-result:** 9.3 s vs 5.6 s.
- **Per fit after compilation:** 0.14 s with a named-variable Turing `@model`, vs 0.21–0.24 s.
- **Readability:** the hand-written log density picked up an index bug (amplitudes read as fractions) that named
  variables make impossible.
- **Decision:** Turing. The startup cost is paid once per session, and PrecompileTools reduces it.

- About 300× in ESS/s overall, and about 57× of that is the likelihood rewrite alone.
- The 25–49 s quoted in rev. 1 was mostly compilation. Time-to-first-result is what matters for a daily script, so the
  rewrite gets a PrecompileTools workload, measured separately.
- The prototype had 4 divergences on 1 seed out of 4. These are monitored, not ignored.

## 1. Audit of the current code

1. **The model spec, its parameter values and the inference settings are mixed together.** `TimeParam` holds the
   shape values, `c1..c4`, `ϵ1..ϵ4` and an unused `l`. Choices are encoded as `NaN` sentinels (`T_fixed=NaN`, proposal
   `NaN` = "don't sample"), positional slices (`θ̄[7:10]`) and a `Param::Type` keyword.
2. **Two parametrisations (`TimeParam`/`DeltaParam`) with near-duplicate `@model`s**, ×2 for `legacy`, plus
   `*Prior`, `get_prior`, `get_sampler` and `get_distribution`. Adding a parameter touches about 12 places.
3. **Abstract `::Real` fields.** `r̂(t, ::DeltaParam)` converts to `TimeParam` (keyword constructor plus `@assert`)
   once per time point.
4. **The discrete `c` rules out gradient-based samplers**, and the `−Inf` guards make the target discontinuous.
5. **Truncation bounds that depend on other parameters, with no normalising factor.** In `mcmc.jl`,
   `T ~ truncated(ρ.T, lower=max(T_min, T_trough))`, and the legacy `DeltaParam` does the same with `ΔT1`. The
   "the wave has not ended" censoring is therefore wrong (§4.2). The legacy `TimeParam` model samples `T` first,
   against a constant bound, and is fine.
6. **The prior hand-off is ad hoc:**
   - exactly 200 draws per wave are subsampled (`@assert ≥ 200`);
   - the marginals are independent;
   - ϵ is hard-truncated to the past mean ± 1 sd.
7. **Exported Unicode names return plot-shaped NamedTuples.** The parameter structs also implement
   `Base.iterate`/`getindex`, and `mean`/`median` round the `c`s by position.
8. **`@assert` is used for validation; there are no tests; and the periodic `mod(t, T)` silently repeats the wave.**
9. **The rest of the pipeline lives in EndemicWaves.jl:** wave segmentation, revision error, forecasting and WIS.

## 2. Scope and naming

**EpidemicRates owns:**
- the wave shape;
- the wave parameters;
- segmentation of one vintage's series into waves;
- the revision-error model;
- Bayesian fits of single waves and of priors across waves;
- forecasting and scoring.

**Smoothing is out of scope.** The core takes plain vectors `(t, r)` with optional `σ`. TimeSeriesDecompositions
plugs in through `ext/EpidemicRatesTimeSeriesDecompositionsExt.jl`, which also passes on that package's posterior
standard deviation of the rate.

Names are ASCII, and the paper's symbols go in docstrings:

| old name | new name |
|---|---|
| `r̂` | `growth_rate` (`rate` would clash with the exported `Distributions.rate`) |
| `R̂` | `logincidence` |
| `x̂` | `incidence` |
| (rate peak, Δ₁) | `rate_peak` |
| (incidence peak, T_zero) | `incidence_peak` (one name for one meaning) |

`legacy_*` and `sample_*` become `fit` on a `WaveModel`. The paper's model is `WaveModel(shape = 1)` with inflection-time
parametrisation and `IndependentPrior(; positive = LogNormal, wave_size = false)`.

## 3. Types (implemented in phase 1; see §12)

```julia
WaveParams{T<:Real}         # A_peak, A_trough, Δ::NTuple{4}, κ; keyword constructor from inflection times or Δ
WaveModel(; shape, times, amplitudes, prior, sampler, ndraws, nchains)   # FourPhase was folded in
  shape      :: FixedShape(κ) | DiscreteShape(κs) | ContinuousShape(lo, hi) (default; a number means FixedShape)
  times      :: Durations() | InflectionTimes() | Fractions()                     (AbstractTimeParametrisation)
  amplitudes :: Amplitudes() | Areas()                                      (AbstractAmplitudeParametrisation)
PastWave, CurrentWave   # (growth_rate_mean, t; growth_rate_std, growth_rate_bias, i) on the wave clock; T known vs censored at tlast
DefaultPrior, IndependentPrior   # AbstractWavePrior: marginals(prior, model, wave) → NamedTuple
                                 # fitted κ prior: rescaled Beta (continuous) or Categorical (discrete)
WavePosterior               # public: model, wave, retcode, stats, chain; draws read by post[:name]
```

**Shape profile.** With S(u) = sin(πu/2) and C(u) = 1 − cos(πu/2) = 1 − S(1 − u),
g_κ(u) = u + κ(1 + κ)/2 · (S − u) + κ(κ − 1)/2 · (C − u) on `KAPPA_RANGE` = [−1, 1], where it is monotone.
- κ = 1 is the paper's quarter sine (pinned to Eq. 2 by a test), κ = 0 is linear, and κ = −1 is the reflected
  sine C (pinned to the reflected Eq. 2 by a test).
- It is quadratic in κ and antisymmetric: g₋κ(u) = 1 − g_κ(1 − u) for every κ (pinned by a test).
- Phases I and III use g(u); phases II and IV use the reflection g(1 − u) (pinned by a test).

## 4. Parametrisation and priors

### 4.1 Prior coordinates per parametrisation

The prior lives in the coordinates of the chosen parametrisation (E1 compares them):
- **`Durations`:** Δ₁..Δ₄.
- **`InflectionTimes`:** T_peak, T_zero, T_trough, T.
- **`Fractions`:** Dirichlet fractions and T.
- **`Amplitudes`:** A_peak, A_trough.
- **`Areas`:** rise, fall.
- **Always:** ϵ, and κ unless it is fixed.

Complete and current waves use the same coordinates, so a prior fitted to past waves transfers unchanged.

Every parametrisation enforces its order and the data in the same way, in `inference/models.jl`:
- **Truncation.** Each coordinate is drawn from its marginal, truncated to the region allowed by the order of
  the inflections and the observed T.
- **Restoring the mass.** The truncated mass is added back, so the joint is the product prior restricted to
  that region.
- **The current wave's last coordinate.** This is Δ₄, or T. It is censored at T > tlast with a **non-centred**
  draw: u ~ U(0, 1) is mapped through the quantile function onto (L, ∞), and log S(L) is added.
  - This coordinate is prior-dominated, because the tail of the wave is unobserved.
  - A centred truncated draw pinned near a moving L diverged in 1 draw out of 2000, about 0.05%. The
    non-centred form gave 0 divergences in 32 000 draws.

### 4.2 Censoring

The map in §4.1 replaces both rev. 1's inverse-CDF map (wrong posterior) and the legacy parameter-dependent
truncation.

**In a Turing `@model`, the same result is:**

```julia
Δ₄ ~ truncated(D; lower = L)
@addlogprob! logccdf(D, L)
```

The second line restores the survival term. Validated against rejection sampling on a toy with a
parameter-dependent L: E[a] is −0.722 with the line, −0.713 exact, and −0.015 without it (the current code's
behaviour). In a Monte Carlo check, the exact mean of T_trough is 55.3, while the truncated-prior approaches give
51.0, which is just the prior. The kink in L at T_trough = t_last affects the gradient on a set of measure zero only.

### 4.3 Prior hand-off from past waves

| prior | status | what it does |
|---|---|---|
| `IndependentPrior` | first target | marginals on y fitted to pooled posterior draws |
| `HierarchicalPrior` | later (§8.3) | the principled one: joint partial pooling over waves |

A plug-in Gaussian-copula covariance fitted to 2–4 point estimates has rank ≤ 3 in about 8 dimensions. It is not
implemented without strong shrinkage (LKJ), and then only inside the hierarchical model.

## 5. Inference

**Core: one Turing `@model` per data type (`PastWave`, `CurrentWave`), with named variables.** This
replaces the "zoo" of the current code (TimeParam/DeltaParam × legacy/new × past/current):
- What varies between configurations is passed in as objects (shape, time parametrisation, prior), not as copies
  of the model.
- Each model reads like the paper:
  - `log_A ~ …`
  - durations `~ …`
  - `r ~ MvNormal(growth_rate.(t, Ref(θ)), …)`
- Fixed parameters use DynamicPPL's `fix` (for example, `fix(model, (; κ = 1.0))`) instead of `NaN` sentinels.
- The prior `logpdf` contract of §4.1 still holds, so priors stay interchangeable.

**Sampling.** Turing's `NUTS()` (AdvancedHMC underneath) with ForwardDiff, and `MCMCThreads` for several chains.
The model holds the sampler settings, as TSD's model holds its optimizer:
`WaveModel(shape; prior, sampler = NUTS(0.8), ndraws = 2000, nchains = 4)`.

**MAP.** `fit(model, data; method = MAP())`, through Turing's `maximum_a_posteriori`.

**Diagnostics.** `rhat(post)` and `ess(post)` extend MCMCDiagnosticTools per quantity; `post.retcode` comes from the
R-hat of the sampled coordinates and the divergence count in `post.stats`.

**No warm starts.** Turing's `initial_state` disables adaptation and reuses the previous log density, which would
silently sample yesterday's posterior. Cold fits take about 0.2 s.

**Revision bias and variance.** The likelihood uses r_t ~ Normal(ĝ(t;θ) + μ_rev(τ−t), ϵ² + σ_rev(τ−t)²). This
keeps the bias that `rte` estimated and rev. 1 dropped.

**API** (rev. 3). Each step's data is limited to vintage τ.

```julia
using EpidemicRates

## 1. Input: vintages from any smoother ##
v = Vintages(τs, ts, logxs, rs)              # ragged; vintage k ends at τs[k]; plain vectors
v = Vintages(τs, decomps)                    # ext: any TSD Decomposition (GaussianProcess, X11, STL)
s = v[τ]                                     # RateSeries(t, logx, r; σ_logx, σ_r) for one vintage
                                             #   σ_* are filled only by smoothers with a posterior (GP)

## 2. Revision ("real-time") error, smoother-agnostic ##
rev = fit(EmpiricalRevision(; horizon = 30, settle = 60), v; upto = τ)
                                             # bias and sd per lag s = 0..horizon, for log x and r;
                                             # "truth" = the vintage `settle` days later, so only pairs ≤ τ are used
bias(rev, :r, 0:30); std(rev, :logx, 0:30)
rev = fit(EmpiricalRevision(; combine = :smoother), v; upto = τ)   # add the smoother's own σ² when it has one (E3)

## 3. Waves at vintage τ ##
waves = segment(growth_rate_mean, t; growth_rate_std, logincidence_mean, logincidence_std,
                min_duration = 40)              # t optional; stds aligned to the end; or starts
waves.past; waves.current; waves.starts         # fields t, growth_rate_mean/_std/_bias, logincidence_mean/_std, i, start
w = CurrentWave(waves.current; growth_rate_std)            # replace the revision error afterwards

## 4. Shape and parameters ##
settings = (;
    shape      = ContinuousShape(),          # default; DiscreteShape(-1:0.5:1) summed out; 1.0 fixed
    times      = Durations(),                # E1: InflectionTimes(), Durations(), Fractions(), …
    amplitudes = Amplitudes(),               # E1: Areas() = log(x_peak/x₀), log(x_trough/x_peak)
)
θ = WaveParams(; A_peak = 0.045, A_trough = 0.043, T_peak = 21, T_zero = 39, T_trough = 54, T = 65, κ = 1.0)
growth_rate(θ, t); logincidence(θ, t); incidence(θ, t; anchor = (t_a, x_a))
rate_peak(θ); zerotime(θ); troughtime(θ); duration(θ)  # inflection times; zerotime = incidence peak time

## 5. Fitting ##
model = WaveModel(; settings...,
    prior    = DefaultPrior(),               # weakly informative; IndependentPrior / HierarchicalPrior later
    residual = WhiteResidual(),              # GPResidual(kernel) later (§8.1)
    fixed    = (;),                          # e.g. (; δ = 0.0) once the start shift exists (§8.2)
    sampler  = NUTS(0.8), ndraws = 2000, nchains = 4,
)
past  = fit.(model, waves.past)                         # broadcast: one WavePosterior per wave; T known
prior = fit(IndependentPrior(; positive = LogNormal), past)   # pooled draws → marginals; keeps per-wave draws
post  = fit(WaveModel(model; prior = prior), waves.current)   # copy with the prior replaced (cf. remake)
post  = fit(model, w; method = MAP())                   # point estimate via maximum_a_posteriori

post[:T_zero]                                # ndraws × nchains, as chn[:x] (FlexiChains/MCMCChains); vec pools
keys(post); size(post)                       # quantities incl. ϵ and κ; (ndraws, nchains)
median(post); mean(post); rand(post)         # NamedTuples over keys(post), ϵ included
WaveParams(median(post))                     # the wave of the medians (built from inflection times)
summarystats(post)                           # column table: mean, std, q5/q50/q95, ess, rhat (StatsBase)
rhat(post); ess(post)                        # per quantity (MCMCDiagnosticTools); NaN if constant
post.retcode; post.stats; post.chain         # public fields, as SciML's sol.retcode / sol.stats
shape_weights(post)                           # posterior probability of each κ of a DiscreteShape
turing_model(model, w)                        # the DynamicPPL model, for condition/fix/predict by hand

## 6. Forecast ##
fc = predict(post, -7:28;                    # StatsAPI.predict; starts at the earliest horizon if negative,
    logincidence_mean, logincidence_std,     # default the wave's (as SciML's solve(prob; u0)); drawn per draw
    nextwave  = prior)
                                             # default nextwave: fit prior refitted with the current wave; WaveParams; nothing
fc[:incidence]; fc[:growth_rate]; fc[:logincidence]   # draws × horizons; incidence = exp(log incidence)
quantile(fc, :incidence, (0.05, 0.5, 0.95))  # horizons × levels
incidence_peak(fc)                            # (time, value) draws: T_zero ahead, else / if higher the observed peak
fc.h; fc.t; fc.anchor; fc.nextwaves           # horizons, wave-clock times, start, the (start, θ) next waves

## 7. Evaluation and backtesting (drives E1–E5) ##
wis(fc, truth); coverage(fc, truth, 0.9)     # interval_score/wis/DEFAULT_SIG as in DelayDynamics
bt = backtest(model, v; τs, horizons = 1:14, revision = EmpiricalRevision(; horizon = 30))
                                             # the full real-time loop: revision, segmentation, past fits,
                                             # prior, current fit, forecast, scores — using vintages ≤ τ only
summary(bt)                                  # mean WIS per horizon, coverage before/after peak, peak errors

## 8. Plotting (RecipesBase) ##
plot(past[1]); plot(curr; intervals = [0.5, 0.9])   # data with growth_rate_std bands at those levels, Estimate; curr adds Forecast via predict's next waves
plot(curr; residual = false)                  # the four-phase wave r(t; θ) alone, without the residual f
# Estimate solid, Forecast dotted with bands and samples at 2/3 the opacity (observed vs projected, as in weather, climate and
# central-bank fan charts; dotted, which GR draws at linewidth 3 as short dashes, not :dash, whose long dashes
# the user found ugly; the bands have no edge, so their opacity alone marks them), both colour 1 (or
# `color`, which is taken off the inherited attributes so it colours the model only), data black (or `markercolor`; its bands take the dots' colour at half the model's
# opacity); with samples alone the label sits on an empty full-opacity series; medians at linewidth 3; a white residual's forecast
# is drawn at the data's step, since white noise has no meaning between observations
plot(fc); plot(fc, :growth_rate; intervals = (), samples = 50)   # intervals: coverage levels/true/() or 0/false (not `levels`: a Plots attribute); data: true (at intervals' levels)/levels/() or 0/false; samples: count/true/false
```

Exports are the functions and concrete types above. The abstract types `AbstractWavePrior`,
`AbstractTimeParametrisation`, `AbstractShapeSpec` and `AbstractResidual` are `@public`, not exported.
`growth_rate` replaces `rate`, which `Distributions` exports.

The vintage is explicit everywhere: segmentation, revision error and the rates all use data up to τ only. Rev. 1's
example used future vintages.

## 6. Forecasting

- `incidence(θ, t; anchor) = x_a · exp(R(t;θ) − R(t_a;θ))`, with R the closed-form antiderivative.
  - The anchor x_a is drawn per posterior draw from the trend posterior at t_a (the TSD extension).
  - The anchor's revision error in log x is modelled like that of r. EndemicWaves did this with `ϵ_smooth_x`.
- **Incidence peak.** With `WhiteResidual` the peak is at T_zero. There are three cases, ported from EndemicWaves'
  `forecast`:
  1. T_zero is still ahead: the peak is analytic, at T_zero.
  2. T_zero has passed: report the observed peak.
  3. The observed peak exceeds the forecast: keep the observed one.
- Beyond the current wave's T, the next wave is drawn explicitly from the prior. This replaces the silent `mod(t, T)`.
- Storage is draw × time, with `Statistics.quantile!` on columns. Memory is trivial (≈ 0.5 MB), so there is no
  special engineering.
- **Known limitation.** The white residual cannot be propagated into the future, so forecasts under `WhiteResidual`
  are over-confident by construction, as the paper's were. §8.1 addresses this.

## 7. File layout

```text
src/EpidemicRates.jl              # explicit `using X: a, b`; exports; @public
src/common.jl                # validation, show helpers
src/shape.jl                 # g_κ, growth_rate, logincidence, incidence, shape specs, amplitude coords
src/inference/wavemodel.jl   # AbstractWavePrior, WaveModel
src/params.jl                # WaveParams, accessors, show
src/transforms.jl            # z ↔ y bijections + log-Jacobians per data type
src/data/waves.jl            # PastWave, CurrentWave, Waves, segment
src/data/revision.jl         # EmpiricalRevision for log x and r (port of EndemicWaves.rte, with bias)
src/inference/priors.jl      # AbstractWavePrior, Default/Paper/IndependentPrior, fit(prior, posteriors)
src/inference/models.jl      # the two Turing @models (PastWave, CurrentWave)
src/inference/timeparams.jl  # AbstractTimeParametrisation: inflections(p, y) (E1)
src/inference/fit.jl         # turing_model, fit
src/inference/posterior.jl   # WavePosterior and its interface
src/forecast.jl              # WaveForecast, predict, peak statistics
src/wis.jl                   # copied from DelayDynamics/src/evaluation/wis.jl with attribution; same names
src/backtest.jl              # real-time loop over vintages ≤ τ; scores (E1–E5)
src/data/vintages.jl         # Vintages, RateSeries
src/plotting.jl              # RecipesBase recipes
ext/EpidemicRatesTimeSeriesDecompositionsExt.jl
test/{runtests, test_shape, test_transforms, test_inference, test_forecast, test_golden, test_quality}.jl
```

**Conventions** (from DelayDynamics' CONTRIBUTING.md):
- `.JuliaFormatter.toml` with `style = "sciml"`.
- Aqua and ExplicitImports in the tests.
- Comment density under 10%, and imperative docstrings.
- No type piracy.
- `ArgumentError`/`DomainError`, never `@assert`.

**Dependencies:**
- Dropped: Parameters, KernelDensity.
- Kept: Turing.
- Added:
  - StatsAPI, MCMCDiagnosticTools;
  - ForwardDiff, SciMLPublic, RecipesBase, PrecompileTools;
  - TimeSeriesDecompositions, as a weak dependency.

## 8. Extensions (roadmap only; no placeholder types until implemented)

1. **ĝ as a GP mean.** `r = ĝ(t;θ) + f + revision noise`, with f ~ GP(0, k_ψ), through AbstractGPs.
   - The overcounting argument holds: GP-smoothed daily rates are autocorrelated, so an iid likelihood overstates
     the information.
   - To make forecasts honest, `predict` must also propagate f beyond τ.
   - The lengthscale prior must stay below the phase durations, or f and (Δ, κ, A) are confounded (Kennedy–O'Hagan);
     ϵ then becomes a nugget.
   - It needs the full revision covariance from §8.4, not a diagonal.
   - The incidence peak is then no longer at T_zero, so it is computed numerically per draw.
   - A GP on log y with mean R(t;θ) fitted to the raw counts would replace the separate smoothing and revision steps.
     For long windows it needs TemporalGPs (O(n)).
2. **Relaxing the anchor r(t₀) = 0.** There are two forms.
   - **(a) Intercept, r(t₀) = r₀.** Phase I runs from r₀ to A_peak.
   - **(b) Start shift δ.** ĝ(t − t₀ − δ), with ĝ = 0 before the latent start, so the anchor stays at the
     latent start.
   - **For a small misplacement the two are nearly equivalent** (r₀ ≈ ĝ′(0)·δ). (b) keeps the shape's meaning and
     avoids the "has the wave started?" problem, because the data window stays fixed at the detected start.
   - **The prior is learnable from data.** Retrospectively r(t₀) = 0 by construction, because the final
     segmentation defines t₀. So past waves alone cannot inform δ. The vintages can: δ_τ = t₀^(τ) − t₀^(final),
     with the same wave re-segmented at each vintage τ, gives an empirical prior for δ as a function of wave age.
   - **The anchor bites only early**, when the first points are recent (large σ_rev) and the hard constraint
     dominates them.
   - In Turing this is one more variable, fixed to 0 by default (`fix(model, (; δ = 0.0))`), so no type is needed.
   - Identifiability against Δ₁ is checked by simulation-based calibration.
   - **E5:** real-time scores for the first 1–3 weeks of each wave, with and without δ.
3. **`HierarchicalPrior`:**
   - log A, log Δ and log ϵ per wave follow MvNormal(μ, Σ), with an LKJ prior on the correlations;
   - it is fitted jointly over past and current waves;
   - it propagates each past wave's posterior uncertainty;
   - it is the principled home for parameter correlations (a Gaussian copula in y).
4. **Revision error.**
   - The full covariance across lags s, from vintages.
   - A conformal calibration of the scale: the quantile of |r^(τ) − r^(τ+H) − μ|/σ̂ at each lag, divided by z_{1−α/2}.
     This gives an "equivalent sd".

### 8.6 GP residual: decisions (2026-11-23)

**Unified (supersedes the points below where they differ).** Both residuals are growth_rate_mean = r(t; θ) + f(t) + e,
f ~ GP(0, ϵ² k), e ~ N(growth_rate_bias, growth_rate_std²), with k white (`WhiteResidual`) or Matérn-5/2 at lengthscale l
(`GPResidual`). ϵ is sampled in both, with its prior learned from past waves; only l is fixed, estimated by type-II
ML (`fit(GPResidual(), posteriors)`). Sampling ϵ stays O(n²): D^(-1/2) K D^(-1/2) = QΛQᵀ is computed once per wave.
Forecasts and plots include f for both kernels by pathwise conditioning (a joint prior draw corrected by each
draw's data, no factorisation per draw); `predict(...; residual = false)` gives the four-phase mean alone. Sampling
l was tried and dropped: the factorisation per gradient step made a 27-day wave take minutes instead of 0.4 s.

- Model: rate_mean_i = r(t_i; θ) + f(t_i) + e_i, f ~ GP(0, ϵ² k_l) (Matérn-5/2), e_i ~ N(rate_bias_i, rate_std_i²).
- Names: ϵ is the residual amplitude in both models (white: iid sd; GP: marginal sd), l the lengthscale; the white
  model is the l → 0 limit. σ is not used, to keep it apart from `growth_rate_std`.
- No separate white-noise parameter in the GP model: the rates are smoothed, so all misfit is smooth (type-II ML
  sent it to ~1e-7). A fixed jitter keeps the Cholesky stable when `growth_rate_std` is 0.
- ψ = (ϵ, l) by type-II ML pooled over past waves, iterated once on the GP fits' residuals, then fixed; the
  covariance is factorised once per wave, so NUTS samples θ only. Prototype (scratchpad gp_proto.jl, 2022-10-01
  vintage): ϵ ≈ 0.0078, l ≈ 6.1 days; current fit 0.5 s (white 0.4 s), past[2] 1.7 s (0.7 s); 90% forecast bands
  covered the settled trend at 10-15/22/29 where the white model's did not.
- Keep l well below a phase duration (prior or bound) so f does not absorb the wave.
- Next: correlated real-time error (full smoother covariance, or revision correlation from vintages) instead of
  diag(growth_rate_std²), which overcounts correlated days.
- Implemented: `WaveModel(; residual = GPResidual(kernel; ϵ, l))`, `fit(GPResidual(), posteriors)` (type-II ML via
  Optim's Nelder-Mead at the posterior medians; refit and estimate again to refine), and `predict`/plots that
  condition the residual per draw (fixed matrices, so no fit per draw) and integrate it into the log incidence by
  the trapezoid rule on a grid of step min(1, l/4). The forecast peak of a trajectory is its highest point.
- Chains start at the most probable of 20 prior draws: Turing's uniform(-2, 2) start puts durations at days, and
  under the GP's peaked likelihood a poor start strands a chain (R-hat 2.4 on a test wave).
- With a GP residual the posterior of the trough has a long tail (the residual can hide it), which mixes more slowly:
  R-hat up to ~1.02 at 4 × 1000 draws on simulated waves. The rates must be smooth or carry their noise in
  `growth_rate_std`; white noise without `growth_rate_std` makes the GP interpolate it.
- On the data (2022-10-01): ψ refined to ϵ ≈ 0.0086, l ≈ 7.8 days; forecast peak 18 days after τ (90%: 7–34),
  against 24 (19–31) for the white model; the settled trend peaked about 14 days after τ.

### 8.6b Sampled lengthscale (2026-11-24)

`GPResidual(kernel)` without `l` samples ϵ and l, the likelihood from a Kalman filter on the state-space form of
Matérn-1/2, 3/2 and 5/2 (src/inference/statespace.jl; Joseph-form updates; exact transition via the nilpotent
F + λI). `GPResidual(kernel; l)` keeps the fixed-l path for any kernel. DefaultPrior: l ~ LogNormal(log(D/12), 0.5) (since 2026-11-26: the same spread as the other coordinates, a coefficient of variation);
IndependentPrior learns l like ϵ. Forecasts and plots draw the residual per draw by forward filtering, backward
sampling. Cost vs fixed l (4 × 1000 draws, COVID data): 1.4× (current, 27 days), 1.6× (past[2], 101 days). On the
COVID waves all fits converge (R-hat ≤ 1.008), l ≈ 9-10 days (90% ≈ 6-14), longer than the fixed-l ML estimate
(5-7). On simulated waves, a free l opens a second mode (l ≈ 9 with T_trough ≈ 57 vs l ≈ 6 with T_trough ≈ 50.6;
truth 6 and 54): 1-2 of 4 chains settle in it, R-hat 1.25-1.57; NUTS(0.9-0.95) removes divergences but not the
modes. Kept on trial; drop it if the backtest does not favour it.

### 8.6c Epidemiological names (2026-11-24)

Users are epidemiologists, who know incidence and the growth rate (the derivative of the log incidence), so each
quantity has one name used for the model function, the forecast key and the data: `growth_rate`, `logincidence`,
`incidence`; data `growth_rate_mean/_std/_bias`, `logincidence_mean/_std`. Not borrowed from
TimeSeriesDecompositions (`trend`), which may rename its fields. Julia style: no abbreviations (`incid`); `log`
prefixed without an underscore as in `logpdf`, `logdet`; words otherwise separated (`growth_rate`, not
`growthrate`); `rate` alone would clash with Distributions' export. The log transform is fixed (counts with zeros
replaced, e.g. by 0.5): `inverse` was removed and the incidence is `exp` of the log incidence. The log incidence is
data of the wave, given once to `segment` (or `CurrentWave`), so `predict(curr, h)` needs no data keywords; it
accepts them to override the wave's without refitting, as SciML's `solve(prob; u0, p)` overrides the problem's,
and `fc.wave` holds the wave forecast from, which plots draw behind the forecast. A growth-rate-only `predict`
(no level) was rejected: users want incidence, and `plot(curr)` shows the growth-rate forecast. `predict(post)`
without horizons gives the whole wave, past or current, at its own times from its first observation, as StatsAPI's
`predict(model)` gives in-sample predictions; posterior plots stay on the growth rate, the fitted quantity. A past
wave's override must be its own slice (`x[post.wave.i]`): only the current wave ends at the analysis date, so only
it clips a longer vector from the end.

### 8.6d Access by field, property or name (2026-11-24)

The rule: a name that is part of what an object is, for any model, is a field or property (`.`); a name the
model decides is indexed (`[:name]`), as in MCMCChains, whose names come from the user's model. So a
posterior's quantities, which depend on the model (a GP adds `l`; extensions would add more), are `post[:T_zero]`,
listed by `keys(post)` and by the printout's summary table; its fields are `model`, `wave`, `retcode`, `stats`,
`chain`, `wave_params` (the `WaveParams` of each draw, to broadcast model functions over) and `residual_params`
(`(; ϵ)` or `(; ϵ, l)` per draw). A forecast is always of `growth_rate`, `logincidence` and `incidence`, so these
are properties; `incidence` and `incidence_peak` are computed on access, so only what cannot be rebuilt is stored.
`mean`, `median` and `quantile` summarise either object into a NamedTuple by name. Rejected: `post.A_peak`
(names depend on the model), `growthrate`-style squashing, vectorised model functions (broadcast instead).

### 8.7 Open issues (2026-11-23)

- **`Areas` with `GPResidual` traps chains.** Over 5 seeds × 4 chains on a synthetic wave: InflectionTimes + Areas
  had 2 of 20 chains stuck at T_zero ≈ T (log density ~60 below the others) and 1401 divergences; Durations + Areas
  1 of 20 and 315. The white residual and `Amplitudes` with either residual had none. A_trough = fall/((Δ3 + Δ4) G)
  is a funnel as the end phases shrink, and the GP absorbs the misfit there. The starts are not the cause (none of
  200 candidates was near the trap); chains drift in during warmup. `retcode` flags it as `:Divergent`. To do:
  error on the combination until `Areas` is reparametrised (e.g. per-day log growth).
- **`decomp.rate.std` is not the real-time error.** On the COVID data it is ≈ 0.0064 almost everywhere (the GP
  smoother's posterior sd, correlated across days), comparable to or larger than ϵ. The likelihood then attributes
  most deviations to it: the white Estimate keeps a share ϵ²/(ϵ² + growth_rate_std²) ≈ 0.55, 0.15 and 0.02-0.11 of the
  deviation on past[1], past[2] and the current wave. Past waves are settled, so their real-time error should be
  ≈ 0. Until `EmpiricalRevision` exists, pass a full-length `growth_rate_std` that is small before the last few weeks (a
  short end-aligned vector fills the past with its first value).
- **The GP can absorb part of the wave.** With `plot(post; residual = false)`, COVID past[1]'s GP mean curve has a
  shallower, later trough (A_trough ≈ 0.043 vs ≈ 0.055 in the data): its third phase (~10 days) is close to
  l ≈ 7. If the backtest suffers, bound l, or put a prior on it, well below the phase durations.
- **GP fits mix more slowly** (the residual can hide the trough): one COVID past wave at R-hat 1.017 with 4 × 1000
  draws; more draws or NUTS(0.9) clear it.

## 9. Migration plan and tests

0. **Freeze golden outputs before any rewrite:**
   - the legacy/EndemicWaves posterior medians and 90% CIs for COVID waves 1–4 (Table 1);
   - the 14-day WIS for waves 3–4 (Fig. 6C), into `test/data/`.
1. **Shape, params and transforms:**
   - closed forms against QuadGK;
   - κ = 1 against the paper's shapes;
   - the reflection rule;
   - z ↔ y round trips;
   - ForwardDiff against finite-difference gradients.
2. **`PastWave` fit with `DefaultPrior`:**
   - a regression test against the legacy posterior under an identical prior;
   - ≥ 4 chains, with R-hat and divergence counts.
3. **`CurrentWave` with the censoring map:** simulation-based calibration, and comparison with rejection sampling.
4. **Priors:** `IndependentPrior`; compare with the frozen Table 1/Fig. 6 as a sanity check.
5. **Data layer:**
   - port `segment` from EndemicWaves `get_waves`, including the fractional start offset `n0`, the minimum-separation
     filter and user-supplied minima;
   - `EmpiricalRevision`;
   - the TSD extension.
6. **Forecasting, WIS and plotting.**
   - Measure real-time coverage on synthetic data.
   - The joint (x, r) likelihood from EndemicWaves is dropped on purpose: x and r are deterministically linked, so
     using both double-counts the data.
7. **Delete** `legacy.jl`, `mcmc.jl`, `models.jl`, `proc.jl`, `kde.jl` and `stats.jl`, then measure time-to-first-result.
8. **Later:** the §8 extensions.

### Real-time test data

`growth-rate_old/output/smoothing/covid/gp_bw-100.jld2` (key `"decomp"`; `gp_bw-50.jld2` is the paper notebooks' variant).
- **Format.** A plain NamedTuple `(τ, t, y, x, x̃, ϵ, r)`. It loads with JLD2 + Dates only, with no old packages.
- **Vintages.** 714 daily vintages τ = 2022-02-15 … 2024-01-29, contiguous, each ending at τ. Each holds its full
  history back to 2020-03-01.
- **Content.** The decomposition is multiplicative (`x·x̃·ϵ ≈ y` within 1.4%), and `r = d log x/dt` (correlation 1.0
  with the centred difference of log x).
- **No per-point posterior sd** is stored, so σ_rev must come from `EmpiricalRevision`, as in the paper.

Uses:
- **API.** `fit(EmpiricalRevision(...), vintages)` and `segment` accept these ragged `(τ, t, x, r)` vectors directly,
  without the TSD extension.
- **Fixture.** The tests cannot read a file outside the repo, so step 0 extracts a compact fixture into `test/data/`:
  - the revision triangle `r^(τ)_{τ−s}` for s ≤ 30;
  - the last vintage's `(t, x, r)`;
  - the vintages spanning waves 3–4.
- **Stress test.** The data run past the study period, into the 2023 waves where the paper reports that the
  regularity breaks down.

### Experiments (run on the real-time data, before the API is frozen)

The scoring rule for all three is the same as the use: leave-future-out real-time forecasts over the vintages,
scored by 14-day WIS, 50%/90% coverage and peak-timing error. Fits to past waves alone (LOO) are secondary.

- **E1, time parametrisation.**
  - Candidates:
    - inflection times (paper);
    - durations Δ₁..₄;
    - fractions of T, plus T;
    - inflection times up to T_trough, plus Δ₄.
  - They describe the same curves. They differ in which coordinates the prior treats as independent and stable
    across waves.
  - Also report the across-wave CV and correlations of the retrospective estimates in each system. The vintages
    reach Jan 2024, giving more waves than the paper's 4.
- **E2, phase shape.**
  - Candidates:
    - discrete {−1, 0, 1}, marginalised;
    - continuous κ ∈ [0, 1];
    - κ = 1 fixed.
  - Run separately for COVID and flu.
- **E3, revision error.**
  - Candidates:
    - empirical σ_rev(s) from the vintages;
    - TSD's own posterior sd of the rate, `decomp.rate`;
    - the two combined.
  - Compare their calibration of r^(τ) against later vintages.

**E2 pre-check** (`scratchpad/cmp/kappa.jl`; synthetic waves, 4 chains, 0–1 divergences in every case):
- **κ estimates are pulled inward.** A free κ ~ U(0, 1) on the logit scale is pulled toward the middle at the
  boundaries (truth 1 → median 0.88 or 0.63; truth 0 → 0.02 or 0.07). It is also pulled at the interior value
  (truth 0.5 → 0.39 or 0.21).
- **The cause is weak identification, not the boundary.** κ trades off against A_peak, so the pull happens at the
  interior value too.
- **T_zero and A_peak are unbiased** under a free κ and under the summed-out grid {0, ¼, ½, ¾, 1}.
- **Fixing κ = 1 when it is false biases A_peak** (0.036–0.040 against a truth of 0.045). A wrong fixed shape is the
  real risk; a free shape is not.
- **Smooth family across linear:** the quadratic interpolation of C, u and S above. It replaces the |κ| blend,
  which has a kink at linear, and the first version, g_κ = u + κ(S − u), which is linear in κ but not
  antisymmetric: its κ = −1 is 2u − S, not C. It was rev. 3 and was replaced after review by the user.
- **Circular κ = sin φ** (the cycle convex → linear → concave → linear, sampled as κ = v₂/‖v‖ with v ~ N(0, I₂);
  `scratchpad/cmp/circle.jl`) gives the same posterior up to its implied prior.
  - That prior is arcsine on κ: more weight on the rounded ends, less on linear.
  - κ moves slightly toward the ends: truth 1 → median 0.92 vs 0.89 on an interval; 0.70 vs 0.62 at high noise.
  - A_peak is unchanged.
  - It is not usable as is: 42–1052 divergences out of 6000 draws in 6 synthetic cases (the interval had 0–20).
    The likely causes are the double cover (φ and π − φ give the same κ), the turning points of sin, and the
    funnel at v → 0.
  - Rejected. A Beta(½, ½)-type prior on the interval gives the same prior effect if it is wanted.
- **Recommended default:** the summed-out grid. It has no boundary geometry and gives the posterior weight of each
  shape. A continuous κ is the fallback.

**E1 candidate: area coordinates.** These are a parametrisation, still fitted to r only:
- log(x_peak/x₀) = R(T_zero);
- log(x_trough/x_peak) = R(T) − R(T_zero), replacing A_peak and A_trough.

The prior then constrains the implied incidence directly. Integrating r alone produced unrealistic peaks because
independent priors on amplitudes and durations allow implausible areas. EndemicWaves' `AreaParam` had this idea.

**E4, level dependence.** Is the wave shape regime conditional on the starting level log x(t₀)? The 2023 COVID
waves started low and broke the regularity.
- Check the across-wave correlation of the retrospective estimates with log x₀.
- Test it as a covariate of the prior: μ(log x₀) = μ₀ + B·log x₀, shrunk inside `HierarchicalPrior`.
- Flu, with about 13 seasons, is the dataset with enough waves to learn B.
- This learns the (x, r) link from data while fitting r only. The joint latent model (§8.1) remains the long-term route.

To make these one-line swaps, the time parametrisation is a type (`AbstractTimeParametrisation`, with an `inflections(p, y)`
method), so it no longer needs a copy of the model.

## 10. Decisions

- **Settled:** the paper's numbers need not be reproduced exactly. `PaperPrior` is dropped, and the frozen legacy
  outputs (step 0) become a sanity comparison, not a test.
- **Settled:** Turing (see §0 measurements).
- **Open, until E1/E2 report:** the time parametrisation and the shape family.

## 11. Rev-1 mistakes corrected by review (do not reintroduce)

- **Inverse-CDF censoring map.** It omitted the survival factor, so the posterior was wrong.
- **Two different z-spaces** for complete and current waves, so the prior did not transfer between them.
- **Turing warm starts.** `initial_state` silently samples the previous posterior.
- **The claim that inflection medians need z-space.** Element-wise medians of ordered variables are always ordered.
- **SineBlend on [−1, 1].** It has a kink at κ = 0, and its link degenerates at the paper's boundary value κ = 1.
- **"Laplace()", `InferenceAlgorithm`, `sample(…, MAP())`.** None of these exist in Turing 0.49.
- **The "2000×" headline.** It included compilation and compared different priors.
- **A future-vintage leak in the API example.**

## 12. Implementation status

**Phase 1 (2026-11-23).** Shape, parameters, the three time parametrisations, the two amplitude
parametrisations, the shape grid / fixed / continuous κ, complete and current waves, `DefaultPrior`,
`IndependentPrior` (fitted to pooled past-wave draws), the Turing models, `fit`, and `WavePosterior`
(indexing, `shape_weights`, `median`; later `mean`, `rand`, `rhat`, `ess`, `summarystats`, `retcode`).

**Tests.** 446 tests pass on Julia 1.13 and 1.10. They cover:
- Eq. 2 at κ = 1;
- the closed-form integral against QuadGK;
- the reflection rule and monotonicity;
- ForwardDiff against finite differences;
- censoring against rejection sampling, and conditioning on an observed T against importance sampling, for every
  parametrisation;
- recovery of a synthetic wave;
- the prior hand-off to an current wave;
- Aqua and ExplicitImports.

**Bugs the tests found and fixed:**
- **NaN gradients from `logccdf(d, 0)`** at a zero censoring bound.
- **Truncation intervals inverted by rounding.**
- **Divergences of the centred censored draw.**
- **ForwardDiff through `invlogccdf`.** StatsFuns implements it for Float64 only, so the code uses `quantile`.

**Phase 2 (2026-11-24/25, branch `refactor/v2`).** `segment`, the GP residual (fixed and sampled l),
`predict` and `WaveForecast` (forecast and hindcast, with the log incidence on the wave), the plot recipes,
epidemiological names, the access rule, and the test groups (Core, Statistical, Quality). 998 tests pass with
`GROUP=All` on 1.13; `Core` passes on 1.10. The legacy files are deleted.

**Next:** see `notes/roadmap.md`, which lists what was discussed and is not implemented.
