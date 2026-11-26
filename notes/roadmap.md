# EpidemicRates.jl: what is left (handover, 2026-11-25, updated 2026-11-26)

The first refactor (branch `refactor/v2`) is finished. This file lists what was discussed and not implemented, so
that the next piece of work starts from it. `notes/design.md` holds the reasoning behind every item; section
numbers below refer to it. Read §8.6c (names) and §8.6d (access rule) before adding public API.

## Conventions to keep

- **Precedent.** Every API choice follows SciML, Turing, JuliaGPs, MLJ or StatsAPI, and its comment or note
  cites which.
- **Names** suit epidemiologists: `growth_rate`, `logincidence`, `incidence`. Multi-word functions use
  snake_case. Data keywords are `<quantity>_mean`, `<quantity>_std` and `<quantity>_bias`.
  - Model parameters take equation-friendly symbols in the existing pattern: `A_*`, `T_*`, `Δ*`, `κ`, `ϵ`,
    `l`, and `T_onset` for a future onset. Derived or observed quantities take words: `wave_size`, `rise`,
    `fall`, `cumulative_incidence`. No bare letters such as `W`.
- **Arguments.** The rates come first and the times second, with the times optional (`segment(r, t)`).
- **Access rule (§8.6d).**
  - Fields and properties hold what every object of the type has: `post.wave_params`, `fc.incidence`.
  - Indexing holds what the model decides: `post[:A_peak]`, `post[:l]`.
  - A future model where the rate depends on the incidence adds names to indexing, not fields.
- **Plots.**
  - The quantity is positional: `plot(fc, :growth_rate)`.
  - Interval levels go in `intervals`. Check every new keyword against Plots' attributes (`levels` is
    reserved).
  - The Estimate is solid and the Forecast dotted, with its bands, samples and median at 2/3 opacity, in one
    colour. `color` colours the model, and `markercolor` colours the data dots and their bands.
  - Every legend entry is opaque: a faded median, or samples alone, put their entry on an empty series of
    full opacity.
  - A user's `label` makes one legend entry per call: on the Forecast's median if there is one, or else the
    Estimate's, or else the samples, or else the data. Without it, the entries are "Data", "Estimate" and
    "Forecast".
- **Tests and CI.**
  - Tests run in groups: `GROUP=Core` (the default, about 1.5 min), `Statistical`, `Quality` and `All`.
    New tests that only need a posterior reuse the fixtures in `test/setup.jl`.
  - Before committing, run `GROUP=All` on Julia 1.13 and `Core` on 1.10. The 1.10 run uses a copy of the
    project without the Manifest.
  - Do not run GitHub CI. Put `[skip ci]` in every commit message.

## Needed before the open model choices can be settled

1. **Backtest and WIS (§7, Experiments E1–E5).**
   - `backtest` over vintages, and the 14-day WIS against the paper's Fig. 6C.
   - Most open questions below are decided by this, so it comes first.
2. **Real-time (revision) error (§1–2, §8.4, §8.7).**
   - Build `Vintages`, `RateSeries` and `EmpiricalRevision` (with bias), ported from EndemicWaves `rte`.
   - Today the user passes `growth_rate_std` by hand, and `decomp.rate.std` from the smoother is not the
     real-time error: it is about 0.0064 everywhere and takes most of the deviation away from ϵ.
   - The data are in `growth-rate_old/output/smoothing/covid/gp_bw-100.jld2` (§9, "Real-time test data").
   - Step 0 of §9 still applies: extract a compact fixture into `test/data/`. That directory does not exist yet.
3. **Open model choices that wait on the backtest.**
   - **Sampled lengthscale (`GPResidual()` without `l`, §8.6b).** It is on trial.
     - Measured cost against a fixed l: 1.4–1.6× per fit. In the user's notebook study
       (`growth-rate/src/epirates.ipynb`), the whole GP pipeline took a little over 2× the fixed-l one.
     - On simulated waves it opens a second mode (R-hat 1.25–1.57).
     - Drop it if the backtest does not favour it.
   - **The time parametrisation and the shape family (§10).** Both are open.

## Added after the refactor (2026-11-25 and 26)

- **Wave size.** `PastWave` has a `wave_size` field: the cumulative incidence over the wave, the observable
  proxy for the attack rate. `segment` measures it from `logincidence_mean` over the whole series. The new
  public `cumulative_incidence(θ, t; anchor)` is the model's version of it.
  - The only epidemiological assumption so far: a wave that starts low must grow for longer to reach a
    plausible size. No final-size relation or generation interval is used, and none should be.
  - `fit(IndependentPrior(), posts)` fits a `wave_size` marginal to the past waves' observed sizes. A
    `CurrentWave` with `logincidence_mean` gets the factor logpdf(size) + log(size) (the density of the log
    size, without the Jacobian's pull to small waves). Its starting log incidence is sampled from the
    trend's uncertainty. Past waves and `DefaultPrior` are untouched.
  - `IndependentPrior(; wave_size = false)` gives the model without it, as in the paper. The
    default `true` is provisional, to be settled with the other defaults once the package is otherwise ready.
  - Evidence, from the French ER series with a smoother refitted at each analysis date:
    - Across waves 1–6, log size has an sd of 0.34 against 0.83 for the log start level, and they are
      uncorrelated.
    - Four weeks into the low-start waves 5 and 6, the factor moves the forecast peak day from 51 to 76
      (actual 80) and from 58 to 76 (actual 75). Wave 6's peak value goes from 207 to 557 (actual 562).
    - Wave 5's peak value overshoots by about 60%.
  - With a GP residual, the past waves' model sizes run about 5% below the data's (20% on wave 6). If the
    backtest shows a bias, fit the marginal on posterior draws of `cumulative_incidence(θ, T)` instead.
- **`segment(…; min_prominence)`.** Drops starts whose log-incidence minimum is shallower than this on
  either side, by Peaks.jl's `peakproms` (a new dependency). The default 0 keeps every start.
  - `log(1.25)` recovers the seven waves of the ER series, where no `min_duration` can: the spurious dips
    are at most 1.07-fold, and the real starts at least 1.57-fold.
  - Both ends of the series bound the rise. At the right end this is the real-time behaviour wanted: a
    start counts once the incidence has risen by the threshold. At the left end it can drop the first start.
- **`predict(curr, h)` with a number** forecasts the horizons `0:h`, so the forecast starts on the data. R's
  `forecast(fit, h)` takes `1:h`, as the docstring says.
- **`IndependentPrior(; positive = LogNormal, wave_size = true)`.** `positive` replaced the positional family,
  which read as if every marginal were log-normal. It is the family of the positive coordinates only. The
  fractions keep their Dirichlet, a continuous κ its rescaled Beta, and a discrete κ its Categorical.
- **`DefaultPrior`'s `spread` is a coefficient of variation** (sd over mean, so `spread = 0.1` is an sd of a
  tenth of the mean). It applies to every positive coordinate, a sampled lengthscale included, which had a
  fixed log-scale sd of 0.5. The default `spread = 1` is a log-scale sd of 0.83.

## Known issues

- **Real-time checks need a smoother refitted at each analysis date.** The final smoothed series cut at
  the analysis date leaks the future and understates the rates' error (sd 0.006 against 0.014 in real
  time). Cut that way, wave 7 at day 49 was forecast to end at day 50 (49–53). In real time, it is 67
  (53–112), and the true end is after day 84.
- **A decline that pauses and resumes cannot be represented** by the four-phase shape. Inside such a pause,
  the rates look like the end of the wave. The GP residual is the defence. The Christmas pause of 2023 may
  be a holiday effect: see TimeSeriesDecompositions' `notes/yearly_seasonal.md`.
- **Isolated divergences.** Across 48 real-time white-noise fits of waves 5–7 (2026-11-26), two had a single
  divergent transition each, 2 in 192,000, with no consistent location and every R-hat ≤ 1.007. `retcode`
  is `:Divergent` after one divergence, as Stan warns on any. `NUTS(0.9)` is the usual remedy if needed.
- **`Areas` with `GPResidual` traps chains (§8.7).** At minimum, throw an error on the combination until
  `Areas` is reparametrised (e.g. per-day log growth). Nothing guards it yet.
- **The GP can absorb part of the wave (§8.7).** If the backtest suffers, bound l or give it a prior well
  below the phase durations. The bound that matters is the shortest sampled phase, not T: under the
  priors, P(l > T) is about 10⁻⁷. Truncate at a fraction of the shortest phase, with its normalising term
  added back, as the timing priors do.
- **GP fits mix more slowly (§8.7).** NUTS(0.9) or more draws fix it.

## Not implemented

- **Defaults to settle once the package is otherwise ready:** `wave_size = true`, `min_prominence = 0`, and
  the sampled lengthscale and time parametrisation above.
- **The wave size beyond the current wave.** The waves `predict` draws after the current one come from the
  marginals without the size factor.
- **`post[:wave_size]`** as a posterior quantity next to `:rise` and `:fall`, from each draw and the wave's
  starting log incidence.
- **The rename from EpiRates to EpidemicRates (2026-11-26) is done inside the repository:** the project name,
  the module and `src/EpidemicRates.jl`, docstrings, tests and notes. The `Epi*` prefix is an R habit, and
  Julia's naming guidelines ask for no abbreviations and clarity over brevity. The UUID stays, since the
  package is unregistered. Outside it, still to do:
  - rename the GitHub repository to `EpidemicRates.jl` (GitHub redirects the old URL), and update `origin`;
  - move `~/.julia/dev/EpiRates` to `~/.julia/dev/EpidemicRates`;
  - in the `growth-rate` project, the `[deps]` and `[sources]` entries and `using EpiRates` in its notebooks.

- **MAP:** `fit(model, wave; method = MAP())` through Turing's `maximum_a_posteriori` (§5).
- **TimeSeriesDecompositions package extension:** `segment` straight from a decomposition (§9 step 5).
- **Tables.jl input for `segment`:** `segment(df; min_duration = 40)`, with columns named like the
  keywords, as MLJ and GLM take data. It sits alongside the vector method.
- **Packaging.**
  - The README has 3 lines, and `docs/` has an environment but no `make.jl` or pages.
  - PrecompileTools workloads, then measure the time to first result (§9 step 7).
- **The §8 extensions.**
  - ĝ as a GP mean on log incidence, fitted to counts.
  - Relaxing the anchor r(t₀) = 0 with an onset time `T_onset` on the wave clock (t = 0 at the detected
    start), replacing δ: r(t) = g(t − T_onset; θ), zero before, with T_onset < T_peak < T_zero < T_trough < T
    all on the detected start's clock, so Δ₁ = T_peak − T_onset and `duration(θ) = T − T_onset`. Today's
    model is T_onset = 0. Deferred until vintages give it a prior and E5 shows a need.
  - `HierarchicalPrior`.
  - The full revision covariance, with conformal calibration.
- **Plotting.**
  - Separate toggles for the Estimate and the Forecast. These were offered, not requested.
  - Held-out data plotted against a forecast, for backtest figures.

## Considered and rejected (do not redo without new evidence)

- **Float32.** The arrays are tiny (30–100 points), so it gives no speed-up, and the accuracy loss hurts NUTS
  and the Kalman filter.
- **Vector methods `growth_rate(θ, ts)`.** Broadcasting, `growth_rate.(θ, ts)`, is the idiom (as with
  `pdf.(d, xs)`). `WaveParams` broadcasts as a scalar.
- **Storing the incidence on forecasts.** `fc.incidence` is computed from `fc.logincidence` on access.
- **A `target` or `var` keyword for the plotted quantity.** It is positional (see the conventions above).
- **Speed.** Turing with named variables stays, and chains run in parallel when Julia has threads. Start
  Julia with `-t 4`.

## Elsewhere

- DelayDynamics and TimeSeriesDecompositions should adopt the plot API above. The changes are written up
  in each repo's `notes/plot_api_update.md` (untracked). The `label` rule, the faded Forecast median and
  the opaque legend entries came later, and are not in those notes yet.
- TimeSeriesDecompositions' `notes/yearly_seasonal.md` (untracked) proposes a yearly seasonal (period
  365.25, not leap days removed, which breaks the weekly component) or a holiday regressor, with an
  experiment to choose between them.
- The three open Dependabot PRs (#1–#3) bump GitHub Actions versions. They are unreviewed.
