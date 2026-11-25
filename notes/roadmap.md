# EpiRates.jl: what is left (handover, 2026-11-25)

The first refactor (branch `refactor/v2`) is finished. This file lists what was discussed and not implemented, so
that the next piece of work starts from it. `notes/design.md` holds the reasoning behind every item; section
numbers below refer to it. Read §8.6c (names) and §8.6d (access rule) before adding public API.

## Conventions to keep

- **Precedent.** Every API choice follows SciML, Turing, JuliaGPs, MLJ or StatsAPI, and its comment or note
  cites which.
- **Names** suit epidemiologists: `growth_rate`, `logincidence`, `incidence`. Multi-word functions use
  snake_case. Data keywords are `<quantity>_mean`, `<quantity>_std` and `<quantity>_bias`.
- **Arguments.** The rates come first and the times second, with the times optional (`segment(r, t)`).
- **Access rule (§8.6d).**
  - Fields and properties hold what every object of the type has: `post.wave_params`, `fc.incidence`.
  - Indexing holds what the model decides: `post[:A_peak]`, `post[:l]`.
  - A future model where the rate depends on the incidence adds names to indexing, not fields.
- **Plots.**
  - The quantity is positional: `plot(fc, :growth_rate)`.
  - Interval levels go in `intervals`. Check every new keyword against Plots' attributes (`levels` is
    reserved).
  - The Estimate is solid and the Forecast dotted, with bands and samples at 2/3 opacity, in one colour.
    `color` colours the model, and `markercolor` colours the data dots and their bands.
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

## Known issues

- **`Areas` with `GPResidual` traps chains (§8.7).** At minimum, throw an error on the combination until
  `Areas` is reparametrised (e.g. per-day log growth). Nothing guards it yet.
- **The GP can absorb part of the wave (§8.7).** If the backtest suffers, bound l or give it a prior well
  below the phase durations.
- **GP fits mix more slowly (§8.7).** NUTS(0.9) or more draws fix it.

## Not implemented

- **MAP:** `fit(model, wave; method = MAP())` through Turing's `maximum_a_posteriori` (§5).
- **TimeSeriesDecompositions package extension:** `segment` straight from a decomposition (§9 step 5).
- **Tables.jl input for `segment`:** `segment(df; min_duration = 40)`, with columns named like the
  keywords, as MLJ and GLM take data. It sits alongside the vector method.
- **Packaging.**
  - The README has 3 lines, and `docs/` has an environment but no `make.jl` or pages.
  - PrecompileTools workloads, then measure the time to first result (§9 step 7).
- **The §8 extensions.**
  - ĝ as a GP mean on log incidence, fitted to counts.
  - Relaxing the anchor r(t₀) = 0 with a start shift δ.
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
  in each repo's `notes/plot_api_update.md` (untracked).
- The three open Dependabot PRs (#1–#3) bump GitHub Actions versions. They are unreviewed.
