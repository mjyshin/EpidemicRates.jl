# EpidemicRates.jl

Real-time forecasting of epidemic waves from their growth rates, generalising the wave-geometry model of [Shin, Paireau and Cauchemez (2026)](https://doi.org/10.1016/j.epidem.2026.100908).

The growth rate $r(t) = \frac{\text d\log x(t)}{\text dt}$ of a wave is modelled in six phases: **(I)** a ramp from zero to epidemic onset, the cosine-like four phases of the paper (**(II)** rise to peak, **(III)** fall to zero (corresponding to the incidence peak), **(IV)** fall to the trough, **(V)** return to pre-epidemic) and **(VI)** a ramp back to zero:

$$
\begin{aligned}
    r(t) &= A_\text{onset} \, \tfrac{t}{T_\text{onset}} \, \mathbf{1}(0 \leq t < T_\text{onset}) \\
    &\quad + \left[A_\text{onset} + (A_\text{peak} - A_\text{onset}) \, h_{s_1}\!\left(\tfrac{t - T_\text{onset}}{T_\text{peak} - T_\text{onset}}\right)\right] \mathbf{1}(T_\text{onset} \leq t < T_\text{peak}) \\
    &\quad + A_\text{peak} \, h_{s_2}\!\left(\tfrac{T_\text{zero} - t}{T_\text{zero} - T_\text{peak}}\right) \mathbf{1}(T_\text{peak} \leq t < T_\text{zero}) \\
    &\quad - A_\text{trough} \, h_{s_3}\!\left(\tfrac{t - T_\text{zero}}{T_\text{trough} - T_\text{zero}}\right) \mathbf{1}(T_\text{zero} \leq t < T_\text{trough}) \\
    &\quad - \left[A_\text{end} + (A_\text{trough} - A_\text{end}) \, h_{s_4}\!\left(\tfrac{T_\text{end} - t}{T_\text{end} - T_\text{trough}}\right)\right] \mathbf{1}(T_\text{trough} \leq t < T_\text{end}) \\
    &\quad - A_\text{end} \, \tfrac{T - t}{T - T_\text{end}} \, \mathbf{1}(T_\text{end} \leq t \leq T),
\end{aligned}
$$

where $h_{s_i} : [0, 1] \to [0, 1]$ are monotonically increasing S-curves designed to give $r(t)$ a continuous derivative in $[0, T]$, with slope parameters $s_i$ setting the steepness of each phase. One more slope parameter $s_\text{zero}$ sets how sharply the rate passes through zero (between phases **(III)** and **(IV)**). For identifiability, phases **(I)** and **(VI)** (the 'padding') are incentivised to be small and short.



Options:
- `padding`: **`LinearPadding()` (default)**, `CurvedPadding()`, `ConstantPadding()`, `ZeroPadding()` or `NoPadding()` (the four phases of the paper).
- `shape`: **`SmoothShape()` (default)**, or `ContinuousShape()` for the paper's sine-based profile with a curvature per phase.
- `residual`: **`GPResidual()` (default)** or `WhiteResidual()`.

The waves are fitted with [Turing.jl](https://turinglang.org), the prior of the current wave is learned from the past waves, and the forecast integrates $r(t)$ into the incidence. The growth rates and log incidence can come from [TimeSeriesDecompositions.jl](https://github.com/mjyshin/TimeSeriesDecompositions.jl), as below, or any other estimate with uncertainty.

## Installation

```julia-repl
pkg> add EpidemicRates
```

## Usage

```julia
using EpidemicRates, TimeSeriesDecompositions
using Distributions, Random, Plots

# Daily cases of five waves with a weekly reporting pattern, observed up to day 460.
Random.seed!(1)
shapes = [WaveParams(; A_peak = a, A_trough = 0.8a, T_peak = 0.3T, T_zero = 0.55T, T_trough = 0.8T, T)
          for (a, T) in ((0.08, 100), (0.06, 120), (0.09, 90), (0.07, 110), (0.08, 100))]
starts = cumsum([0; duration.(shapes)[1:(end - 1)]])
r(t) = sum(growth_rate(θ, t - s) for (θ, s) in zip(shapes, starts))
logx = log(20) .+ cumsum(r.(0:519))    # the true log incidence
t = 0:460
y = rand.(Poisson.(exp.(logx[t .+ 1]) .* (1 .+ 0.3sinpi.(2t / 7))))

# Growth rate and log incidence with their uncertainty, cut into waves.
decomp = fit(GaussianProcess(), log.(y .+ 0.5), t; period = 7)
waves = segment(decomp.rate.mean, t; growth_rate_std = decomp.rate.std,
    logincidence_mean = decomp.trend.mean, logincidence_std = decomp.trend.std)

# Learn the prior from the past waves, then fit the current wave and forecast it 60 days ahead.
model = WaveModel()
prior = fit(IndependentPrior(), fit.(model, waves.past))
post = fit(WaveModel(model; prior), waves.current)
fc = predict(post, 60)

w = waves.current
after = ceil(Int, w.start + w.tlast):519
p = plot(fc, :incidence)
plot!(p, after .- w.start, exp.(logx[after .+ 1]); label = "Truth", color = :black, linewidth = 1)
display(plot(plot(post), p; size = (1000, 380)))    # needs Plots.jl
```

![Growth rate and incidence forecast of the current wave](docs/src/assets/example.svg)

The left panel is the current wave's growth rate: the data with their uncertainty, the fitted wave (Estimate) and its continuation (Forecast), with 50% and 90% intervals. The right panel is the incidence forecast, against the true incidence after the last observation.

## License

[MIT](LICENSE)
