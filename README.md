# EpidemicRates.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mjyshin.github.io/EpidemicRates.jl/dev/)
[![CI](https://github.com/mjyshin/EpidemicRates.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/EpidemicRates.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/mjyshin/EpidemicRates.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/mjyshin/EpidemicRates.jl)

> [!WARNING]
> This package is experimental: the model, priors, defaults and API may change between releases.

Real-time forecasting of epidemic waves from their growth rates, generalising the wave-geometry model of [Shin, Paireau and Cauchemez (2026)](https://doi.org/10.1016/j.epidem.2026.100908).

The growth rate $r(t) = \frac{\text d\log x(t)}{\text dt}$ of a smoothed incidence wave $x(t)$ is modelled in six phases: **(I)** a ramp from zero to epidemic onset, the four phases of the paper's cosine-like model—**(II)** rise to peak, **(III)** fall to zero (corresponding to the incidence peak), **(IV)** fall to the trough, **(V)** return to a pre-epidemic level—and **(VI)** a ramp back to zero:

$$
\begin{aligned}
    r(t) &= A_\text{onset} \frac{t}{T_\text{onset}} \mathbb I(0 \leq t < T_\text{onset}) \\
    &\quad + \left(A_\text{onset} + (A_\text{peak} - A_\text{onset}) h_{s_\text{onset}^+}\left(\frac{t - T_\text{onset}}{T_\text{peak} - T_\text{onset}}\right)\right) \mathbb I(T_\text{onset} \leq t < T_\text{peak}) \\
    &\quad + A_\text{peak} h_{s_\text{zero}^-}\left(\frac{T_\text{zero} - t}{T_\text{zero} - T_\text{peak}}\right) \mathbb I(T_\text{peak} \leq t < T_\text{zero}) \\
    &\quad - A_\text{trough} h_{s_\text{zero}^+}\left(\frac{t - T_\text{zero}}{T_\text{trough} - T_\text{zero}}\right) \mathbb I(T_\text{zero} \leq t < T_\text{trough}) \\
    &\quad - \left(A_\text{end} + (A_\text{trough} - A_\text{end}) h_{s_\text{end}^-}\left(\frac{T_\text{end} - t}{T_\text{end} - T_\text{trough}}\right)\right) \mathbb I(T_\text{trough} \leq t < T_\text{end}) \\
    &\quad - A_\text{end} \frac{T - t}{T - T_\text{end}} \mathbb I(T_\text{end} \leq t \leq T),
\end{aligned}
$$

where $h_s : [0, 1] \to [0, 1]$ is a monotonically increasing S-curve with value constraints $h_s(0) = 0$, $h_s(1) = 1$ and derivative constraints $h'_s(0) = s$ and $h'_s(1) = 0$ (solved by Hermite interpolation), that give $r(t)$ a continuous derivative in $[0, T]$.

For the linear 'padding' (phases **(I)** and **(VI)**) model above, two slopes ($s_\text{onset}^+$ and $s_\text{end}^-$) are set by $s_\text{onset} = \frac{A_\text{onset}}{T_\text{onset}}$ and $s_\text{end} = \frac{A_\text{end}}{T - T_\text{end}}$. The two remaining slope parameters ($s_\text{zero}^-$ and $s_\text{zero}^+$) are set by a fitted slope $s_\text{zero}$ that is shared between phases **(III)** and **(IV)**. For identifiability, both paddings are incentivised to be small (in $r$) and short (in $t$).

The posterior model $r(t)$, sampled with [Turing.jl](https://turinglang.org), acts as the mean function of a Gaussian process (GP). The growth rate and log incidence estimates can be made with [TimeSeriesDecompositions.jl](https://github.com/mjyshin/TimeSeriesDecompositions.jl), as in the example below, or using any other estimator with uncertainty, e.g., X-11 with conformal prediction.

Model options:

- `padding`: **`LinearPadding()` (default)**, `CurvedPadding()`, `ConstantPadding()`, `ZeroPadding()` or `NoPadding()`
- `shape`: **`SmoothShape()` (default)**, `ContinuousShape()` or `FixedShape(κ)`
- `residual`: **`GPResidual()` (default)** or `WhiteResidual()`

The original setup from the paper can be recovered by setting `padding=NoPadding()`, `shape=FixedShape(1)` and `residual=WhiteResidual()` in the model, as well as `IndependentPrior(wave_size=false)` and `predict(...; residual=false)`.

Future iterations of the package will consider non-independent priors, e.g., using copulas.

## Installation

```julia-repl
pkg> add EpidemicRates
```

## Usage

```julia
using EpidemicRates, TimeSeriesDecompositions
using CSV, HTTP, Plots, Random
Random.seed!(42)

# Data from the paper's real-time smoothing simulation study
url = "https://raw.githubusercontent.com/mjyshin/growth-rate/refs/heads/main/data/simulated.csv"
data = CSV.File(HTTP.get(url).body)
y, x, r = data.incidence, data.trend, data.rate
t = 1:288

# Real-time trend and rate estimation
decomp = fit(GaussianProcess(), log.(y[t]), t; period=7)

# Segment estimates into past and current waves
waves = segment(decomp.rate.mean, t; growth_rate_std=decomp.rate.std,
    logincidence_mean=decomp.trend.mean, logincidence_std=decomp.trend.std,
    min_prominence=log(1.5))

# Fit past waves
model = WaveModel()  # default model
past = fit.(model, waves.past)  # past wave posteriors

# Fit current wave
prior = fit(IndependentPrior(), past)  # current wave prior
post = fit(WaveModel(model; prior), waves.current)  # current wave posterior

# Make forecast
t0 = waves.current.tlast  # time since wave start
h = round(Int, median(post[:T]) - t0)  # forecast horizon
fc = predict(post, h)

# Plot forecast
p1 = plot(fc, :growth_rate; samples=10, ylims=(-0.3, 0.2))
plot!(t0 .+ (0:h), r[t[end] .+ (0:h)], c=:black, lab="Truth")
p2 = plot(fc, :incidence; samples=10, ylims=(0, 2_250))
plot!(t0 .+ (0:h), x[t[end] .+ (0:h)], c=:black, lab="Truth")
plot(p1, p2; size=(800, 300))
```

![Growth rate and incidence forecast of the current wave](docs/src/assets/example.svg)

## License

[MIT](LICENSE)
