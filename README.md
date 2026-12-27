# TimeseriesToolsSurrogates

[![Build Status](https://github.com/brendanjohnharris/TimeseriesToolsSurrogates.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/brendanjohnharris/TimeseriesToolsSurrogates.jl/actions/workflows/CI.yml?query=branch%3Amain)

Surrogate-data methods for the [TimeseriesTools](https://github.com/brendanjohnharris/TimeseriesTools.jl)
family, extending [TimeseriesSurrogates.jl](https://github.com/JuliaDynamics/TimeseriesSurrogates.jl)
with spike-train, multivariate, and N-dimensional methods.

This package re-exports `TimeseriesSurrogates`, so a single
`using TimeseriesToolsSurrogates` gives both the standard methods and the ones added here.

Loading [`TimeseriesTools`](https://github.com/brendanjohnharris/TimeseriesTools.jl) is also suggested, since the surrogate methods are designed to work with `TimeseriesTools` data types and utilities.

## Installation

The package is not in the General registry, so install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/brendanjohnharris/TimeseriesToolsSurrogates.jl")
```

## Methods

| Type | Input | Preserves |
|---|---|---|
| `RandomJitter(; Δt, σ)` | one spike train (vector of times) | approximate rate |
| `GammaRenewal()` | one spike train | inter-spike interval mean and variance (on average) |
| `NDFT()` | N-dimensional array | amplitude spectrum |
| `NDAAFT()` | N-dimensional array | amplitude spectrum (approximately) + marginal distribution |
| `NDIAAFT(; M, tol)` | N-dimensional array | amplitude spectrum (approximately; iterated) + marginal distribution |
| `MVFT()` | matrix (columns = channels) | per-channel spectra + cross-spectrum |

All are plugged-in to the standard `TimeseriesSurrogates` interface:

```julia
using TimeseriesToolsSurrogates

x  = randn(101, 101)
sg = surrogenerator(x, NDAAFT())
s  = sg()                 # a surrogate; call sg() again for another
```

For spike trains:

```julia
spikes = sort(cumsum(rand(200)))
s = surrogenerator(spikes, GammaRenewal())()
```
