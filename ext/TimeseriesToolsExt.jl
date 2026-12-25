module TimeseriesToolsExt

using TimeseriesToolsSurrogates
using TimeseriesTools
import TimeseriesToolsSurrogates: RandomJitter, GammaRenewal, NDFT, NDAAFT, NDIAAFT, MVFT # TimeseriesTools 0.8 exports the same names
import TimeseriesSurrogates: Surrogate, SurrogateGenerator, surrogenerator
import Random: default_rng

# When TimeseriesTools is loaded, make the surrogate methods time-series-aware: accept the
# package's types directly and return the same type, rather than requiring the caller to
# unwrap to a plain array and re-wrap afterwards.

# ---------------------------------------------------------------------------- #
# Spike trains: surrogate the spike *times*, rebuild a SpikeTrain
# ---------------------------------------------------------------------------- #

# The spike-train methods (RandomJitter, GammaRenewal) operate on a vector of spike times.
# A SpikeTrain stores those times as its lookup, so unwrap with `times`, surrogate, and
# `set` the new times back. Defined per concrete method type (not a Union) so each is
# unambiguously more specific than the `::AbstractVector` fallback in both arguments.
for M in (:RandomJitter, :GammaRenewal)
    @eval function surrogenerator(x::UnivariateSpikeTrain, method::$M, rng = default_rng())
        x = x[x] # `false` entries are not spikes
        inner = surrogenerator(ustripall(collect(times(x))), method, rng)
        return SurrogateGenerator(method, x, similar(x), inner, rng)
    end
    @eval function (sg::SurrogateGenerator{<:$M, <:SpikeTrain})()
        return set(copy(sg.x), 𝑡 => sg.init() .* unit(eltype(times(sg.x)))) # Draws share neither spikes nor times
    end
end

# ---------------------------------------------------------------------------- #
# Array surrogates: run on the parent array, rebuild a ToolsArray with the same dims
# ---------------------------------------------------------------------------- #

# NDFT/NDAAFT/NDIAAFT/MVFT operate elementwise on an array's values; preserve the
# dimensions, units, and metadata by rebuilding around the surrogate of `parent`. Defined
# per concrete method type so each dominates the untyped-input fallback unambiguously.
for M in (:NDFT, :NDAAFT, :NDIAAFT, :MVFT)
    @eval function surrogenerator(x::AbstractToolsArray, method::$M, rng = default_rng())
        inner = surrogenerator(ustripall(parent(x)), method, rng)
        return SurrogateGenerator(method, x, similar(x), inner, rng)
    end
    @eval function (sg::SurrogateGenerator{<:$M, <:AbstractToolsArray})()
        return rebuild(sg.x; data = sg.init() * unit(eltype(sg.x)))
    end
end

end # module
