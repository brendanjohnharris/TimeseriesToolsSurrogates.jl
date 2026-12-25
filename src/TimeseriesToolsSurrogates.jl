module TimeseriesToolsSurrogates

using Reexport
@reexport using TimeseriesSurrogates

using Statistics
using Random
import Random: default_rng
import FFTW: ESTIMATE, UNALIGNED, plan_fft, plan_ifft, plan_rfft, plan_irfft, fftfreq
import Distributions: Dirac, Distribution, Gamma, Normal, Uniform, truncated
import StatsBase: sample
import TimeseriesSurrogates: Surrogate, SurrogateGenerator, surrogenerator

export RandomJitter, GammaRenewal, NDFT, NDAAFT, NDIAAFT, MVFT
export phaserand!, nansubarray # not `pointprocess!`: TimeseriesTools exports its own

"""
    pointprocess!(spikes, D::Distribution; rng = Random.default_rng(), t0 = 0.0)

Fill `spikes` in place with the event times of a renewal point process whose
inter-event intervals are drawn from `D`, starting from `t0`.
"""
function pointprocess!(spikes, D::Distribution; rng = default_rng(), t0 = 0.0)
    N = length(spikes)
    t = deepcopy(t0)
    isis = rand(rng, D, N)
    for i in 1:N
        t += isis[i]
        spikes[i] = t
    end
    return
end

# ---------------------------------------------------------------------------- #
# Spike-train surrogates
# ---------------------------------------------------------------------------- #

"""
    RandomJitter(; Δt, σ)

Spike-train surrogate that jitters each spike time by a half-normal displacement: a
minimum jitter `Δt` plus a normal component of standard deviation `σ`, applied in a
random direction. For a unitful spike train, give both parameters as numbers in the
unit of its time lookup. Preserves the approximate rate while destroying fine timing structure.
"""
struct RandomJitter <: Surrogate
    Δt::Real # The minimum jitter
    σ::Real  # The standard deviation of a half-normal describing the jitter distribution
end

RandomJitter(; Δt, σ) = RandomJitter(Δt, σ)

function surrogenerator(x::AbstractVector, rf::RandomJitter, rng = default_rng())
    x = float.(x)
    D = iszero(rf.σ) ? Dirac(float(rf.Δt)) : truncated(Normal(rf.Δt, rf.σ), rf.Δt, nothing) # Sampling the latter never ends if σ = 0
    init = (; D)
    return SurrogateGenerator(rf, x, deepcopy(x), init, rng)
end

function (sg::SurrogateGenerator{<:RandomJitter})()
    x, s, rng = sg.x, sg.s, sg.rng
    s .= x .+ rand(rng, [-1, 1], length(s)) .* rand(rng, sg.init.D, length(s))
    sort!(s)
    return s
end

"""
    GammaRenewal()

Spike-train surrogate that replaces a spike train with a gamma renewal process whose
shape and scale are matched to the mean and variance of the original inter-spike
intervals. A unitful spike train keeps its time unit.
"""
struct GammaRenewal <: Surrogate end

function surrogenerator(x::AbstractVector, rf::GammaRenewal, rng = default_rng())
    x = float.(x)
    dt = diff(x)
    μ = mean(dt)
    θ = var(dt) / μ
    α = μ / θ
    D = Gamma(α, θ)
    init = (; D)
    return SurrogateGenerator(rf, x, similar(x), init, rng)
end

function (sg::SurrogateGenerator{<:GammaRenewal})()
    x, s, rng = sg.x, sg.s, sg.rng
    pointprocess!(s, sg.init.D; rng)
    s .+= first(x) # To roughly align time intervals
    return s
end

# ---------------------------------------------------------------------------- #
# N-dimensional Fourier surrogates
# ---------------------------------------------------------------------------- #

"""
    nansubarray(X)

Return the largest rectangular (2-D) or cuboidal (3-D, masked along the trailing
dimension) sub-array of `X` containing no `NaN`s, found via a maximal-sum-rectangle
search. An empty input gives an empty result.
"""
function nansubarray(X::AbstractMatrix{<:AbstractFloat})
    Y = similar(X)
    idxs = isnan.(X)
    Y[idxs] .= -Inf
    Y[.!idxs] .= 1.0
    _, a, b = maxrect(Y)
    return X[a[1]:b[1], a[2]:b[2]]
end

function nansubarray(X::AbstractArray{<:AbstractFloat, 3})
    isempty(X) && return copy(X)
    nansum = sum(isnan.(X), dims = 3)
    @assert all(nansum .∈ ([0, size(X, 3)],))
    Y = deepcopy(X[:, :, 1])
    idxs = isnan.(Y)
    Y[idxs] .= -Inf
    Y[.!idxs] .= 1.0
    _, a, b = maxrect(Y)
    return X[a[1]:b[1], a[2]:b[2], :]
end

function kadane!(start, fin, x::AbstractVector)
    x = deepcopy(x)
    S = 0
    maxS = -Inf
    tempStart = 1
    for (i, _x) in enumerate(x)
        S += _x
        if S < 0
            S = 0
            tempStart = i + 1
        elseif S > maxS
            maxS = S
            start .= tempStart
            fin .= i
        end
    end
    return maxS
end

function maxrect(X::AbstractArray)
    maxS = -Inf
    tmp = zeros(size(X, 1))
    start = [1]
    fin = [1]
    endl = endt = 1
    endr = endb = 0 # An empty rectangle, if every element is NaN
    for l in axes(X, 2)
        tmp .= 0
        for r in l:lastindex(X, 2)
            for i in 1:lastindex(tmp)
                tmp[i] += X[i, r]
            end
            S = kadane!(start, fin, tmp)
            if S > maxS
                maxS = S
                endl = l
                endr = r
                endt = start[1]
                endb = fin[1]
            end
        end
    end
    return maxS, (endt, endl), (endb, endr)
end

"""
    phaserand!(ϕ, rng = Random.default_rng(), n = size(ϕ))

Randomise the phases in `ϕ` in place while preserving the conjugate symmetry required
for a real inverse transform. Exact for odd-sized arrays along each dimension.
"""
function phaserand!(ϕ, rng = default_rng(), n = size(ϕ))
    if any(iseven.(n))
        ds = findall(iseven, n)
        Is = collect.(axes(ϕ))
        for d in ds
            idxs = collect(Any, axes(ϕ))
            idxs[d] = n[d] ÷ 2 + 1
            _ϕ = view(ϕ, idxs...)
            popat!(Is[d], n[d] ÷ 2 + 1)
        end
        ϕ = view(ϕ, Is...)
    end
    fs = fftfreq.(size(ϕ))
    for _fs in Iterators.product(fs...)
        idx = map(_fs, fs) do _f, f
            findfirst(_f .== f)
        end
        any(isnothing.(idx)) && continue
        ϕ[idx...] = rand(rng, Uniform(-π, π))
        idx₋ = map(_fs, fs) do _f, f
            findfirst(-_f .== f)
        end
        any(isnothing.(idx₋)) && continue
        ϕ[idx₋...] = -ϕ[idx...]
    end
    return
end

"""
    NDFT()

N-dimensional Fourier-transform surrogate: randomises Fourier phases of an
N-dimensional array while preserving its amplitude spectrum (and hence its
autocovariance structure).
"""
struct NDFT <: Surrogate end

function surrogenerator(x, method::NDFT, rng = default_rng())
    x = float.(x)
    n = size(x)
    m = allequal(x) ? first(x) : mean(x)
    forward = plan_fft(x)
    inverse = plan_ifft(forward * x)
    𝓕 = forward * (x .- m)
    𝓕[1] = 0 # Centering can leave a small residual at zero frequency

    init = (
        inverse = inverse,
        m = m,
        𝓕 = 𝓕,
        r = abs.(𝓕),
        ϕ = angle.(𝓕),
        shuffled𝓕 = similar(𝓕),
        coeffs = zeros(size(𝓕)),
        n = n,
    )
    return SurrogateGenerator(method, x, similar(x), init, rng)
end

function (sg::SurrogateGenerator{<:NDFT})()
    s, rng = sg.s, sg.rng

    init_fields = (:inverse, :m, :r, :ϕ, :shuffled𝓕, :coeffs, :n)
    inverse, m, r, ϕ, shuffled𝓕, coeffs, n = getfield.(Ref(sg.init), init_fields)
    coeffs .= ϕ
    phaserand!(coeffs, rng)
    shuffled𝓕 .= r .* exp.(coeffs .* 1im)
    _s = inverse * shuffled𝓕
    @assert maximum(abs ∘ imag, _s) ≤ 1.0e-3 * maximum(abs, _s) + eps(float(abs(m)))
    s .= map(real, parent(_s)) .+ m
    return s
end

"""
    NDAAFT()

N-dimensional amplitude-adjusted Fourier-transform surrogate: as [`NDFT`](@ref), but
rank-maps the output back onto the original values so the marginal distribution is
preserved exactly. The amplitude spectrum is approximate.
"""
struct NDAAFT <: Surrogate end

function surrogenerator(x, method::NDAAFT, rng = default_rng())
    x = float.(x)
    n = size(x)
    m = allequal(x) ? first(x) : mean(x)
    forward = plan_fft(x)
    inverse = plan_ifft(forward * x)
    𝓕 = forward * (x .- m)
    𝓕[1] = 0 # Centering can leave a small residual at zero frequency

    x_sorted = deepcopy(x)
    sort!(view(x_sorted, :))

    init = (
        inverse = inverse,
        x_sorted = x_sorted,
        ix = zeros(Int, size(x)),
        m = m,
        𝓕 = 𝓕,
        r = abs.(𝓕),
        ϕ = angle.(𝓕),
        shuffled𝓕 = similar(𝓕),
        coeffs = zeros(size(𝓕)),
        n = n,
    )
    return SurrogateGenerator(method, x, similar(x), init, rng)
end

function (sg::SurrogateGenerator{<:NDAAFT})()
    s, rng = sg.s, sg.rng

    init_fields = (:inverse, :x_sorted, :ix, :m, :r, :ϕ, :shuffled𝓕, :coeffs, :n)
    inverse, x_sorted, ix, m, r, ϕ, shuffled𝓕, coeffs, n = getfield.(
        Ref(sg.init), init_fields
    )
    coeffs .= ϕ
    phaserand!(coeffs, rng)
    shuffled𝓕 .= r .* exp.(coeffs .* 1im)
    _s = inverse * shuffled𝓕
    @assert maximum(abs ∘ imag, _s) ≤ 1.0e-3 * maximum(abs, _s) + eps(float(abs(m)))
    s .= real.(_s) .+ m

    sortperm!(view(ix, :), view(s, :))
    s[ix] .= x_sorted
    return s
end

"""
    NDIAAFT(; M = 100, tol = 1e-9)

N-dimensional iterated amplitude-adjusted Fourier-transform surrogate: iteratively
enforces both the amplitude spectrum and the marginal distribution, for at most `M`
iterations or until the spectral loss changes by less than `tol`.
"""
struct NDIAAFT <: Surrogate
    M::Int
    tol::Real

    function NDIAAFT(; M::Int = 100, tol::Real = 1.0e-9)
        return new(M, tol)
    end
end

Base.show(io::IO, x::NDIAAFT) = print(io, "NDIAAFT(M = $(x.M), tol = $(x.tol))")

function surrogenerator(x, method::NDIAAFT, rng = default_rng())
    x = float.(x)
    n = size(x)
    m = allequal(x) ? first(x) : mean(x)
    forward = plan_fft(x)
    inverse = plan_ifft(forward * x)
    𝓕 = forward * (x .- m)
    𝓕[1] = 0 # Centering can leave a small residual at zero frequency

    x_sorted = deepcopy(x)
    sort!(view(x_sorted, :))

    xpower = abs.(similar(𝓕)) .^ 2
    spower = copy(xpower)

    init = (
        forward = forward,
        inverse = inverse,
        x_sorted = x_sorted,
        ix = zeros(Int, size(x)),
        xpower = xpower,
        spower = spower,
        m = m,
        𝓕 = 𝓕,
        r = abs.(𝓕),
        ϕ = angle.(𝓕),
        shuffled𝓕 = similar(𝓕),
        coeffs = zeros(size(𝓕)),
        n = n,
    )
    return SurrogateGenerator(method, x, similar(x), init, rng)
end

function spectraloss(x, y)
    return sum(abs.((x .- y) ./ (x .+ y))) / 2
end

function (sg::SurrogateGenerator{<:NDIAAFT})()
    x, s, rng = sg.x, sg.s, sg.rng

    init_fields = (
        :forward, :inverse, :x_sorted, :ix, :xpower, :spower, :m, :r, :ϕ, :𝓕,
        :shuffled𝓕, :coeffs, :n,
    )
    forward, inverse, x_sorted, ix, xpower, spower, m, r, ϕ, 𝓕, shuffled𝓕, coeffs, n = getfield.(
        Ref(sg.init), init_fields
    )
    M = sg.method.M
    tol = sg.method.tol

    n = length(x)
    view(s, :) .= x[sample(rng, 1:n, n)]

    sum_old, sum_new = 1.0, 0.0
    iter = 1
    while iter <= M
        @debug "$iter: $sum_old → $sum_new ($(sum_new - sum_old))"
        𝓕 .= forward * s
        ϕ .= angle.(𝓕)
        𝓕 .= r .* exp.(ϕ .* 1im)

        s .= real.(inverse * 𝓕) # Assume complex part is negligible
        sortperm!(view(ix, :), view(s, :))
        s[ix] .= x_sorted

        spower = abs.(𝓕) .^ 2 # ! Need an average power periodogram here...

        sum_new = spectraloss(x, s)

        if abs(sum_old - sum_new) ./ sum_old < tol
            iter = M + 1
        else
            sum_old = sum_new
        end

        iter += 1
    end

    return s
end

"""
    MVFT()

Multivariate Fourier-transform surrogate: phase-randomises every column of a matrix
with the *same* random phases, preserving each column's amplitude spectrum and the
cross-spectrum between columns.
"""
struct MVFT <: Surrogate end

function surrogenerator(X::AbstractMatrix, rf::MVFT, rng = default_rng())
    X = float.(X)
    x = X[:, 1]
    forward = plan_rfft(x)
    inverse = plan_irfft(forward * x, length(x); flags = ESTIMATE | UNALIGNED) # Float32 columns can differ in alignment
    m = mean(X, dims = 1)
    𝓕 = map(eachcol(X), m) do x, _m
        forward * (x .- _m)
    end
    𝓕 = stack(𝓕, dims = 2)
    shuffled𝓕 = zero(𝓕)
    S = similar(X)
    n = size(𝓕, 1)
    r = abs.(𝓕)
    ϕ = angle.(𝓕)
    coeffs = zero(r[:, 1])

    init = (
        inverse = inverse, m = m, coeffs = coeffs, n = n, r = r,
        ϕ = ϕ, shuffled𝓕 = shuffled𝓕,
    )
    return SurrogateGenerator(rf, X, S, init, rng)
end

function (sg::SurrogateGenerator{<:MVFT})()
    inverse, m, coeffs, n, r, ϕ, shuffled𝓕 = getfield.(
        Ref(sg.init),
        (:inverse, :m, :coeffs, :n, :r, :ϕ, :shuffled𝓕)
    )
    S, rng = sg.s, sg.rng

    rand!(rng, Uniform(0, 2π), coeffs)
    iseven(size(S, 1)) && (coeffs[end] = 0) # The highest frequency has to stay real

    map(eachcol(S), eachcol(r), eachcol(ϕ), eachcol(shuffled𝓕), m) do s, _r, _ϕ, 𝓕, _m
        𝓕 .= _r .* exp.((coeffs .+ _ϕ) .* 1im)
        s .= inverse * 𝓕
        s .+= _m
    end
    return S
end

end # module
