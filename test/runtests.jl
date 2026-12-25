using TimeseriesToolsSurrogates
using TimeseriesTools.Unitful
using Random
using Statistics
using Test


@testset "TimeseriesToolsSurrogates.jl" begin
    @testset "Reexport" begin
        # Names from TimeseriesSurrogates should be available without importing it
        @test isdefined(TimeseriesToolsSurrogates, :surrogenerator)
        @test isdefined(TimeseriesToolsSurrogates, :RandomFourier)
        @test isdefined(TimeseriesToolsSurrogates, :Surrogate)
    end

    rng = MersenneTwister(42)

    @testset "Spike-train surrogates" begin
        spikes = sort(cumsum(rand(rng, 200)))

        sj = surrogenerator(spikes, RandomJitter(; Δt = 0.0, σ = 0.1), rng)()
        @test length(sj) == length(spikes)
        @test issorted(sj)

        sg = surrogenerator(spikes, GammaRenewal(), rng)()
        @test length(sg) == length(spikes)
        @test issorted(sg)
    end

    @testset "pointprocess!" begin
        using Distributions
        s = zeros(100)
        TimeseriesToolsSurrogates.pointprocess!(s, Exponential(0.5); rng = rng)
        @test issorted(s)
        @test length(s) == 100
    end

    @testset "NDFT / NDAAFT / NDIAAFT" begin
        using FFTW
        x = randn(rng, 31, 31)               # odd-sized: exact phase randomisation
        for method in (NDFT(), NDAAFT(), NDIAAFT(; M = 20))
            s = surrogenerator(x, method, rng)()
            @test size(s) == size(x)
            @test all(isfinite, s)
        end
        # NDFT preserves the amplitude spectrum of the mean-subtracted signal
        s = surrogenerator(x, NDFT(), rng)()
        @test abs.(fft(s .- mean(s))) ≈ abs.(fft(x .- mean(x))) rtol = 1.0e-6
        x32 = 1.0f5 .* randn(rng, Float32, 30, 31)
        @test std(surrogenerator(x32, NDFT(), rng)()) ≈ std(x32)
        # NDAAFT preserves the multiset of values
        sa = surrogenerator(x, NDAAFT(), rng)()
        @test sort(vec(sa)) ≈ sort(vec(x))
    end

    @testset "MVFT" begin
        for (T, n) in ((Float64, 101), (Float32, 100))
            X = randn(rng, T, n, 3)
            s = surrogenerator(X, MVFT(), rng)()
            @test s isa Matrix{T}
            @test size(s) == size(X)
            @test abs.(rfft(s, 1)) ≈ abs.(rfft(X, 1)) # at all frequencies
        end
    end

    @testset "nansubarray" begin
        X = randn(rng, 10, 10)
        X[1, :] .= NaN
        Y = nansubarray(X)
        @test !any(isnan, Y)
        @test ndims(Y) == 2
    end

    @testset "Known values" begin
        spikes = collect(1.0:1000.0)
        sg = surrogenerator(spikes, RandomJitter(; Δt = 0.0, σ = 0.015), MersenneTwister(1))
        @test all(0.01 < sqrt(mean(abs2, sg() .- spikes)) < 0.02 for _ in 1:200) # each starts from the data
        @test surrogenerator(spikes, RandomJitter(0.0, 0.0), rng)() == spikes

        X = reshape(collect(1.0:30.0), 3, 10)
        X[:, 1:5] .= NaN
        @test nansubarray(X) == X[:, 6:10]
        @test nansubarray(permutedims(X)) == permutedims(X)[6:10, :]
        @test isempty(nansubarray(fill(NaN, 3, 3)))
        @test isempty(nansubarray(zeros(3, 0)))
        @test isempty(nansubarray(zeros(2, 3, 0)))

        draw(x, m) = surrogenerator(x, m, MersenneTwister(1))()
        for m in (NDAAFT(), NDIAAFT(; M = 2))
            y = draw(1:5, m)
            @test y isa Vector{Float64} && sort(y) == 1:5
        end
        for m in (NDFT(), NDAAFT())
            v = fill(0.1f0, 10)
            @test draw(v, m) == v
            v[1] = nextfloat(v[1])
            @test draw(v, m) ≈ v
        end
        for m in (RandomJitter(0.0, 0.1), GammaRenewal())
            @test draw(Real[1.0, 2.0, 4.0], m) == draw([1.0, 2.0, 4.0], m)
        end
        n = [1, 2, 4, 8]
        for m in (RandomJitter(0, 1), GammaRenewal(), NDFT())
            @test draw(n, m) isa Vector{Float64}
        end
        @test draw([n n], MVFT()) isa Matrix{Float64}
    end

    @testset "TimeseriesToolsExt" begin
        using TimeseriesTools

        for m in (RandomJitter(1, 0), GammaRenewal())
            v = [1, 2, 4]
            a = surrogenerator(spiketrain(v * u"ms"), m, MersenneTwister(1))()
            @test times(a) == surrogenerator(v, m, MersenneTwister(1))() * u"ms"
        end

        # Spike-train surrogate returns a SpikeTrain
        st = spiketrain(sort(cumsum(rand(rng, 200))))
        y = surrogenerator(st, GammaRenewal(), rng)()
        @test y isa SpikeTrain
        @test issorted(times(y))

        yj = surrogenerator(st, RandomJitter(; Δt = 0.0, σ = 0.05), rng)()
        @test yj isa SpikeTrain
        @test length(times(yj)) == length(times(st))

        binned = Timeseries(Bool[1, 0, 1, 0, 1], 1.0:5.0)
        sg = surrogenerator(binned, RandomJitter(; Δt = 0.0, σ = 0.05), MersenneTwister(1))
        ys = [sg() for _ in 1:3]
        @test allunique(times.(ys)) # a draw does not change the earlier ones
        @test times(ys[1]) == surrogenerator([1.0, 3.0, 5.0], sg.method, MersenneTwister(1))()
        ys[1][1] = false
        @test all(sg())

        # Array surrogate preserves dimensions
        x = Timeseries(randn(rng, 31, 31), 𝑡(1:31), Var(1:31))
        s = surrogenerator(x, NDAAFT(), rng)()
        @test s isa AbstractToolsArray
        @test DimensionalData.name.(dims(s)) == DimensionalData.name.(dims(x))
        @test sort(vec(parent(s))) ≈ sort(vec(parent(x)))   # NDAAFT preserves values
    end
end


# @testitem "ND phase randomization" begin
#     using FFTW, TimeseriesSurrogates
#     import TimeseriesTools: phaserand!
#     f = xy -> sin.(0.5 * 2π * sum(xy)) + cos.(0.1 * 2π * xy[2])

#     # * Odd
#     x = f.(Iterators.product(range(0, 1, length = 5), range(0, 1, length = 5)))
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ)) .+ reverse(fftshift((ϕ))) .== 0) == length(ϕ) - 1

#     x = randn(11, 11, 11)
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ)) .+ reverse(fftshift((ϕ))) .== 0) == length(ϕ) - 1

#     # * Even
#     x = f.(Iterators.product(range(0, 1, length = 6), range(0, 1, length = 6)))
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     matchn = sum(fftshift((ϕ))[2:end, 2:end] .+ reverse(fftshift((ϕ))[2:end, 2:end]) .== 0)
#     @test matchn == length(ϕ[2:end, 2:end]) - 1

#     x = randn(10, 10, 10)
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ))[2:end, 2:end, 2:end] .+
#               reverse(fftshift((ϕ))[2:end, 2:end, 2:end]) .== 0) ==
#           length(ϕ[2:end, 2:end, 2:end]) - 1

#     # * Mixed
#     x = f.(Iterators.product(range(0, 1, length = 6), range(0, 1, length = 5)))
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ))[2:end, :] .+ reverse(fftshift((ϕ))[2:end, :]) .== 0) ==
#           length(ϕ[2:end, :]) - 1

#     x = randn(11, 10, 11)
#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ))[:, 2:end, :] .+ reverse(fftshift((ϕ))[:, 2:end, :]) .== 0) ==
#           length(ϕ[:, 2:end, :]) - 1
# end

# @testitem "1D ND surrogates" begin
#     using DSP, TimeseriesSurrogates, FFTW
#     import TimeseriesTools: NDAAFT, NDIAAFT
#     x = loadtimeseries("./test_timeseries.tsv")[:, 1]
#     x = bandpass(x, 1000, [1, 20])
#     x = rectify(x, dims = 𝑡)
#     S = abs.(fft(x)) .^ 2
#     s = spectrum(x)

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), FT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     ŝ = spectrum(rectify(x̂, dims = 𝑡))
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=1e-9
#     @test sum(abs.(s .- ŝ)) ./ sum(s)≈0 atol=1e-1

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     ŝ = spectrum(rectify(x̂, dims = 𝑡))
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=1e-9
#     @test sum(abs.(s .- ŝ)) ./ sum(s)≈0 atol=1e-1

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDAAFT())
#     ŝ = spectrum(rectify(x̂, dims = 𝑡))
#     @test sum(abs.(s .- ŝ)) ./ sum(s)≈0 atol=0.15

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDIAAFT())

#     ŝ = spectrum(rectify(x̂, dims = 𝑡))
#     @test sum(abs.(s .- ŝ)) ./ sum(s)≈0 atol=0.1
# end

# @testitem "2D ND surrogates" begin
#     using DSP, TimeseriesSurrogates, FFTW
#     import TimeseriesTools: NDAAFT, NDIAAFT, MVFT

#     f = xy -> sin.(2 * 2π * sum(xy)) + cos.(1 * 2π * xy[2])

#     # * Odd
#     x = f.(Iterators.product(range(0, 1, length = 101), range(0, 1, length = 101)))

#     S = abs.(fft(x)) .^ 2

#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ)) .+ reverse(fftshift((ϕ))) .== 0) == length(ϕ) - 1

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=2e-9

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDAAFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=2e-3

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDIAAFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=2e-3

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), MVFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=2e-10

#     # * Even
#     x = f.(Iterators.product(range(0, 1, length = 4), range(0, 1, length = 4)))

#     S = abs.(fft(x)) .^ 2

#     ϕ = angle.(fft(x))
#     phaserand!(ϕ)
#     @test sum(fftshift((ϕ))[2:end, 2:end] .+ reverse(fftshift((ϕ))[2:end, 2:end]) .== 0) ==
#           length(ϕ[2:end, 2:end]) - 1 # The zero frequency phase should be non-zero, although this doesn't matter

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(collect(x), NDFT())
#     Ŝ = abs.(fft(x̂)) .^ 2
#     @test length(Ŝ) == length(S)
#     @test sum(abs.(S .- Ŝ)) ./ sum(S)≈0 atol=2e-9
# end

# @testitem "ND Fourier transform surrogates" begin
#     using DSP, TimeseriesSurrogates, FFTW, LinearAlgebra, StatsBase
#     import TimeseriesTools: NDAAFT, NDIAAFT, MVFT
#     xs = -0.6:0.01:0.6
#     x = [ToolsArray([colorednoise(0:0.01:1) for _ in xs], DimensionalData.X(xs)) |> stack
#          for _ in xs]
#     x = ToolsArray(x, Y(xs)) |> stack

#     S = abs.(rfft(x)) .^ 2

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(x, NDFT())

#     Ŝ = abs.(rfft(x̂)) .^ 2

#     @test S≈Ŝ rtol=1e-10

#     # * Larger array, smoothed
#     xs = -0.6:0.01:0.6
#     x = [stack(ToolsArray([colorednoise(0:0.05:50) for _ in xs], X(xs))) for _ in xs]
#     x = ToolsArray(x, Y(xs)) |> stack

#     function G(x, μ, σ)
#         d = length(μ)
#         exponent = -0.5 * dot(x .- μ, (x .- μ) ./ σ)
#         coeff = 1 / ((2π)^(d / 2) * σ)
#         return coeff * exp(exponent)
#     end
#     G(μ, σ) = x -> G(x, μ, σ)

#     G1(x) = G(x, [-0.25, -0.25], 0.05)
#     G2(x) = G(x, [0.25, 0.25], 0.05)
#     M1 = G1.(Iterators.product(lookup(x)[2:3]...))
#     M2 = G2.(Iterators.product(lookup(x)[2:3]...))
#     # x[X = 0 .. 0.5] .= reverse(x[X = 0 .. 0.5]) # A little boundary
#     _x = 5.0 * mean(std(x, dims = 1)) .* sin.(times(x))  # A slowly varying "true" signal
#     _x = zeros(size(x, 1), 1, 1) .+ _x
#     MM1 = permutedims(stack([M1 for _ in 1:size(x, 1)]), [3, 1, 2])
#     MM1 = mapslices(x -> x .* _x, MM1, dims = 1)

#     _x = 10.0 * mean(std(x, dims = 1)) .* cos.(times(x .* 1.5))  # A slowly varying "true" signal
#     _x = zeros(size(x, 1), 1, 1) .+ _x
#     MM2 = permutedims(stack([M2 for _ in 1:size(x, 1)]), [3, 1, 2])
#     MM2 = mapslices(x -> x .* _x, MM2, dims = 1)

#     x = x .+ MM1 .+ MM2

#     fg(x) = bandpass(x, 1 / step(xs), (1, 5))
#     x = mapslices(fg, x, dims = 2)
#     x = mapslices(fg, x, dims = 3)

#     x = bandpass(x, 0.1 .. 0.5)
#     y = angle.(hilbert(x))

#     x = x[X = -0.5 .. 0.5, Y = -0.5 .. 0.5]
#     y = y[X = -0.5 .. 0.5, Y = -0.5 .. 0.5]
#     # if !haskey(ENV, "CI")
#     #     f = Figure()
#     #     ax = Axis(f[1, 1])
#     #     xx = Observable(x[𝑡= 1])
#     #     heatmap!(ax, xx; colorrange = extrema(x))
#     #     record(f, "./MultidimModel_x.mp4", 1:2:900) do i
#     #         xx[] = parent(x[𝑡= i])
#     #     end
#     # end
#     # if !haskey(ENV, "CI")
#     #     f = Figure()
#     #     ax = Axis(f[1, 1])
#     #     xx = Observable(y[𝑡= 1])
#     #     heatmap!(ax, xx; colorrange = extrema(y), colormap = :twilight)
#     #     record(f, "./MultidimModel_phi.mp4", 1:2:900) do i
#     #         xx[] = y[𝑡= i]
#     #     end
#     # end

#     S = abs.(fft(x)) .^ 2

#     x̂ = deepcopy(x)
#     x̂ .= surrogate(x, NDFT())

#     Ŝ = abs.(fft(x̂)) .^ 2

#     # Ss = periodogram(collect(x[50, :, :]), radialavg = true)
#     # plot(Ss.freq, Ss.power)
#     # Ss = periodogram(collect(x̂[50, :, :]), radialavg = true)
#     # plot!(Ss.freq, Ss.power)
#     # current_figure()

#     @test S≈Ŝ rtol=1e-10

#     x = bandpass(x̂, 0.1 .. 0.5)
#     y = angle.(hilbert(x))

#     x = x[X = -0.5 .. 0.5, Y = -0.5 .. 0.5]
#     y = y[X = -0.5 .. 0.5, Y = -0.5 .. 0.5]
#     # if !haskey(ENV, "CI")
#     #     f = Figure()
#     #     ax = Axis(f[1, 1])
#     #     xx = Observable(x[𝑡= 1])
#     #     heatmap!(ax, xx; colorrange = extrema(x))
#     #     record(f, "./MultidimModel_x_s.mp4", 1:2:900) do i
#     #         xx[] = x[𝑡= i]
#     #     end
#     # end
#     # if !haskey(ENV, "CI")
#     #     f = Figure()
#     #     ax = Axis(f[1, 1])
#     #     xx = Observable(y[𝑡= 1])
#     #     heatmap!(ax, xx; colorrange = extrema(y), colormap = :twilight)
#     #     record(f, "./MultidimModel_phi_s.mp4", 1:2:900) do i
#     #         xx[] = y[𝑡= i]
#     #     end
#     # end
# end
