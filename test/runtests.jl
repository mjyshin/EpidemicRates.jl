using EpiRates
using Test

@testset "EpiRates.jl" begin
    @testset "shape" include("test_shape.jl")
    @testset "segment" include("test_segment.jl")
    @testset "inference" include("test_inference.jl")
    @testset "forecast" include("test_forecast.jl")
    @testset "residual" include("test_residual.jl")
    @testset "quality" include("test_quality.jl")
end
