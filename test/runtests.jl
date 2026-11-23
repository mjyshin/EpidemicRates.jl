using EpiRates
using Test

@testset "EpiRates.jl" begin
    @testset "shape" include("test_shape.jl")
    @testset "inference" include("test_inference.jl")
    @testset "quality" include("test_quality.jl")
end
