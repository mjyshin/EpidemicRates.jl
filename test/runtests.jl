using EpidemicRates
using Test

# Test groups, as in SciML packages: GROUP=Core (the default) checks exact results and that the pieces fit
# together on small fits, in about a minute; GROUP=Statistical checks recovery, coverage and convergence on
# larger fits; GROUP=Quality runs Aqua and ExplicitImports; GROUP=All runs everything. Run All before a
# release and Statistical after changing the inference, e.g. `GROUP=All julia --project -e 'using Pkg; Pkg.test()'`.
const GROUP = get(ENV, "GROUP", "Core")
GROUP in ("Core", "Statistical", "Quality", "All") ||
    error("unknown GROUP $GROUP; use Core, Statistical, Quality or All.")

@testset "EpidemicRates.jl" begin
    if GROUP in ("Core", "Statistical", "All")
        include("setup.jl")
    end
    if GROUP in ("Core", "All")
        @testset "shape" include("test_shape.jl")
        @testset "segment" include("test_segment.jl")
        @testset "inference" include("test_inference.jl")
        @testset "forecast" include("test_forecast.jl")
        @testset "residual" include("test_residual.jl")
        @testset "plotting" include("test_plotting.jl")
    end
    if GROUP in ("Statistical", "All")
        @testset "statistical" include("test_statistical.jl")
    end
    if GROUP in ("Quality", "All")
        @testset "quality" include("test_quality.jl")
    end
end
