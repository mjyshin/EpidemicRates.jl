using Aqua: Aqua
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports

@testset "code quality" begin
    Aqua.test_all(EpidemicRates)
    @test check_no_implicit_imports(EpidemicRates) === nothing
    @test check_no_stale_explicit_imports(EpidemicRates) === nothing
end
