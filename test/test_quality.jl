using Aqua: Aqua
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports

@testset "code quality" begin
    Aqua.test_all(EpiRates)
    @test check_no_implicit_imports(EpiRates) === nothing
    @test check_no_stale_explicit_imports(EpiRates) === nothing
end
