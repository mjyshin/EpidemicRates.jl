using Documenter
using EpidemicRates

DocMeta.setdocmeta!(EpidemicRates, :DocTestSetup, :(using EpidemicRates); recursive = true)

# The home page is the README: its images relative to docs/src, its links to other repository files
# on GitHub.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
readme = replace(readme, r"\]\((?!https?://|#|docs/src/)([^)]+)\)" =>
    s"](https://github.com/mjyshin/EpidemicRates.jl/blob/main/\1)")
readme = replace(readme, "docs/src/" => "")
# GitHub's math, $$…$$ and $…$, in Documenter's syntax, outside the code blocks.
parts = split(readme, r"^```"m)
for i in 1:2:length(parts)
    p = replace(parts[i], r"\$\$(.+?)\$\$"s => s"```math\1```")
    parts[i] = replace(p, r"(?<![`$])\$([^$\n]+?)\$(?![`$])" => s"``\1``")
end
write(joinpath(@__DIR__, "src", "index.md"), join(parts, "```"))

makedocs(;
    modules = [EpidemicRates],
    sitename = "EpidemicRates.jl",
    format = Documenter.HTML(;
        canonical = "https://mjyshin.github.io/EpidemicRates.jl",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Background" => "background.md",
        "Examples" => "examples.md",
        "API Documentation" => "api.md",
    ],
    checkdocs = :none,
)

deploydocs(; repo = "github.com/mjyshin/EpidemicRates.jl", devbranch = "main")
