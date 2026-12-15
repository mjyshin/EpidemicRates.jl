using Documenter
using EpidemicRates

DocMeta.setdocmeta!(EpidemicRates, :DocTestSetup, :(using EpidemicRates); recursive = true)

makedocs(;
    modules = [EpidemicRates],
    sitename = "EpidemicRates.jl",
    format = Documenter.HTML(;
        canonical = "https://mjyshin.github.io/EpidemicRates.jl",
        edit_link = "main",
    ),
    pages = ["Home" => "index.md"],
)

deploydocs(; repo = "github.com/mjyshin/EpidemicRates.jl", devbranch = "main")
