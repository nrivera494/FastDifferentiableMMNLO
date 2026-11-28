using JLD2
include(joinpath(@__DIR__, "regression", "cases.jl"))

_rg_relerr(a, b) = norm(a .- b) / max(norm(b), floatmin(Float64))

@testset "Regression against stored references" begin
    reference = JLD2.load(joinpath(@__DIR__, "regression", "reference.jld2"),
                          "outputs")
    seen = Set{String}()
    for (name, (run, rtol)) in regression_cases()
        @testset "$name" begin
            result = run()
            for (key, value) in result
                full = name * "/" * key
                push!(seen, full)
                @test haskey(reference, full)
                haskey(reference, full) || continue
                expected = reference[full]
                @test size(value) == size(expected)
                size(value) == size(expected) || continue
                error = _rg_relerr(value, expected)
                error <= rtol || @info "regression mismatch" full error rtol
                @test error <= rtol
            end
        end
    end
    # Every stored reference must still be produced by some case.
    @test isempty(setdiff(Set(keys(reference)), seen))
end
