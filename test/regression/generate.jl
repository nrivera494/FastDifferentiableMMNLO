# Regenerate the regression references:
#     julia --project=. test/regression/generate.jl
# Commit the new reference file together with the change that requires it and
# say why in NEWS.md.
using JLD2, TOML, Dates, LinearAlgebra
include(joinpath(@__DIR__, "cases.jl"))

const REFERENCE = joinpath(@__DIR__, "reference.jld2")
BLAS.set_num_threads(1)

outputs = Dict{String,Any}()
for (name, (run, _)) in regression_cases()
    started = time()
    result = run()
    for (key, value) in result
        outputs[name*"/"*key] = value
    end
    println(rpad(name, 44), round(time() - started; digits=2), " s")
end
jldsave(REFERENCE; outputs)
commit = try readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`) catch; "unknown" end
open(joinpath(@__DIR__, "reference.toml"), "w") do io
    TOML.print(io, Dict("generated" => string(now()), "commit" => commit,
                        "julia" => string(VERSION), "entries" => length(outputs)))
end
println("wrote ", length(outputs), " arrays to ", REFERENCE)
