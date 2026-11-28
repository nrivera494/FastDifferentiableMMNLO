using Test
using PulsePropagation

@testset "PulsePropagation" begin
    include("checkpointed_adjoint.jl")
    include("macrobend.jl")
    include("scalar_cp_kernels.jl")
    include("self_steepening.jl")
    include("stochastic_terminal.jl")
    include("raman_wigner_normalization.jl")
    include("regression.jl")
end
