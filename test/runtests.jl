using Test
using PulsePropagation

@testset "PulsePropagation" begin
    include("checkpointed_adjoint.jl")
    include("macrobend.jl")
    include("scalar_cp_kernels.jl")
    include("self_steepening.jl")
    include("raman_wigner_normalization.jl")
    include("raman_band_limited.jl")
    include("regression.jl")
    include("precision.jl")
    include("nodal.jl")
    include("nodal_stream.jl")
    include("ensembles.jl")
    include("quantum_noise.jl")
    include("quantum_covariance.jl")
    include("noise_gradient.jl")
    include("vector_modes.jl")
    include("parameter_gradients.jl")
    include("overlap_auto.jl")
    include("dense_kernel.jl")
    include("sensitivity.jl")
    include("vector_fd.jl")
    include("vector_fd_integration.jl")
    include("spatial_observables.jl")
end
