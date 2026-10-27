# Macrobend coupling on the CUDA forward path (fixed-step Float64 RK4IP, CP
# overlap, one polarization). Straight steps call the unchanged CUDA CP
# stepper. Bent steps apply the dense half-step propagator
# V exp(i Lambda h/2) V^T of diag(beta) + Q, cached on the device
# frequency-first, P[t, a, b], so that adjacent threads read adjacent
# frequencies. For nm <= 32 it is built on the device with cuSOLVER's batched
# Jacobi eigensolver; larger bases fall back to the CPU builder and an upload.

# Frequency-dependent pieces of the generator, uploaded once per solve.
struct _CUDABendOperator
    beta_rel::CUDA.CuArray{Float64,2}    # (nt, nm) diagonal of the generator
    scale::CUDA.CuArray{Float64,1}       # f(omega_t)
    left::CUDA.CuArray{Int32,1}          # dipole-sample interpolation
    right::CUDA.CuArray{Int32,1}
    weight::CUDA.CuArray{Float64,1}
    GX::CUDA.CuArray{Float64,3}          # prefactor .* X_s, (nm, nm, samples)
    GY::CUDA.CuArray{Float64,3}
end

function _cuda_bend_operator(coupling, beta_slices, omega_raw, omega0)
    nt = length(omega_raw)
    left, right = Vector{Int32}(undef, nt), Vector{Int32}(undef, nt)
    weight, scale = zeros(nt), zeros(nt)
    for t in 1:nt
        omega = omega0 + omega_raw[t]
        l, r, w = PulsePropagation._bend_sample_weights(coupling, omega)
        left[t], right[t], weight[t] = l, r, w
        scale[t] = PulsePropagation._bend_frequency_scale(coupling, omega)
    end
    return _CUDABendOperator(
        CUDA.CuArray(Float64.(beta_slices[:, :, 1])), CUDA.CuArray(scale),
        CUDA.CuArray(left), CUDA.CuArray(right), CUDA.CuArray(weight),
        CUDA.CuArray(coupling.prefactor .* coupling.X),
        CUDA.CuArray(coupling.prefactor .* coupling.Y))
end

function _cuda_bend_generator_kernel!(H, beta_rel, scale, left, right, weight,
                                      GX, GY, kappa_x, kappa_y, nm::Int,
                                      total::Int)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= total
        a = (index - 1) % nm + 1
        remainder = (index - 1) ÷ nm
        b = remainder % nm + 1
        t = remainder ÷ nm + 1
        @inbounds begin
            l, r, w = left[t], right[t], weight[t]
            value = scale[t] * (
                (1 - w) * (kappa_x * GX[a, b, l] + kappa_y * GY[a, b, l]) +
                w * (kappa_x * GX[a, b, r] + kappa_y * GY[a, b, r]))
            a == b && (value += beta_rel[t, a])
            H[a, b, t] = value
        end
    end
    return nothing
end

function _cuda_bend_exponential_kernel!(P, V, phases, nt::Int, nm::Int,
                                        total::Int)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= total
        t = (index - 1) % nt + 1
        remainder = (index - 1) ÷ nt
        a = remainder % nm + 1
        b = remainder ÷ nm + 1
        accumulator = zero(ComplexF64)
        @inbounds for k in 1:nm
            accumulator += (V[a, k, t] * V[b, k, t]) * phases[k, t]
        end
        @inbounds P[t, a, b] = accumulator
    end
    return nothing
end

# Device build of P[t, a, b] = sum_k V[a,k,t] V[b,k,t] exp(i W[k,t] h).
function _cuda_bend_device_propagator(operator::_CUDABendOperator,
                                      kappa_x, kappa_y, half_step)
    nt, nm = size(operator.beta_rel)
    H = CUDA.CuArray{Float64}(undef, nm, nm, nt)
    _launch_1d(_cuda_bend_generator_kernel!, nm * nm * nt, H,
               operator.beta_rel, operator.scale, operator.left, operator.right,
               operator.weight, operator.GX, operator.GY, Float64(kappa_x),
               Float64(kappa_y), nm)
    W, V = CUDA.CUSOLVER.syevjBatched!('V', 'U', H)
    phases = cis.(W .* half_step)
    P = CUDA.CuArray{ComplexF64}(undef, nt, nm, nm)
    _launch_1d(_cuda_bend_exponential_kernel!, nt * nm * nm, P, V, phases, nt, nm)
    CUDA.unsafe_free!(W)
    CUDA.unsafe_free!(V)
    CUDA.unsafe_free!(phases)
    return P
end

function _cuda_bend_apply_kernel!(out, propagator, field, nt::Int, nm::Int,
                                  total::Int)
    index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if index <= total
        t = (index - 1) % nt + 1
        a = (index - 1) ÷ nt + 1
        accumulator = zero(eltype(out))
        @inbounds for b in 1:nm
            accumulator += propagator[t, a, b] * field[t, b, 1]
        end
        @inbounds out[t, a, 1] = accumulator
    end
    return nothing
end

# out[t, :] = P[t, :, :] * field[t, :] at every frequency.
function _cuda_bend_apply!(out, propagator, field)
    out === field && throw(ArgumentError(
        "The bend propagator cannot act in place."))
    nt, nm = size(field, 1), size(field, 2)
    _launch_1d(_cuda_bend_apply_kernel!, nt * nm, out, propagator, field, nt, nm)
    return out
end

# RK4IP step with a dense half-step propagator; stage order as
# `_cuda_mmgnlse_cp_rk4ip_step!`. `stage` holds N(A) before it is reused for
# the RK sums, and `out` holds the endpoint stage before the final result, so
# no matrix application reads the buffer it writes.
function _cuda_bend_rk4ip_step!(out, field_w, propagator, cache, workspace, step)
    state = _cuda_mmgnlse_cp_state_workspace(workspace)
    if !cache.nonlinear_active
        _cuda_bend_apply!(state.stage, propagator, field_w)
        _cuda_bend_apply!(out, propagator, state.stage)
        return out
    end
    _cuda_bend_apply!(state.midpoint_base, propagator, field_w)
    _cuda_mmgnlse_cp_integrator_rhs!(state.stage, field_w, cache, workspace)
    _cuda_bend_apply!(state.k1, propagator, state.stage)
    state.stage .= state.midpoint_base .+ (step / 2) .* state.k1
    _cuda_mmgnlse_cp_integrator_rhs!(state.k2, state.stage, cache, workspace)
    state.stage .= state.midpoint_base .+ (step / 2) .* state.k2
    _cuda_mmgnlse_cp_integrator_rhs!(state.k3, state.stage, cache, workspace)
    state.stage .= state.midpoint_base .+ step .* state.k3
    _cuda_bend_apply!(out, propagator, state.stage)
    _cuda_mmgnlse_cp_integrator_rhs!(state.k4, out, cache, workspace)
    state.stage .= state.midpoint_base .+
                   (step / 6) .* (state.k1 .+ 2 .* state.k2 .+ 2 .* state.k3)
    _cuda_bend_apply!(out, propagator, state.stage)
    out .+= (step / 6) .* state.k4
    return out
end

# Least-recently-built device cache of propagators keyed by
# (kappa_x, kappa_y, rounded half step).
mutable struct _CUDABendPropagatorStore
    entries::Dict{NTuple{3,Float64},CUDA.CuArray{ComplexF64,3}}
    order::Vector{NTuple{3,Float64}}
    capacity::Int
    builds::Int
    hits::Int
    build_seconds::Float64
end

_CUDABendPropagatorStore(capacity::Integer) = _CUDABendPropagatorStore(
    Dict{NTuple{3,Float64},CUDA.CuArray{ComplexF64,3}}(),
    NTuple{3,Float64}[], max(1, Int(capacity)), 0, 0, 0.0)

# `build` returns the device propagator P[t, a, b].
function _cuda_bend_propagator!(store::_CUDABendPropagatorStore, key, build)
    if haskey(store.entries, key)
        store.hits += 1
        return store.entries[key]
    end
    while length(store.order) >= store.capacity
        CUDA.unsafe_free!(pop!(store.entries, popfirst!(store.order)))
    end
    store.builds += 1
    store.build_seconds += @elapsed begin
        device = build()
        CUDA.synchronize()
    end
    store.entries[key] = device
    push!(store.order, key)
    return device
end

# Host build with the CPU bend code, transposed frequency-first and uploaded.
function _cuda_bend_host_propagator(coupling, beta_slices, omega_raw, omega0,
                                    kappa_x, kappa_y, half_step)
    host = PulsePropagation._bend_half_propagator(
        coupling, beta_slices, omega_raw, omega0, kappa_x, kappa_y, half_step)
    return CUDA.CuArray(permutedims(view(host, :, :, :, 1), (3, 1, 2)))
end

function PulsePropagation._mmgnlse_solve_cuda_bend(
    initial_field::AbstractArray{<:Number,3},
    parameters::PulsePropagation.MMGNLSEParameters,
    dz::Real;
    bend::PulsePropagation.Macrobend,
    saveat=nothing,
    device=nothing,
    synchronize::Bool=true,
    backend::Symbol=:cuda,
    device_cache_entries::Integer=8,
    device_builder::Bool=true,
)
    CUDA.functional() || error(
        "CUDA.jl is available but no functional CUDA device was found.")
    device === nothing || CUDA.device!(device)
    parameters.S isa PulsePropagation.MMGNLSECPDecomposition &&
        parameters.S.metadata.layout == :spatial || throw(ArgumentError(
            "GPU macrobend coupling currently requires a spatial CP overlap."))
    size(initial_field, 3) == 1 || throw(ArgumentError(
        "GPU macrobend coupling currently supports one polarization."))
    step = Float64(dz)
    host_cache = PulsePropagation._mmgnlse_solver_cache(parameters)
    PulsePropagation._bend_validate(parameters, bend, host_cache)
    profile = PulsePropagation._bend_profile(parameters, bend)
    length_m = Float64(parameters.length)
    steps, saved = PulsePropagation._bend_step_grid(
        length_m, step, saveat, PulsePropagation.curvature_breakpoints(profile))
    curvatures = PulsePropagation._bend_step_curvatures(profile, steps)
    margins = [PulsePropagation._bend_neff_margin(bend.coupling, kappa...)
               for kappa in unique(curvatures) if !all(iszero, kappa)]
    worst = isempty(margins) ? NaN : minimum(margins)
    if isfinite(worst) && worst < 0
        @warn "A bent local mode falls below the bend-raised cladding index; " *
              "the guided-mode basis ignores this bend loss." worst
    end

    cp_optimization = _cuda_mmgnlse_cp_optimization(backend)
    gpu_cache = _cuda_mmgnlse_forward_cache(parameters, cp_optimization)
    initial_device = CUDA.CuArray(ComplexF64.(initial_field))
    nt, nm, np = size(initial_device)
    fields = CUDA.zeros(ComplexF64, nt, nm, np, length(saved))
    @views fields[:, :, :, 1] .= initial_device
    field_w = ifft(initial_device, 1)
    workspace = _cuda_mmgnlse_cp_precision_workspace(
        initial_device, gpu_cache, gpu_cache, :float64)
    beta_slices = PulsePropagation._bend_beta_slices(host_cache)
    omega0 = Float64(parameters.omega0)
    store = _CUDABendPropagatorStore(device_cache_entries)
    # cuSOLVER's batched Jacobi solver handles matrices up to 32 x 32.
    on_device = device_builder && nm <= 32
    operator = on_device ? _cuda_bend_operator(
        bend.coupling, beta_slices, host_cache.omega, omega0) : nothing
    tolerance = 32eps(Float64) * max(1.0, length_m)
    save_index = 2
    dense_steps = 0
    for index in 1:length(steps)-1
        z0, z1 = steps[index], steps[index + 1]
        kappa_x, kappa_y = curvatures[index]
        state = _cuda_mmgnlse_cp_state_workspace(workspace)
        if iszero(kappa_x) && iszero(kappa_y) && !bend.force_dense
            _cuda_mmgnlse_cp_rk4ip_step!(
                state.next_field, field_w, gpu_cache, gpu_cache, workspace, z0, z1)
        else
            h = z1 - z0
            key = (Float64(kappa_x), Float64(kappa_y), round(h / 2; sigdigits=13))
            propagator = _cuda_bend_propagator!(store, key, () -> on_device ?
                _cuda_bend_device_propagator(operator, key[1], key[2], h / 2) :
                _cuda_bend_host_propagator(bend.coupling, beta_slices,
                    host_cache.omega, omega0, key[1], key[2], h / 2))
            _cuda_bend_rk4ip_step!(state.next_field, field_w, propagator,
                                   gpu_cache, workspace, h)
            dense_steps += 1
        end
        field_w, state.next_field = state.next_field, field_w
        if save_index <= length(saved) && abs(z1 - saved[save_index]) <= tolerance
            state.field_t .= field_w
            state.fft_field! * state.field_t
            @views fields[:, :, :, save_index] .= state.field_t
            save_index += 1
        end
    end
    save_index == length(saved) + 1 ||
        error("Not every requested plane was saved.")
    synchronize && CUDA.synchronize()
    bend_record = (; bend.coupling, bend.profile, discretized_profile=profile,
                   step_curvature=curvatures, neff_margin=worst, dense_steps,
                   propagator_builds=store.builds, propagator_cache_hits=store.hits,
                   propagator_build_seconds=store.build_seconds,
                   propagator_builder=on_device ? :device : :host)
    for propagator in values(store.entries)
        CUDA.unsafe_free!(propagator)
    end
    return PulsePropagation.MMGNLSESolution(
        z=Float64.(saved), fields=Array(fields), parameters=parameters,
        initial_field=ComplexF64.(Array(initial_field)), dz=step,
        method=PulsePropagation.RK4IP(),
        cache=(backend, integration_z=Float64.(steps), core=host_cache,
               device=string(CUDA.device()), bend=bend_record))
end
