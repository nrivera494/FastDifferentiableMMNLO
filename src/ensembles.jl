# Ensembles: many trajectories of the same parameters, run in parallel threads.
#
# Each trajectory draws from its own random stream, derived from the ensemble
# seed and the trajectory index, so results do not depend on the number of
# threads or on scheduling. Workers own one RK4IP engine each (single-threaded
# FFTW, BLAS and nodal kernels while trajectories run in parallel).

"""
Integrate `field_w` (spectral, overwritten) over `steps`, saving planes.

`inject(field_w, plane, start, stop)` adds noise at `plane` (an index into
`steps`): the stop half of the step ending there and/or the start half of the
step beginning there. Saved planes see only the noise generated before them.
"""
function _engine_integrate!(saved_fields, field_w, next_w, engine::_RK4IPEngine,
                            steps, saved; save_initial::Bool=true, inject=nothing)
    length_m = Float64(engine.parameters.length)
    tolerance = 32eps(Float64) * max(1.0, length_m)
    nplanes = length(steps)
    # Plane 1 is the initial field; the caller may have stored it already.
    save_initial && (@views saved_fields[:, :, :, 1] .= fft(field_w, 1))
    inject === nothing || nplanes < 2 || inject(field_w, 1, true, false)
    save_index = 2
    for index in 1:nplanes-1
        z0, z1 = steps[index], steps[index + 1]
        _engine_step!(next_w, field_w, engine, z0, z1)
        field_w .= next_w
        plane = index + 1
        saving = save_index <= length(saved) && abs(z1 - saved[save_index]) <= tolerance
        inject === nothing ||
            inject(field_w, plane, !saving && plane < nplanes, true)
        if saving
            @views saved_fields[:, :, :, save_index] .= fft(field_w, 1)
            save_index += 1
            inject === nothing || plane == nplanes || inject(field_w, plane, true, false)
        end
    end
    save_index == length(saved) + 1 || error("Not every requested plane was saved.")
    return saved_fields
end

_trajectory_rng(seed::UInt64, trajectory::Integer) =
    Xoshiro(hash((seed, UInt64(trajectory), 0x6d6d676e6c7365)))

function _ensemble_seed(seed, rng)
    seed === nothing || seed isa Integer || throw(ArgumentError(
        "seed must be an integer or nothing."))
    seed === nothing || rng === nothing || throw(ArgumentError(
        "Supply at most one of seed and rng."))
    seed !== nothing && return UInt64(abs(seed))
    source = rng === nothing ? Random.default_rng() : rng
    source isa AbstractRNG || throw(ArgumentError("rng must be an AbstractRNG."))
    return rand(source, UInt64)
end

# Initial photon-bin noise δB = sqrt(F)/2 (ξ1 + iξ2) for one trajectory.
function _sample_trajectory_noise!(delta_b, fano, weights, rng)
    @inbounds for polarization in axes(delta_b, 3), mode in axes(delta_b, 2),
                  frequency in axes(delta_b, 1)
        if weights[frequency] > 0
            scale = sqrt(fano[frequency, mode, polarization]) / 2
            delta_b[frequency, mode, polarization] = scale * complex(randn(rng), randn(rng))
        else
            delta_b[frequency, mode, polarization] = 0
        end
    end
    return delta_b
end

function _ensemble_worker_count(parallel::Symbol, ntraj::Integer)
    parallel in (:auto, :trajectories, :serial) || throw(ArgumentError(
        "parallel must be :auto, :trajectories or :serial; got $(repr(parallel))."))
    parallel === :serial && return 1
    return max(1, min(Threads.nthreads(), ntraj))
end

"""
    solve_mmgnlse_stochastic(initial_field, parameters, dz, ntraj;
                             noise=1, seed=nothing, rng=nothing,
                             parallel=:auto, store=:fields, observables=(),
                             keep_input_noise=false, saveat=nothing,
                             precision=:float64, kwargs...)

Propagate `ntraj` trajectories whose initial fields carry complex Gaussian
noise in photon-bin coordinates, `δB = sqrt(F)/2 (ξ1 + iξ2)` (half a photon
of symmetrized variance for `F = 1`). `noise` is `F`: a scalar, or a
positional array over (frequency, mode, polarization). No distributed source
is added yet.

Trajectory `k` draws from its own stream derived from `seed` (or from one
draw of `rng`), so results are reproducible and independent of the thread
count. `parallel=:trajectories` runs trajectories on `Threads.nthreads()`
workers, each with single-threaded FFTW, BLAS and nodal kernels; `:serial`
runs them one at a time and lets each solve use its own threads; `:auto`
chooses `:trajectories` when there is more than one thread.

`store=:fields` keeps every saved plane (`saveat`) of every trajectory,
`:final` only the last plane, `:none` no fields. `observables` are evaluated
at every saved plane: `values[i, k, j]` is observable `i` at saved plane `k`
of trajectory `j`. `keep_input_noise=true` also returns the sampled `δB`.

RK4IP on the CPU uses the shared engine. Other methods, backends and options
(Tsit5, CUDA, bends, adaptive steps) run trajectories serially through
`solve_mmgnlse`.
"""
function solve_mmgnlse_stochastic(initial_field, parameters::MMGNLSEParameters,
                                  dz::Real, ntraj::Integer;
                                  noise_model::QuantumNoiseModel=QuantumNoiseModel(),
                                  noise=nothing, seed=nothing, rng=nothing,
                                  parallel::Symbol=:auto, store::Symbol=:fields,
                                  observables=(), keep_input_noise::Bool=false,
                                  saveat=nothing, precision::Symbol=:float64,
                                  method=RK4IP(), backend=:cpu, kwargs...)
    ntraj > 0 || throw(ArgumentError("ntraj must be positive."))
    store in (:fields, :final, :none) || throw(ArgumentError(
        "store must be :fields, :final or :none; got $(repr(store))."))
    store === :none && isempty(observables) && throw(ArgumentError(
        "store=:none keeps nothing; pass observables or another store."))
    master = _ensemble_seed(seed, rng)
    mean_field = _mmgnlse_validate_initial_field(initial_field, parameters)
    target = parameter_field_shape(parameters)
    # The v0 keyword `noise = F` means initial circular noise only.
    model = noise === nothing ? noise_model :
            QuantumNoiseModel(ExcessInput(noise), nothing, nothing, nothing)
    _validate_bath_rates(parameters, model)
    fano = _mmgnlse_noise_specification(_input_fano(model.input), target)
    weights = _mmgnlse_photon_weights(parameters)
    observables = Tuple(observables)
    engine_path = backend === :cpu && method isa RK4IP && isempty(kwargs)
    raman_on = _raman_bath_active(model.raman, parameters)
    distributed = _bath_active(model.loss, parameters.alpha) ||
                  _bath_active(model.gain, parameters.gain) || raman_on
    distributed && !engine_path && throw(ArgumentError(
        "Distributed quantum noise needs the CPU RK4IP engine; use method=RK4IP() " *
        "and backend=:cpu, or omit the reservoirs in noise_model."))
    nworkers = engine_path ? _ensemble_worker_count(parallel, ntraj) : 1

    step = Float64(dz)
    isfinite(step) && step > 0 || throw(ArgumentError("dz must be finite and positive."))
    targets, every_step = _mmgnlse_save_targets(parameters.length, saveat)
    steps, saved = _mmgnlse_step_grid(parameters.length, step, targets, every_step)
    nt, nm, np = target
    nsaved = length(saved)
    T = engine_path ? _mmgnlse_precision_type(precision) : Float64
    kept_planes = store === :final ? 1 : nsaved
    fields = store === :none ? nothing :
             Array{Complex{T}}(undef, nt, nm, np, kept_planes, ntraj)
    values = isempty(observables) ? nothing :
             Array{Float64}(undef, length(observables), nsaved, ntraj)
    input_noise = keep_input_noise ? zeros(ComplexF64, nt, nm, np, ntraj) : nothing

    context = (; parameters, mean_field, fano, weights, master, steps, saved, step,
               store, observables, fields, values, input_noise, ntraj, nworkers,
               model, distributed, raman_on,
               raw_weights=_unshifted_photon_weights(parameters))
    if !engine_path
        _ensemble_serial_generic!(context, method, backend, saveat, kwargs)
    elseif nworkers == 1
        _ensemble_worker!(context, _RK4IPEngine(parameters, T), 1)
    else
        fftw_threads = FFTW.get_num_threads()
        blas_threads = BLAS.get_num_threads()
        FFTW.set_num_threads(1)
        BLAS.set_num_threads(1)
        try
            engines = [_RK4IPEngine(parameters, T; threads=1) for _ in 1:nworkers]
            Threads.@threads :static for worker in 1:nworkers
                _ensemble_worker!(context, engines[worker], worker)
            end
        finally
            FFTW.set_num_threads(fftw_threads)
            BLAS.set_num_threads(blas_threads)
        end
    end

    return MMGNLSEStochasticSolution(
        z=Float64.(store === :final ? saved[end:end] : saved), fields=fields,
        parameters=parameters,
        noise=(model=model, fano=fano, weights=weights, seed=master,
               photon_noise=input_noise, workers=nworkers, store=store),
        values=values, observables=observables)
end

# Store one trajectory's saved planes, observable values and input noise.
function _ensemble_record!(context, trajectory, solution_fields, delta_b)
    if context.fields !== nothing
        if context.store === :final
            @views context.fields[:, :, :, 1, trajectory] .= solution_fields[:, :, :, end]
        else
            @views context.fields[:, :, :, :, trajectory] .= solution_fields
        end
    end
    if context.values !== nothing
        solution = MMGNLSESolution(; z=Float64.(context.saved), fields=solution_fields,
            parameters=context.parameters, initial_field=context.mean_field,
            dz=context.step, method=RK4IP())
        for (k, z) in enumerate(context.saved),
            (i, observable) in enumerate(context.observables)
            context.values[i, k, trajectory] = value(observable, solution; z)
        end
    end
    context.input_noise === nothing ||
        (@views context.input_noise[:, :, :, trajectory] .= delta_b)
    return nothing
end

# Trajectories worker, worker + nworkers, ... on one engine.
function _ensemble_worker!(context, engine::_RK4IPEngine{T}, worker::Int) where {T}
    nt, nm, np = size(context.mean_field)
    field_w = zeros(Complex{T}, nt, nm, np)
    next_w = similar(field_w)
    traj_fields = Array{Complex{T}}(undef, nt, nm, np, length(context.saved))
    delta_b = zeros(ComplexF64, nt, nm, np)
    amplitude = zeros(Float64, nt, nm, np)
    cache = Dict{NTuple{4,Float64},Array{Float64,3}}()
    constant = size(context.parameters.alpha, 4) == 1 &&
               size(context.parameters.gain, 4) == 1
    linear_on = _bath_active(context.model.loss, context.parameters.alpha) ||
                _bath_active(context.model.gain, context.parameters.gain)
    bath = context.raman_on ?
           _RamanBathWorkspace(context.parameters, context.model.raman, T) : nothing
    steps = context.steps
    for trajectory in worker:context.nworkers:context.ntraj
        rng = _trajectory_rng(context.master, trajectory)
        _sample_trajectory_noise!(delta_b, context.fano, context.weights, rng)
        noisy = _mmgnlse_add_photon_noise(context.mean_field, delta_b, context.weights)
        field_w .= ifft(Complex{T}.(noisy), 1)
        inject! = !context.distributed ? nothing : function (state, plane, start, stop)
            if linear_on
                before = stop && plane > 1 ? steps[plane] - steps[plane-1] : 0.0
                after = start && plane < length(steps) ? steps[plane+1] - steps[plane] : 0.0
                key = (before, after, Float64(start), Float64(stop))
                local_amplitude = constant ? get(cache, key, nothing) : nothing
                if local_amplitude === nothing
                    _linear_bath_amplitude!(amplitude, context.parameters, context.model,
                                            context.raw_weights, steps, plane, start, stop)
                    constant && (cache[key] = copy(amplitude))
                    local_amplitude = amplitude
                end
                _inject_linear_noise!(state, local_amplitude, rng)
            end
            if bath !== nothing
                h = _raman_plane_step(steps, plane, start, stop)
                if h > 0
                    _sample_raman_bath!(bath, context.parameters, h, rng)
                    _raman_cayley!(state, bath, engine.cache.nonlinear_prefactor)
                end
            end
        end
        _engine_integrate!(traj_fields, field_w, next_w, engine, steps,
                           context.saved; inject=inject!)
        _ensemble_record!(context, trajectory, traj_fields, delta_b)
    end
    return nothing
end

# Other methods and backends: trajectories one at a time through solve_mmgnlse.
function _ensemble_serial_generic!(context, method, backend, saveat, kwargs)
    nt, nm, np = size(context.mean_field)
    delta_b = zeros(ComplexF64, nt, nm, np)
    for trajectory in 1:context.ntraj
        _sample_trajectory_noise!(delta_b, context.fano, context.weights,
                                  _trajectory_rng(context.master, trajectory))
        noisy = _mmgnlse_add_photon_noise(context.mean_field, delta_b, context.weights)
        solution = solve_mmgnlse(noisy, context.parameters, context.step; saveat, method,
                                 backend, kwargs...)
        solution.z == context.saved || error("Unexpected saved planes in a trajectory.")
        _ensemble_record!(context, trajectory, solution.fields, delta_b)
    end
    return nothing
end
