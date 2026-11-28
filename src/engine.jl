# In-place RK4IP engine shared by the forward solver and the discrete adjoint.
#
# The engine owns the stage buffers and the half-step linear propagators and
# calls a nonlinear evaluator for N(A) = prefactor .* ifft(cubic(fft(A))) and
# for its vector-Jacobian product. Evaluators:
#
#   _TensorEvaluator    any overlap (dense, component, CP) through the reference
#                       contractions; allocating; the fallback and the VJP
#                       reference.
#   _DenseEvaluator     dense spatial overlaps as pair-channel GEMMs, with VJP.
#   _ScalarCPEvaluator  the dedicated Float64 scalar CP kernels (general,
#                       tied symmetric, separable HG); forward only, so its VJP
#                       falls back to the tensor contractions.
#
# The arithmetic of one step is that of `_mmgnlse_rk4ip_step`, so results
# agree with it to rounding. Loss and gain enter only the linear propagators,
# so every evaluator handles them.

abstract type _AbstractNonlinearEvaluator end

struct _TensorEvaluator <: _AbstractNonlinearEvaluator end

struct _ScalarCPEvaluator{W} <: _AbstractNonlinearEvaluator
    workspace::W
end

function _evaluate_nonlinear!(out, field_w, ::_TensorEvaluator, parameters, cache)
    out .= _mmgnlse_nonlinear_spectral(field_w, parameters, cache)
    return out
end

function _evaluate_nonlinear!(out, field_w, evaluator::_ScalarCPEvaluator,
                              parameters, cache)
    nt, nm = size(field_w, 1), size(field_w, 2)
    _mmgnlse_scalar_cp_nonlinear!(reshape(out, nt, nm), reshape(field_w, nt, nm),
                                  cache, evaluator.workspace)
    return out
end

function _evaluate_nonlinear_vjp!(out, field_w, cotangent_w,
                                  ::_AbstractNonlinearEvaluator, parameters, cache)
    out .= _mmgnlse_nonlinear_spectral_vjp(field_w, cotangent_w, parameters, cache)
    return out
end

_evaluator_kind(::_TensorEvaluator) = :tensor
_evaluator_kind(evaluator::_ScalarCPEvaluator) =
    Symbol(:scalar_cp_, _mmgnlse_scalar_cp_kernel_kind(evaluator.workspace))

function _select_evaluator(parameters, cache, nt::Int, nm::Int, np::Int;
                           threads=nothing)
    T = _mmgnlse_cache_precision(cache)
    overlap = _mmgnlse_cache_overlap(cache, parameters)
    if overlap isa NodalOverlap
        if _stream_eligible(overlap, parameters, np)
            nchunks = threads === nothing ? _stream_default_chunks(nt, 32) :
                      max(1, Int(threads))
            return _StreamingNodalEvaluator(overlap, cache, parameters, nt; nchunks)
        end
        return _NodalEvaluator(overlap, cache, nt, np)
    end
    overlap isa VectorNodalOverlap && return _VectorNodalEvaluator(overlap, cache, nt, np)
    overlap isa SpatialOverlap && return _DenseEvaluator(overlap, cache, nt, np)
    S = parameters.S
    if T === Float64 && np == 1 && S isa MMGNLSECPDecomposition &&
       S.metadata.layout == :spatial
        return _ScalarCPEvaluator(_mmgnlse_scalar_cp_workspace(S, nt, nm))
    end
    return _TensorEvaluator()
end

_profile_is_z_constant(profile) = size(profile, 4) == 1

mutable struct _RK4IPEngine{T,E,P,C,A<:AbstractArray{Complex{T},3}}
    parameters::P
    cache::C
    evaluator::E
    to_midpoint::A
    from_midpoint::A
    midpoint_base::A
    k1::A
    k2::A
    k3::A
    k4::A
    stage2::A
    stage3::A
    stage4::A
    bar_midpoint::A
    bar_k1::A
    bar_k2::A
    bar_k3::A
    bar_stage::A
    scratch::A
    constant_profiles::Bool
    cached_step::Float64
end

function _RK4IPEngine(parameters, ::Type{T}=Float64;
                      cache=_mmgnlse_solver_cache(parameters, T),
                      evaluator=nothing, threads=nothing) where {T<:AbstractFloat}
    nt, nm, np = _mmgnlse_public_shape(parameters)
    evaluator = something(evaluator,
                          _select_evaluator(parameters, cache, nt, nm, np; threads))
    buffer() = zeros(Complex{T}, nt, nm, np)
    buffers = ntuple(_ -> buffer(), 16)
    constant = _profile_is_z_constant(parameters.alpha) &&
               _profile_is_z_constant(parameters.gain)
    return _RK4IPEngine{T,typeof(evaluator),typeof(parameters),typeof(cache),
                        Array{Complex{T},3}}(
        parameters, cache, evaluator, buffers..., constant, NaN)
end

# Linear propagators z0 -> midpoint and midpoint -> z1, reused while the step
# length is unchanged and loss/gain do not vary along z.
function _engine_propagators!(engine::_RK4IPEngine, z0, z1)
    step = Float64(z1 - z0)
    engine.constant_profiles && engine.cached_step == step &&
        return engine.to_midpoint, engine.from_midpoint
    midpoint = (z0 + z1) / 2
    engine.to_midpoint .= _mmgnlse_linear_propagator(
        engine.parameters, z0, midpoint, engine.cache)
    engine.from_midpoint .= _mmgnlse_linear_propagator(
        engine.parameters, midpoint, z1, engine.cache)
    engine.cached_step = engine.constant_profiles ? step : NaN
    return engine.to_midpoint, engine.from_midpoint
end

_engine_nonlinear!(out, field, engine) = _evaluate_nonlinear!(
    out, field, engine.evaluator, engine.parameters, engine.cache)
_engine_nonlinear_vjp!(out, field, cotangent, engine) = _evaluate_nonlinear_vjp!(
    out, field, cotangent, engine.evaluator, engine.parameters, engine.cache)

"""One RK4IP step `field_w(z0) -> out(z1)`; `out` may not alias `field_w`."""
function _engine_step!(out, field_w, engine::_RK4IPEngine{T}, z0, z1) where {T}
    to_midpoint, from_midpoint = _engine_propagators!(engine, z0, z1)
    if !engine.cache.nonlinear_active
        out .= from_midpoint .* (to_midpoint .* field_w)
        return out
    end
    step = T(z1 - z0)
    base, stage = engine.midpoint_base, engine.stage2
    k1, k2, k3, k4 = engine.k1, engine.k2, engine.k3, engine.k4
    base .= to_midpoint .* field_w
    _engine_nonlinear!(k1, field_w, engine)
    k1 .*= to_midpoint
    stage .= base .+ step / 2 .* k1
    _engine_nonlinear!(k2, stage, engine)
    stage .= base .+ step / 2 .* k2
    _engine_nonlinear!(k3, stage, engine)
    stage .= from_midpoint .* (base .+ step .* k3)
    _engine_nonlinear!(k4, stage, engine)
    out .= from_midpoint .* (base .+ step / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3)) .+
           step / 6 .* k4
    return out
end

"""
Pull `lambda_next` back through one RK4IP step from `field_w` at z0. Writes the
cotangent at z0 into `out`, which may alias `lambda_next` but not `field_w`.

With `operator_bar`, also accumulate the cotangent of the linear operator
`D = beta_operator + (gain - alpha)/2` (each half-step propagator is
`exp(D h/2)`); with `n2_bar` (a `Ref`), the cotangent of `n2`, which costs one
extra nonlinear evaluation.
"""
function _engine_step_vjp!(out, field_w, lambda_next, engine::_RK4IPEngine{T},
                           z0, z1, operator_bar=nothing, n2_bar=nothing) where {T}
    to_midpoint, from_midpoint = _engine_propagators!(engine, z0, z1)
    if !engine.cache.nonlinear_active
        operator_bar === nothing || (operator_bar .+= (z1 - z0) .*
            conj.(from_midpoint .* to_midpoint .* field_w) .* lambda_next)
        out .= conj.(from_midpoint .* to_midpoint) .* lambda_next
        return out
    end
    step = T(z1 - z0)
    base, k1, k2, k3 = engine.midpoint_base, engine.k1, engine.k2, engine.k3
    stage2, stage3, stage4 = engine.stage2, engine.stage3, engine.stage4
    bar_base, bar_k1, bar_k2, bar_k3 =
        engine.bar_midpoint, engine.bar_k1, engine.bar_k2, engine.bar_k3
    bar_stage, scratch = engine.bar_stage, engine.scratch

    # Replay the stages of this step.
    base .= to_midpoint .* field_w
    _engine_nonlinear!(k1, field_w, engine)
    k1 .*= to_midpoint
    stage2 .= base .+ (step / 2) .* k1
    _engine_nonlinear!(k2, stage2, engine)
    stage3 .= base .+ (step / 2) .* k2
    _engine_nonlinear!(k3, stage3, engine)
    stage4 .= from_midpoint .* (base .+ step .* k3)

    bar_base .= conj.(from_midpoint) .* lambda_next
    bar_k1 .= (step / 6) .* bar_base
    bar_k2 .= (step / 3) .* bar_base
    bar_k3 .= (step / 3) .* bar_base

    half = step / 2
    if operator_bar !== nothing
        # out = P2 ⊙ (base + h/6 (k1 + 2k2 + 2k3)) + ...
        operator_bar .+= half .* conj.(from_midpoint .* (base .+ (step / 6) .*
                                       (k1 .+ 2 .* k2 .+ 2 .* k3))) .* lambda_next
    end
    if n2_bar !== nothing
        _engine_nonlinear!(scratch, stage4, engine)          # k4
        n2_bar[] += 2 * (step / 6) * real(dot(lambda_next, scratch))
    end
    scratch .= (step / 6) .* lambda_next
    _engine_nonlinear_vjp!(bar_stage, stage4, scratch, engine)
    operator_bar === nothing || (operator_bar .+= half .* conj.(stage4) .* bar_stage)
    bar_base .+= conj.(from_midpoint) .* bar_stage
    bar_k3 .+= step .* conj.(from_midpoint) .* bar_stage

    _engine_nonlinear_vjp!(bar_stage, stage3, bar_k3, engine)
    bar_base .+= bar_stage
    bar_k2 .+= (step / 2) .* bar_stage

    _engine_nonlinear_vjp!(bar_stage, stage2, bar_k2, engine)
    bar_base .+= bar_stage
    bar_k1 .+= (step / 2) .* bar_stage

    if operator_bar !== nothing
        # base = P1 ⊙ u and k1 = P1 ⊙ N(u).
        operator_bar .+= half .* (conj.(base) .* bar_base .+ conj.(k1) .* bar_k1)
    end
    if n2_bar !== nothing
        n2_bar[] += 2 * real(dot(bar_k1, k1) + dot(bar_k2, k2) + dot(bar_k3, k3))
    end
    scratch .= conj.(to_midpoint) .* bar_k1
    _engine_nonlinear_vjp!(out, field_w, scratch, engine)
    out .+= conj.(to_midpoint) .* bar_base
    return out
end
