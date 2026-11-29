# Worked examples

Each example is a complete script: copy it into a file or the REPL of an
environment that has `PulsePropagation` (example 8 also uses `FFTW`) and run
it with threads, `julia -t auto`. The scripts print their key numbers; each
output block is what the script printed on an M5 MacBook Pro with 4 threads,
with its run time. A second, shorter script draws the example's figure from
its variables with PyPlot (matplotlib); run it after the example. The
notebooks' environment, `example_notebooks/Project.toml`, has both packages.
`docs/run_examples.jl` runs the examples and draws the figures (section 10 of
the reference), so they stay in step with the package. Where an example
mirrors one of the notebooks in `example_notebooks/`, the notebook is named;
the notebooks add comparisons with published data.

## 1. Soliton self-frequency shift in single-mode fiber

The smallest useful setup: one mode, your own dispersion and effective area
instead of a mode solver, and a hand-made input field. A 100 fs fundamental
soliton in SMF-28 shifts to longer wavelengths through intrapulse Raman
scattering.

```julia
using PulsePropagation, Printf
c = 2.99792458e-4                      # speed of light (m/ps)
λ0 = 1550e-9; ω0 = 2π * c / λ0          # carrier wavelength (m) and frequency (rad/ps)
grid = TimeGrid(2^12, 10.0)             # 4,096 points over 10 ps (2.4 fs spacing)
domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)

# SMF-28-like fiber: β2 = -21.7 ps²/km, β3 = 0.127 ps³/km, Aeff = 80 µm²
β2, β3, Aeff = -21.7e-3, 0.127e-3, 80e-12
silica = Silica()                       # n2 = 2.3e-20 m²/W and the anisotropic Raman model
parameters = MMGNLSEParameters(domain; length=5.0,
    beta=TaylorBeta(reshape([0.0, 0.0, β2, β3], :, 1)),   # orders 0 to 3, one mode
    S=1 / Aeff, n2=silica.n2, omega0=ω0, raman=silica.raman)

# Fundamental soliton with a 100 fs intensity FWHM
γ = silica.n2 * ω0 / (c * Aeff)         # nonlinear coefficient, 1/(W m)
T0 = 0.100 / (2acosh(sqrt(2)))
P0 = abs(β2) / (γ * T0^2)
A0 = reshape(ComplexF64.(sqrt(P0) .* sech.(time_axis(grid) ./ T0)), :, 1, 1)

solution = solve_mmgnlse(A0, parameters, 1e-3; saveat=1.0)
@printf("peak power %.0f W, energy %.0f pJ\n", P0, 1e3 * sum(modal_energy(solution; z=0.0)))
for z in solution.z
    Ω = value(SpectralCentroid(), solution; z)           # mean frequency offset (rad/ps)
    @printf("z = %.0f m: mean wavelength %.1f nm\n", z, 1e9 * 2π * c / (ω0 + Ω))
end
spectra = abs2.(get_spectral_field(solution; z=:all))   # (frequency, mode, pol., z)
λ = wavelength_axis(grid, ω0)                           # plot spectra[:, 1, 1, k] vs λ
```

Output (2 s):

```text
peak power 5786 W, energy 656 pJ
z = 0 m: mean wavelength 1550.0 nm
z = 1 m: mean wavelength 1554.1 nm
z = 2 m: mean wavelength 1558.0 nm
z = 3 m: mean wavelength 1561.6 nm
z = 4 m: mean wavelength 1565.1 nm
z = 5 m: mean wavelength 1568.4 nm
```

Figure (PyPlot):

```julia
using PyPlot
power = abs2.(get_temporal_field(solution; z=:all))       # (time, mode, pol., z) in W
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
for (k, z) in enumerate(solution.z)
    left.plot(1e9 .* λ, 10log10.(spectra[:, 1, 1, k] ./ maximum(spectra)),
              label="$(round(Int, z)) m")
    right.plot(time_axis(grid), 1e-3 .* power[:, 1, 1, k])
end
left.set(xlim=(1450, 1700), ylim=(-40, 3), xlabel="wavelength (nm)", ylabel="spectrum (dB)")
left.legend()
right.set(xlim=(-0.5, 1.5), xlabel="time (ps)", ylabel="power (kW)")
savefig("soliton_shift.png")
```

![Spectrum and power of the shifting soliton](figures/soliton_shift.png)

*Spectrum (left) and power (right) of the soliton every metre. The spectrum moves to longer wavelengths, and the pulse, slowed down by the anomalous dispersion, falls behind the frame that moves with the group velocity at 1550 nm.*

The initial rate, 4.1 nm per metre, corresponds to $T_R \approx 2.9$ fs in
Gordon's formula $d\Omega/dz = -8 T_R |\beta_2| / (15 T_0^4)$; the shift slows
down as the soliton moves to longer wavelengths.

## 2. A few-mode graded-index fiber

`compute_fiber_properties` solves the modes, fits the dispersion and builds
the overlap; `MMGNLSEParameters(domain, props; length)` takes everything from
it. A 50 µm graded-index core (OM4-type) with ten Hermite–Gauss modes, six of
them launched with random phases. The example then reads modal energies, the
photon spectrum and the beam profile, and saves the solution to disk.
Notebook: `om4_1030`.

```julia
using PulsePropagation, Printf, Random
grid = TimeGrid(2^12, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
props = compute_fiber_properties(fiber, Silica(), 10)            # 10 Hermite–Gauss modes
println("overlap: ", props.config.overlap.representation)       # dense S for 10 GRIN modes

parameters = MMGNLSEParameters(domain, props; length=0.5)
Random.seed!(1)
coefficients = zeros(ComplexF64, 10)
coefficients[1:6] .= cis.(2π .* rand(6))                         # six modes, random phases
A0 = gaussian_pulse(domain, 10; peak_power=200e3, fwhm=0.2, coefficients)
seconds = @elapsed solution = solve_mmgnlse(A0, parameters, 2.5e-4; saveat=0.1)

E = modal_energy(solution)[:, 1]                                 # nJ per mode at the output
@printf("%d steps in %.1f s; %.1f nJ, %.0f %% in mode 1\n",
        2000, seconds, sum(E), 100E[1] / sum(E))
photons = photon_spectrum(solution; sum_modes=true)[:, 1, 1]     # photons per frequency bin
beam = get_spectrally_summed_spatial_intensity(solution, props)  # (x, y) beam profile
x, y = mode_grid(props)

file = joinpath(mktempdir(), "grin.jld2")
save_mmgnlse_solution(file, solution)            # JLD2 data + checksummed TOML
restored = load_mmgnlse_solution(file)
same = get_spectral_field(restored) == get_spectral_field(solution)
println("restored solution identical: ", same)
```

Output (44 s):

```text
overlap: dense
2000 steps in 39.7 s; 42.7 nJ, 23 % in mode 1
restored solution identical: true
```

Figure (PyPlot):

```julia
using PyPlot
E0 = modal_energy(solution; z=:initial)[:, 1]                    # input energies (nJ)
labels = ["HG$(l.nx)$(l.ny)" for l in props.modes.labels]
λ = 1e9 .* wavelength_axis(grid, props.omega0)                   # nm
fig, ax = subplots(1, 3, figsize=(6.5, 2.3), layout="constrained")
ax[1].bar((1:10) .- 0.2, E0 ./ sum(E0); width=0.4, label="input")
ax[1].bar((1:10) .+ 0.2, E ./ sum(E); width=0.4, label="output")
ax[1].set_xticks(1:10, labels, rotation=90)
ax[1].set(ylabel="energy fraction")
ax[1].legend()
ax[2].plot(λ, 10log10.(photons ./ maximum(photons)))
ax[2].set(xlim=(880, 1280), ylim=(-50, 3), xlabel="wavelength (nm)", ylabel="spectrum (dB)")
ax[3].imshow(permutedims(beam), extent=1e6 .* (x[1], x[end], y[1], y[end]), origin="lower",
             cmap="magma")                                       # imshow takes (y, x)
ax[3].set(xlabel="x (µm)", ylabel="y (µm)")
savefig("grin_modes.png")
```

![Modal energies, spectrum and near field](figures/grin_modes.png)

*Energy fraction of each mode at the input and the output (left), the output spectrum summed over the modes (centre) and the output near field (right).*

The launch puts a sixth of the energy in each of the six modes; after 0.5 m
the fundamental mode holds 23 %.

## 3. Hundreds of modes on a laptop

Beyond 10 graded-index modes the default overlap is the exact Gauss–Hermite
quadrature (`NodalOverlap`): Kerr and Raman terms are evaluated at the
quadrature nodes, streamed over time blocks with threads, with memory linear
in the mode count. Single precision halves memory and time. This script runs
105 modes for 1 cm; `groups = 45` gives the 1,035-mode benchmark. Notebooks:
`cpu_versions/manymode_prop_cpu` (1,035 modes, 1 m) and
`cpu_versions/stochastic_example_cpu` (105 modes).

```julia
using PulsePropagation, Printf
groups = 14                                   # 14 mode groups = 105 modes
M = groups * (groups + 1) ÷ 2
grid = TimeGrid(2^12, 20.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = GRIN(; lambda0=1550e-9, core_radius=52.5e-6, NA=0.275)
props = compute_fiber_properties(fiber, Silica(), M; beta_order=3)
println(props.S)                              # exact Gauss–Hermite quadrature

coefficients = zeros(ComplexF64, M)
coefficients[1:20] .= 1                       # equal launch into the first 20 modes
A0 = gaussian_pulse(domain, M; peak_power=3e5, fwhm=0.25, coefficients)
dz, L = 50e-6, 0.01
warmup = MMGNLSEParameters(domain, props; length=dz)          # one step, to compile
solve_mmgnlse(A0, warmup, dz; precision=:float32)
parameters = MMGNLSEParameters(domain, props; length=L)
seconds = @elapsed solution = solve_mmgnlse(A0, parameters, dz; precision=:float32)
@printf("%d modes, %d steps: %.1f s (%.0f ms per step on %d threads)\n",
        M, round(Int, L / dz), seconds, 1e3 * seconds * dz / L, Threads.nthreads())
energy_ratio = sum(abs2, get_temporal_field(solution)) / sum(abs2, A0)
@printf("output/input energy %.6f\n", energy_ratio)
```

Output (8 s):

```text
NodalOverlap(105 modes, 729 nodes, exact, GRIN Hermite-Gauss, order 27)
105 modes, 200 steps: 4.8 s (24 ms per step on 4 threads)
output/input energy 0.999925
```

Figure (PyPlot):

```julia
using PyPlot
λ = 1e9 .* wavelength_axis(grid, props.omega0)                   # nm
x, y = mode_grid(props)
fig, ax = subplots(1, 3, figsize=(6.5, 2.2), layout="constrained")
for (k, z) in enumerate(solution.z)                              # input and output
    name = k == 1 ? "input" : "after 1 cm"
    photons = photon_spectrum(solution; z, sum_modes=true)[:, 1, 1]
    ax[1].plot(λ, 10log10.(photons ./ maximum(photons)), label=name)
    beam = get_spectrally_summed_spatial_intensity(solution, props; z)
    ax[k + 1].imshow(permutedims(beam), extent=1e6 .* (x[1], x[end], y[1], y[end]),
                     origin="lower", cmap="magma")               # imshow takes (y, x)
    ax[k + 1].set(xlim=(-40, 40), ylim=(-40, 40), xlabel="x (µm)", title=name)
end
ax[1].set(xlim=(1450, 1640), ylim=(-50, 3), xlabel="wavelength (nm)",
          ylabel="spectrum (dB)")
ax[1].legend(loc="upper left")
ax[2].set_ylabel("y (µm)")
savefig("many_modes.png")
```

![Spectrum and near fields of the 105-mode run](figures/many_modes.png)

*Spectrum summed over the 105 modes (left) and the near field at the input (centre) and after 1 cm (right).*

The 27 × 27 Gauss–Hermite nodes integrate the Kerr and Raman overlaps of
these 105 modes exactly. The energy drops by 7.5e-5 because Raman
scattering moves photons to lower frequencies; the photon number is
conserved. With 45 groups (1,035 modes) the notebook propagates 1 m in about
1.3 h on an M5 MacBook Pro.

## 4. Birefringence and nonlinear polarization rotation

With the `:polarization` degree of freedom each mode has x and y components,
coupled by the isotropic Kerr and anisotropic Raman terms
(`polarization=:linear`). Here one mode of a single-mode fiber gets a linear
birefringence through its β0, with a beat length of 1 m. A pulse launched at
22.5° returns to its input polarization after one beat length at low power;
at high power the nonlinear phase rotates it, and part of it passes a
polarizer crossed with the input — the mechanism of nonlinear polarization
evolution in mode-locked lasers. Notebook: `birefringent_mm_soliton`
(two modes with tabulated birefringent β).

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^11, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space, :polarization), grid)
fiber = StepIndex(; lambda0=1550e-9, core_radius=4.1e-6, NA=0.12)   # single-mode fiber
props = compute_fiber_properties(fiber, Silica(), 1; polarization=:linear)

LB = 1.0                                         # polarization beat length (m)
beta = repeat(props.beta.coefficients, 1, 1, 2)  # (order, mode, polarization)
beta[1, 1, 2] += 2π / LB                         # y is ahead of x by 2π/LB per metre
parameters = MMGNLSEParameters(domain; length=LB, beta=TaylorBeta(beta), S=props.S,
                               n2=props.n2, omega0=props.omega0, raman=props.raman)

θ = π / 8                                        # launch at 22.5° from x
for P in (1.0, 1000.0, 2000.0, 4000.0)
    A0 = gaussian_pulse(domain, 1; peak_power=P, fwhm=1.0, coefficients=[cos(θ) sin(θ)])
    A = get_temporal_field(solve_mmgnlse(A0, parameters, 1e-3))
    crossed = -sin(θ) .* A[:, 1, 1] .+ cos(θ) .* A[:, 1, 2]     # polarizer at θ + 90°
    passed = sum(abs2, crossed) / sum(abs2, A)
    @printf("peak power %5.0f W: %.4f of the energy passes\n", P, passed)
end
```

Output (4 s):

```text
peak power     1 W: 0.0000 of the energy passes
peak power  1000 W: 0.0043 of the energy passes
peak power  2000 W: 0.0184 of the energy passes
peak power  4000 W: 0.0783 of the energy passes
```

Figure (PyPlot):

```julia
using PyPlot
function polarizer(P)                 # energy fraction and power behind the polarizer
    A0 = gaussian_pulse(domain, 1; peak_power=P, fwhm=1.0, coefficients=[cos(θ) sin(θ)])
    A = get_temporal_field(solve_mmgnlse(A0, parameters, 1e-3))
    crossed = -sin(θ) .* A[:, 1, 1] .+ cos(θ) .* A[:, 1, 2]
    return sum(abs2, crossed) / sum(abs2, A), abs2.(crossed)
end
powers = 500.0:500.0:8000.0
results = Dict(P => polarizer(P) for P in powers)
t = time_axis(grid)
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
left.plot(1e-3 .* powers, [results[P][1] for P in powers], "o-", ms=3)
left.set(xlabel="peak power (kW)", ylabel="energy fraction passed")
right.plot(t, exp.(-4log(2) .* t .^ 2), "k--", lw=0.8, label="input")
for P in (2000.0, 4000.0, 6000.0)
    passed = results[P][2]
    right.plot(t, passed ./ maximum(passed), label="$(round(Int, P / 1000)) kW")
end
right.set(xlim=(-1.5, 1.5), xlabel="time (ps)", ylabel="passed power (normalized)")
right.legend()
savefig("polarization_rotation.png")
```

![Transmission through the crossed polarizer](figures/polarization_rotation.png)

*Energy fraction behind the crossed polarizer against peak power (left): it grows as the square of the power at first and peaks near 7 kW, where the rotation at the pulse peak overshoots the best angle. The transmitted pulse (right) is shorter than the input because the peak of the pulse rotates most.*

The transmitted fraction grows as the square of the power, as expected for a
rotation proportional to the nonlinear phase.

## 5. A custom index profile

`IndexProfile` takes a sampled profile (or a callable `n(x, y, λ)`) on a
uniform grid; modes come from a finite-difference solver at every dispersion
sample. Real graded-index fibers often have a dip in the index at the core
centre, left by the preform collapse. The example compares the modal group
delays of an ideal parabolic core with those of the same core with a 2e-3
dip.

```julia
using PulsePropagation, Printf
λ0, a, NA = 1030e-9, 25e-6, 0.2
n_clad = sqrt(silica_refractive_index(λ0)^2 - NA^2)
function index(x, y; dip=2e-3)
    r = hypot(x, y)
    r >= a && return n_clad
    return sqrt(n_clad^2 + NA^2 * (1 - (r / a)^2)) - dip * exp(-(r / 1.5e-6)^2)
end
x = y = collect(range(-40e-6, 40e-6; length=129))
solved = Dict()                                   # dip => fiber properties
for dip in (0.0, 2e-3)
    profile = IndexProfile(x, y, [index(xi, yj; dip) for yj in y, xi in x]; lambda0=λ0)
    props = solved[dip] = compute_fiber_properties(profile, Silica(), 6)
    delays = 1e3 .* (props.beta.coefficients[2, :] .- props.beta.coefficients[2, 1])
    @printf("dip %.0e: group delays relative to mode 1 (fs/m) %s\n", dip,
            join(round.(delays; digits=1), ", "))
end
```

Output (7 s):

```text
dip 0e+00: group delays relative to mode 1 (fs/m) 0.0, 36.4, 36.4, 82.0, 82.0, 74.8
dip 2e-03: group delays relative to mode 1 (fs/m) 0.0, 786.6, 786.6, 974.1, 967.1, 142.6
```

Figure (PyPlot):

```julia
using PyPlot
xs = range(-30e-6, 30e-6; length=601)
middle = (length(y) + 1) ÷ 2                                     # the row y = 0
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.4), layout="constrained")
for (dip, style) in ((0.0, "-"), (2e-3, "--"))
    left.plot(1e6 .* xs, [index(xi, 0.0; dip) - n_clad for xi in xs], "k" * style,
              label="dip $dip")
    fields = solved[dip].modes.fields                            # (y, x, mode)
    # of modes 4 to 6 (LP02 and the LP21 pair), LP02 is the one bright at the centre
    lp02 = 3 + argmax([abs2(fields[middle, middle, k]) for k in 4:6])
    for (k, name, color) in ((1, "LP01", "C0"), (lp02, "LP02", "C1"))
        right.plot(1e6 .* x, 1e-12 .* abs2.(fields[middle, :, k]), style, color=color,
                   label=(dip == 0 ? name : nothing))
    end
end
left.set(xlim=(-30, 30), xlabel="x (µm)", ylabel="n − n_clad")
left.legend()
right.set(xlim=(-20, 20), xlabel="x (µm)", ylabel="|f|² on y = 0 (µm⁻²)")
right.legend()
savefig("index_dip.png")
```

![Index profiles and mode intensities with and without the dip](figures/index_dip.png)

*Index profile through the core centre (left) and the intensity of LP01 and LP02 along the same line (right), without (solid) and with (dashed) the central dip.*

The dip lowers the index where LP01 and LP02 peak. The modes with a node at
the centre (LP11 and LP21) are then delayed by almost 1 ps/m relative to
LP01, instead of at most 82 fs/m, while LP02 (mode 4 without the dip, mode 6
with it) stays within 150 fs/m. The square grid keeps only fourfold symmetry,
which leaves the LP11 pair degenerate but splits the LP21 pair by 7 fs/m,
with or without the dip.

## 6. A bent fiber

`Macrobend` adds the bend coupling `Q(z, ω)` — curvature times the transverse
coordinate, plus the elasto-optic correction — between the modes of the
straight fiber. `UniformBend`, `BumpCurvature`, `ShaperSpline` and
`PiecewiseCurvature` describe the curvature along the fiber. The bend is part
of the linear step, which is exact for any step size, so a weak pulse can
take long steps; the nonlinear terms use the same kernels as a straight
fiber.

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^10, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
props = compute_fiber_properties(fiber, Silica(), 10)
L = 0.05
parameters = MMGNLSEParameters(domain, props; length=L)
A0 = gaussian_pulse(domain, 10; peak_power=1.0, fwhm=0.5)       # weak, in mode 1
coupling = BendCoupling(fiber, props)
output = Dict()                                         # R => output energy per mode
for R in (0.10, 0.03, 0.01)                                     # bend radius (m)
    bend = Macrobend(coupling, UniformBend(R; stop=L))          # bent over the whole length
    E = output[R] = modal_energy(solve_mmgnlse(A0, parameters, 1e-3; bend))[:, 1]
    @printf("R = %4.1f cm: %5.1f %% left in the fundamental mode\n", 100R, 100E[1] / sum(E))
end
```

Output (3 s):

```text
R = 10.0 cm: 100.0 % left in the fundamental mode
R =  3.0 cm:  99.8 % left in the fundamental mode
R =  1.0 cm:  84.2 % left in the fundamental mode
```

Figure (PyPlot):

```julia
using PyPlot
first_5mm = MMGNLSEParameters(domain, props; length=5e-3)
labels = ["HG$(l.nx)$(l.ny)" for l in props.modes.labels]
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
for (i, R) in enumerate((0.10, 0.03, 0.01))
    bend = Macrobend(coupling, UniformBend(R; stop=5e-3))
    start = solve_mmgnlse(A0, first_5mm, 1e-3; bend, saveat=2e-5) # sampled every 20 µm
    E = modal_energy(start; z=:all)[:, 1, :]                       # (mode, z)
    left.plot(1e3 .* start.z, 100 .* E[1, :] ./ vec(sum(E; dims=1)),
              label="R = $(round(Int, 100R)) cm")
    right.bar((1:10) .+ 0.27 * (i - 2), output[R] ./ sum(output[R]); width=0.27)
end
left.set(xlabel="z (mm)", ylabel="energy in HG00 (%)")
left.legend()
right.set(yscale="log", ylim=(1e-8, 2), ylabel="energy fraction at the output")
right.set_xticks(1:10, labels, rotation=90)
savefig("bend.png")
```

![Mode coupling in the bent fiber](figures/bend.png)

*Energy in HG00 over the first 5 mm of the bend, sampled every 20 µm (left), and the energy of every mode at the 5 cm output (right; same colours). A bend in the x–z plane couples only modes with the same y order.*

In a graded-index fiber a bend tilts the parabolic index profile, which moves
its axis sideways. The launched beam, now off centre, swings about the new
axis with the self-imaging period of the fiber, about 1.1 mm whatever the
radius. The fundamental mode loses energy and regains it every period: up to
half of it at R = 1 cm, 7 % at 3 cm and under 1 % at 10 cm. The printed
fractions are snapshots of this cycle at the end of the fiber. An off-centre
beam contains every mode that varies along x, so the coupling reaches the
fourth mode group (HG30 holds 1 % at R = 1 cm).

## 7. Compressing a tensor from other software

A dense overlap tensor computed elsewhere (here it comes from
`compute_fiber_properties`, as a plain array) can be passed directly as `S`,
or compressed first. `cp_compress` fits a general CP decomposition to a
relative error; `cp_compress_tied` fits a symmetric one, whose kernel keeps
the Hamiltonian structure, with a staged learning-rate schedule. Notebooks:
`step_index_squeezing`, `cpu_versions/cp_decomposition_30mode_soliton_cpu`,
`cpu_versions/cp_decomp_modecount_cpu`.

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^11, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = StepIndex(; lambda0=1550e-9, core_radius=25e-6, NA=0.1)
props = compute_fiber_properties(fiber, Silica(), 12; overlap_representation=:dense)
S = props.S.values                       # a plain 12×12×12×12 array (1/m²)

fit = @elapsed cp = cp_compress(S; error=1e-3)
@printf("CP: rank %d, error %.1e (fit %.0f s)\n", cp_rank(cp), cp.relative_error, fit)
fit = @elapsed tied = cp_compress_tied(S, cp_rank(cp); target_error=1e-3)
@printf("tied CP: rank %d, error %.1e, symmetric %s (fit %.0f s)\n",
        cp_rank(tied), tied.relative_error, cp_is_symmetric(tied), fit)

A0 = gaussian_pulse(domain, 12; peak_power=50e3, fwhm=0.2, coefficients=ones(12))
function propagate(overlap; L=0.1, dz=1e-4)
    parameters(length) = MMGNLSEParameters(domain; length, beta=props.beta, S=overlap,
        n2=props.n2, omega0=props.omega0, raman=props.raman)
    solve_mmgnlse(A0, parameters(dz), dz)                       # one step, to compile
    seconds = @elapsed solution = solve_mmgnlse(A0, parameters(L), dz)
    return get_spectral_field(solution), 1e3 * seconds * dz / L    # ms per step
end
reference, dense_ms = propagate(S)
@printf("dense    %5.1f ms per step\n", dense_ms)
outputs = Dict()                                                # name => output field
for (name, overlap) in (("CP", cp), ("tied CP", tied))
    A, ms = propagate(overlap)
    outputs[name] = A
    difference = sqrt(sum(abs2, A - reference) / sum(abs2, reference))
    @printf("%-8s %5.1f ms per step, output field error %.1e\n", name, ms, difference)
end
```

Output (43 s):

```text
CP: rank 55, error 1.0e-03 (fit 13 s)
tied CP: rank 55, error 7.6e-04, symmetric true (fit 2 s)
dense     14.3 ms per step
CP         5.8 ms per step, output field error 5.2e-05
tied CP    2.5 ms per step, output field error 3.9e-05
```

Figure (PyPlot):

```julia
using PyPlot
λ = 1e9 .* wavelength_axis(grid, props.omega0)                   # nm
spectrum(A) = vec(sum(abs2, A; dims=(2, 3)))                     # summed over the modes
peak = maximum(spectrum(reference))
fig, ax = subplots(figsize=(4.6, 2.6), layout="constrained")
ax.plot(λ, 10log10.(spectrum(reference) ./ peak), label="dense tensor")
for name in ("CP", "tied CP")
    ax.plot(λ, 10log10.(spectrum(outputs[name] - reference) ./ peak), lw=0.8,
            label="difference, $name")
end
ax.set(xlim=(1450, 1650), ylim=(-140, 5), xlabel="wavelength (nm)", ylabel="spectrum (dB)")
ax.legend()
savefig("compression.png")
```

![Output spectrum, compression errors and step times](figures/compression.png)

*Output spectrum, summed over the modes, with the dense tensor, and the spectra of the differences of the compressed runs from it, on the same scale.*

A relative tensor error of 1e-3 leaves the output fields within 5e-5 of the
dense result. The tied CP, evaluated by the symmetric kernel, is almost six
times faster than the dense tensor here; the advantage grows with the number
of modes, and CP overlaps are what the CUDA kernels take.

## 8. Shaping the input pulse by gradient ascent

The adjoint gives the gradient of an output observable with respect to the
whole input field, at the cost of about three forward runs, and the chain
rule carries it to any parametrization of the input. With
`λ = dJ/dconj(Aω(0))` and `δAω = i Aω δφ`, the gradient with respect to a
spectral phase is `dJ/dφ = −2 Im(conj(λ) Aω)` at every frequency; with respect
to group-delay dispersion (GDD) and third-order dispersion (TOD) it is the
projection of that on `Ω²/2` and `Ω³/6`. Here a pulse shaper corrects a
chirped laser: 100 fs pulses at 20 kW with +4000 fs² of chirp enter 1 m of
SMF-28, and the shaper's GDD and TOD are tuned to maximize the photons
beyond 1700 nm, carried by the Raman-shifted soliton.

```julia
using PulsePropagation, Printf, FFTW
c = 2.99792458e-4; λ0 = 1550e-9; ω0 = 2π * c / λ0
grid = TimeGrid(2^12, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)
silica = Silica()
parameters = MMGNLSEParameters(domain; length=1.0,
    beta=TaylorBeta(reshape([0.0, 0.0, -21.7e-3, 0.127e-3], :, 1)),
    S=1 / 80e-12, n2=silica.n2, omega0=ω0, raman=silica.raman)
dz = 1e-3

# Spectral convention: Aω = fftshift(ifft(A(t))), so A(t) = fft(ifftshift(Aω)).
Ω = frequency_axis(grid)                                         # rad/ps
pulse = gaussian_pulse(domain, 1; peak_power=20e3, fwhm=0.1)
laser = fftshift(ifft(pulse, 1), 1) .* cis.(4e-3 / 2 .* Ω .^ 2)  # +4000 fs² of chirp
input(φ) = fft(ifftshift(laser .* cis.(φ), 1), 1)                # after the shaper
λ = wavelength_axis(grid, ω0)
J = SpectralPhotonNumber(filter=Float64.(λ .> 1700e-9))          # photons beyond 1700 nm

function objective_and_gradient(φ)                               # J and dJ/dφ(Ω)
    solution = solve_mmgnlse(input(φ), parameters, dz)
    adjoint = solve_adjoint(terminal_condition(J, solution), parameters, dz;
                            forward_solution=solution)
    λin = get_spectral_field(adjoint; z=:initial)                # dJ/dconj(Aω(0))
    return value(J, solution), vec(-2 .* imag.(conj.(λin) .* laser .* cis.(φ)))
end

J0, g0 = objective_and_gradient(zeros(grid.nt))
δ = 1e-3 .* sin.(range(0, 40; length=grid.nt))                  # check one direction
fd = (value(J, solve_mmgnlse(input(δ), parameters, dz)) -
      value(J, solve_mmgnlse(input(-δ), parameters, dz))) / 2
@printf("%.4e photons beyond 1700 nm without shaping\n", J0)
@printf("directional derivative: adjoint %.6e, finite difference %.6e\n", sum(g0 .* δ), fd)

# Shaper phase p[1] GDD/(1000 fs²) and p[2] TOD/(10,000 fs³); chain rule dJ/dp = Bᵀ dJ/dφ
B = hcat(1e-3 .* Ω .^ 2 ./ 2, 1e-5 .* Ω .^ 3 ./ 6)
history = [1.0]                                                  # J/J0 after each iteration
function ascend(p; iterations=8, step=1.0)
    J_now, g = objective_and_gradient(B * p)
    for iteration in 1:iterations
        gp = B' * g
        trial = p .+ step .* gp ./ maximum(abs, gp)
        J_trial, g_trial = objective_and_gradient(B * trial)
        if J_trial > J_now
            p, J_now, g, step = trial, J_trial, g_trial, 1.2step
        else
            step /= 2
        end
        push!(history, J_now / J0)
        @printf("iteration %d: GDD %+6.0f fs², TOD %+5.0f fs³: %.2f× the photons\n",
                iteration, 1e3p[1], 1e4p[2], J_now / J0)
    end
    return p
end
p = ascend(zeros(2))
```

Output (19 s):

```text
3.1380e+08 photons beyond 1700 nm without shaping
directional derivative: adjoint 2.189650e+04, finite difference 2.189650e+04
iteration 1: GDD  -1000 fs², TOD  +132 fs³: 1.38× the photons
iteration 2: GDD  -2200 fs², TOD  +368 fs³: 1.94× the photons
iteration 3: GDD  -3640 fs², TOD  +671 fs³: 2.25× the photons
iteration 4: GDD  -3640 fs², TOD  +671 fs³: 2.25× the photons
iteration 5: GDD  -3640 fs², TOD  +671 fs³: 2.25× the photons
iteration 6: GDD  -3640 fs², TOD  +671 fs³: 2.25× the photons
iteration 7: GDD  -3424 fs², TOD  +636 fs³: 2.27× the photons
iteration 8: GDD  -3424 fs², TOD  +636 fs³: 2.27× the photons
```

Figure (PyPlot):

```julia
using PyPlot
photons(φ) = photon_spectrum(solve_mmgnlse(input(φ), parameters, dz))[:, 1, 1]
unshaped, shaped = photons(zeros(grid.nt)), photons(B * p)
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained",
                              width_ratios=(2, 1))
left.axvspan(1700, 2000, color="0.92")
left.plot(1e9 .* λ, 10log10.(unshaped ./ maximum(unshaped)), label="no shaping")
left.plot(1e9 .* λ, 10log10.(shaped ./ maximum(unshaped)), label="best GDD and TOD")
left.set(xlim=(1400, 1900), ylim=(-50, 5), xlabel="wavelength (nm)", ylabel="spectrum (dB)")
left.legend()
right.plot(0:length(history)-1, history, "o-", ms=3)
right.set(xticks=0:2:8, xlabel="iteration", ylabel="photons beyond 1700 nm (relative)")
savefig("pulse_shaping.png")
```

![Output spectra with and without shaping](figures/pulse_shaping.png)

*Output spectra without shaping and with the best shaper setting, on the same scale; the shaded band is the objective (left). Photons beyond 1700 nm at each iteration (right).*

The shaper removes most of the laser's chirp but not all of it: the best
net GDD, about +580 fs², pre-chirps the pulse slightly so that it compresses
inside the fiber, in line with a scan over GDD alone (its maximum lies
between 0 and +1000 fs²). Shaping more than doubles the photons beyond
1700 nm. The same gradient drives a free spectral phase, `φ` on every
frequency bin, which suits an SLM-type shaper.

## 9. Gradient with respect to the fiber design

`solve_adjoint(...; parameter_gradients=true)` returns dJ/dβ (every Taylor
coefficient of every mode), dJ/dα, dJ/dgain and dJ/dn2 from the same sweep.
`beta_sensitivity` gives dβ/d(core radius or NA) analytically, so the
derivative of an output observable with respect to the core radius of a
graded-index fiber is one adjoint run. For GRIN fibers the overlap scales as
`k0 NA / a`, which enters through the n2 gradient. The script checks the
result against finite differences that rebuild the fiber. They need steps
of a few nanometres, because the output depends on the radius through
intermodal beat phases, `Δβ L ≈ NA L / (n a)` ≈ 1,600 rad here, which change
by about one radian per 15 nm.

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^11, 8.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber(a) = GRIN(; lambda0=1030e-9, core_radius=a, NA=0.2)
properties(a) = compute_fiber_properties(fiber(a), Silica(), 6)
a, L, dz = 25e-6, 0.3, 5e-4
props = properties(a)
parameters = MMGNLSEParameters(domain, props; length=L)
A0 = gaussian_pulse(domain, 6; peak_power=150e3, fwhm=0.15,
                    coefficients=[1.0, 0.6, 0.6, 0.0, 0.0, 0.0])
λ = wavelength_axis(grid, props.omega0)
J = SpectralPhotonNumber(filter=Float64.(λ .> 1060e-9))       # photons beyond 1060 nm

solution = solve_mmgnlse(A0, parameters, dz)
adjoint = solve_adjoint(terminal_condition(J, solution), parameters, dz;
                        forward_solution=solution, parameter_gradients=true)
g = get_parameter_gradients(adjoint)
dβ = beta_sensitivity(fiber(a), Silica(), 6; parameter=:core_radius)
dJda = sum(g.beta .* dβ) - parameters.n2 * g.n2 / a
@printf("J = %.4e photons; dJ/dβ2 of mode 1 = %.3e per ps²/m; dJ/dn2 = %.3e per m²/W\n",
        value(J, solution), g.beta[3, 1, 1], g.n2)

J_at(r) = value(J, solve_mmgnlse(A0, MMGNLSEParameters(domain, properties(r); length=L),
                                 dz))
central(h) = (J_at(a + h) - J_at(a - h)) / 2h
fd = (4central(2.5e-9) - central(5e-9)) / 3                    # Richardson extrapolation
@printf("dJ/da: adjoint %.5e, finite difference %.5e per m\n", dJda, fd)
```

Output (21 s):

```text
J = 3.2534e+10 photons; dJ/dβ2 of mode 1 = -4.110e+11 per ps²/m; dJ/dn2 = 7.557e+29 per m²/W
dJ/da: adjoint -5.39113e+14, finite difference -5.39633e+14 per m
```

Figure (PyPlot):

```julia
using PyPlot
h = (-40:5:40) .* 1e-9                                           # change of core radius (m)
J_scan = [J_at(a + hi) for hi in h]                              # a new fiber and run each
J_a = value(J, solution)
fig, ax = subplots(figsize=(4.6, 2.6), layout="constrained")
ax.plot(1e9 .* h, 1e3 .* (J_scan ./ J_a .- 1), "o-", ms=3, lw=0.8,
        label="new fiber and run")
ax.plot(1e9 .* h, 1e3 .* dJda .* h ./ J_a, "--", label="adjoint gradient")
ax.set(xlabel="change of core radius (nm)", ylabel="relative change of J (10⁻³)")
ax.legend()
savefig("radius_gradient.png")
```

![Photons beyond 1060 nm against the core radius](figures/radius_gradient.png)

*Relative change of the photons beyond 1060 nm for core radii near 25 µm, each from a new fiber build and run, and the tangent given by the adjoint gradient. The tangent holds within a few nanometres; further out the slope changes on the scale over which the intermodal beat phases change by a radian, so secants over tens of nanometres overestimate the local slope by about 40 %.*

The two agree to 1e-3, the accuracy of the extrapolated differences. The
local sensitivity is −1.7 % of the photons beyond 1060 nm per micrometre of
radius, through the lower intensity (the overlap scales as 1/a) and the
shifted modal dispersion; the figure shows that it holds over a few
nanometres only. The adjoint gives the derivative for every design parameter
from one backward sweep; finite differences need two fiber builds and two
runs per parameter and step.

## 10. Squeezing by spectral filtering

Kerr dynamics correlate the photon numbers of different frequencies, so
filtering the spectrum of a bright pulse can reduce its photon-number noise
below shot noise. `quantum_covariance` computes the Fano factor of each
filtered photon number with one adjoint per observable, including the
matched Raman noise at 300 K that the v0 notebooks left out, and a detector
efficiency. The setup is the published one (LP01 launch in a 105 µm
step-index fiber). Notebook: `step_index_squeezing`.

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^11, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = StepIndex(; lambda0=1379.2e-9, core_radius=52.5e-6, NA=0.1)
props = compute_fiber_properties(fiber, Silica(), 3)
L = 2.86
parameters = MMGNLSEParameters(domain, props; length=L)
A0 = gaussian_pulse(domain, 3; peak_power=100e3, fwhm=0.2)      # LP01
solution = solve_mmgnlse(A0, parameters, L / 1000)

λ = wavelength_axis(grid, props.omega0)
edges = (1366e-9, 1368.5e-9, 1370.7e-9, 1373e-9, 1376e-9)
longpass = [SpectralPhotonNumber(filter=Float64.(λ .>= edge)) for edge in edges]
vacuum_only = QuantumNoiseModel(raman=nothing)                  # input noise only
input_only = quantum_covariance(longpass, solution; noise_model=vacuum_only)
matched = quantum_covariance(longpass, solution)                # + Raman bath at 300 K
detected = quantum_covariance(longpass, solution; efficiency=0.9)
dB(qc, i) = 10log10(qc.covariance[i, i] / qc.mean[i])
println("long-pass edge   input only   + Raman    + 90 % detector")
for (i, edge) in enumerate(edges)
    @printf("%8.1f nm      %7.2f dB   %7.2f dB   %7.2f dB\n", 1e9edge,
            dB(input_only, i), dB(matched, i), dB(detected, i))
end
@printf("Raman share at 1370.7 nm: %.3f shot-noise units\n",
        matched.sources.raman[3, 3] / matched.mean[3])
```

Output (44 s):

```text
long-pass edge   input only   + Raman    + 90 % detector
  1366.0 nm        -0.16 dB     -0.06 dB     -0.06 dB
  1368.5 nm        -3.03 dB     -2.64 dB     -2.29 dB
  1370.7 nm        -7.68 dB     -5.68 dB     -4.64 dB
  1373.0 nm        -8.38 dB     -4.77 dB     -3.98 dB
  1376.0 nm        -8.29 dB     -5.56 dB     -4.56 dB
Raman share at 1370.7 nm: 0.100 shot-noise units
```

Figure (PyPlot):

```julia
using PyPlot
fine = range(1365e-9, 1378e-9; length=27)                        # edges in 0.5 nm steps
scan = quantum_covariance([SpectralPhotonNumber(filter=Float64.(λ .>= e)) for e in fine],
                          solution)                              # one adjoint per edge
fano(C, i) = C[i, i] / scan.mean[i]
F_input = [fano(scan.sources.input, i) for i in eachindex(fine)] # the input part alone
F_raman = [fano(scan.covariance, i) for i in eachindex(fine)]
photons = photon_spectrum(solution; sum_modes=true)[:, 1, 1]
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
left.plot(1e9 .* λ, 10log10.(photons ./ maximum(photons)))
for edge in edges
    left.axvline(1e9 * edge, color="0.6", lw=0.6, ls=":")
end
left.set(xlim=(1340, 1440), ylim=(-50, 3), xlabel="wavelength (nm)",
         ylabel="output spectrum (dB)")
right.plot(1e9 .* fine, 10log10.(F_input), label="input noise only")
right.plot(1e9 .* fine, 10log10.(F_raman), label="+ Raman noise")
right.plot(1e9 .* fine, 10log10.(1 .+ 0.9 .* (F_raman .- 1)), label="+ 90 % detector")
for (qc, color) in ((input_only, "C0"), (matched, "C1"), (detected, "C2"))
    right.plot(1e9 .* collect(edges), [dB(qc, i) for i in eachindex(edges)], "o", ms=3,
               color=color)                                      # the printed values
end
right.set(ylim=(-10, 2.5), xlabel="long-pass edge (nm)", ylabel="Fano factor (dB)")
right.legend(loc="upper center")
savefig("filter_squeezing.png")
```

![Output spectrum and Fano factor against the filter edge](figures/filter_squeezing.png)

*Output spectrum with the five long-pass edges (left), and the Fano factor of the photons beyond the edge against its position (right): lines from a scan in 0.5 nm steps, dots the printed values.*

At the published edge, 1370.7 nm, input noise alone gives −7.68 dB, as in
v0; the matched Raman noise adds 0.1 shot-noise units and leaves −5.68 dB.
It also moves the best edge: among these, 1373 nm without Raman noise and
1370.7 nm with it. The notebook checks these numbers against ensembles.

## 11. Quadrature squeezing of a soliton

A `HomodyneQuadrature` projects the output on a local oscillator. With the
mean output field as the oscillator, the covariance of the 0 and π/2
quadratures gives the best squeezing over all phases: the smallest
eigenvalue of the 2 × 2 covariance matrix (vacuum is 1/4).

```julia
using PulsePropagation, Printf, LinearAlgebra
c = 2.99792458e-4; λ0 = 1550e-9; ω0 = 2π * c / λ0
grid = TimeGrid(2^12, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)
β2, Aeff, silica = -21.7e-3, 80e-12, Silica()
parameters = MMGNLSEParameters(domain; length=1.0,
    beta=TaylorBeta(reshape([0.0, 0.0, β2], :, 1)),
    S=1 / Aeff, n2=silica.n2, omega0=ω0, raman=silica.raman)
T0 = 0.1 / (2acosh(sqrt(2)))
P0 = abs(β2) / (silica.n2 * ω0 / (c * Aeff) * T0^2)
A0 = reshape(ComplexF64.(sqrt(P0) .* sech.(time_axis(grid) ./ T0)), :, 1, 1)
solution = solve_mmgnlse(A0, parameters, 1e-3)

B = get_spectral_field(solution; units=:photon)            # photon-normalized output
LO = B ./ norm(B)                                          # mode-matched local oscillator
quadratures = (HomodyneQuadrature(LO; phase=0.0), HomodyneQuadrature(LO; phase=π / 2))
covariances = []                                           # (name, 2 × 2 covariance)
for (name, model) in (("input noise only", QuantumNoiseModel(raman=nothing)),
                      ("with Raman noise", QuantumNoiseModel()))
    qc = quantum_covariance(quadratures, solution; noise_model=model)
    push!(covariances, (name, qc.covariance))
    V = eigvals(Symmetric(qc.covariance))
    @printf("%-20s squeezed %6.2f dB, anti-squeezed %5.2f dB\n", name,
            10log10(4V[1]), 10log10(4V[2]))
end
```

Output (5 s):

```text
input noise only     squeezed -14.64 dB, anti-squeezed 22.34 dB
with Raman noise     squeezed  -9.68 dB, anti-squeezed 22.68 dB
```

Figure (PyPlot):

```julia
using PyPlot
δ = range(-0.1, 0.1; length=801)            # oscillator phase from the squeezed quadrature
fig, ax = subplots(figsize=(4.6, 2.6), layout="constrained")
for (name, C) in covariances
    v = eigvecs(Symmetric(C))[:, 1]                              # direction of least noise
    φ = atan(v[2], v[1]) .+ δ
    noise = @. C[1, 1] * cos(φ)^2 + C[2, 2] * sin(φ)^2 + 2C[1, 2] * sin(φ) * cos(φ)
    ax.plot(1e3 .* δ, 10log10.(4 .* noise), label=name)
end
ax.axhline(0, color="0.5", lw=0.6)                               # vacuum
ax.set(xlabel="oscillator phase from the squeezed quadrature (mrad)",
       ylabel="noise relative to vacuum (dB)")
ax.legend()
savefig("quadrature_squeezing.png")
```

![Quadrature noise against the oscillator phase](figures/quadrature_squeezing.png)

*Noise of the homodyne quadrature against the oscillator phase, measured from the squeezed quadrature, relative to vacuum. Keeping most of the squeezing takes a phase held to about ±10 mrad.*

Over about four soliton periods the input vacuum alone would allow 14.6 dB
of squeezing in the best quadrature; the Raman phonon bath at 300 K (the
default `RamanBath`) limits it to 9.7 dB.

## 12. Soliton timing jitter

The variance of the pulse centre `TemporalCentroid()` from each source:
input vacuum, the loss and gain reservoirs of a fiber whose distributed gain
balances its loss (Gordon–Haus), and the Raman phonon bath. The vacuum and
Gordon–Haus parts are compared with the soliton perturbation theory
formulas. `BandLimited` gives the exact Raman response on this coarse grid
(24 fs spacing), where sampled kernels would be biased. Notebook:
`soliton_jitter`.

```julia
using PulsePropagation, Printf
c, ħ = 2.99792458e-4, 1.054571817e-34
λ0 = 1550e-9; ω0 = 2π * c / λ0
grid = TimeGrid(2^12, 100.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)
β2, Aeff = -20.6e-3, π * (9.2e-6 / 2)^2
silica = Silica(raman=AgarwalRaman())
γ = silica.n2 * ω0 / (c * Aeff)
τ = 4.0 / (2acosh(sqrt(2)))                 # 4 ps FWHM soliton
LD = τ^2 / abs(β2)                          # dispersion length, 250 m
P0 = abs(β2) / (γ * τ^2)
A0 = reshape(ComplexF64.(sqrt(P0) .* sech.(time_axis(grid) ./ τ)), :, 1, 1)
n0 = 2P0 * τ * 1e-12 / (ħ * ω0 * 1e12)      # photons in the soliton

g = 1e-3                                    # gain = loss (1/m)
beta = TaylorBeta(reshape([0.0, 0.0, β2], :, 1))
raman = BandLimited(AgarwalRaman())
rows = []                                   # (z/LD, vacuum, Gordon–Haus, Raman) in ps²
println("z/LD   vacuum (fs)  /theory   Gordon–Haus (fs)  /theory   Raman (fs)")
for zLD in (1, 2, 4, 8)
    L = zLD * LD
    parameters = MMGNLSEParameters(domain; length=L, beta, S=1 / Aeff, n2=silica.n2,
                                   omega0=ω0, raman, alpha=g, gain=g)
    solution = solve_mmgnlse(A0, parameters, L / 100)
    qc = quantum_covariance(TemporalCentroid(), solution)                 # ps²
    vacuum, gh = qc.sources.input[1], qc.sources.loss[1] + qc.sources.gain[1]
    vacuum_theory = τ^2 * (π^2 / 12 + zLD^2 / 3) / n0
    gh_theory = τ^2 * g * (π^2 / 6 * L + 2 / 9 * L^3 / LD^2) / n0
    raman_part = qc.sources.raman[1]
    push!(rows, (zLD, vacuum, gh, raman_part))
    @printf("%3d   %9.3f    %7.4f   %12.3f      %7.4f   %9.3f\n", zLD, 1e3sqrt(vacuum),
            vacuum / vacuum_theory, 1e3sqrt(gh), gh / gh_theory, 1e3sqrt(raman_part))
end
```

Output (3 s):

```text
z/LD   vacuum (fs)  /theory   Gordon–Haus (fs)  /theory   Raman (fs)
  1       0.243     1.0000          0.154       1.0000       0.032
  2       0.332     1.0000          0.254       1.0000       0.091
  4       0.560     1.0000          0.515       1.0000       0.258
  8       1.063     1.0001          1.272       1.0001       0.730
```

Figure (PyPlot):

```julia
using PyPlot
zs = 10 .^ range(-0.3, 1; length=100)                            # z / LD
fs(variance) = 1e3 .* sqrt.(variance)                            # rms jitter in fs
fig, ax = subplots(figsize=(4.6, 2.8), layout="constrained")
ax.plot(zs, fs(τ^2 .* (π^2 / 12 .+ zs .^ 2 ./ 3) ./ n0), "C0", lw=0.8)
ax.plot(zs, fs(τ^2 * g * LD .* (π^2 / 6 .* zs .+ 2 / 9 .* zs .^ 3) ./ n0), "C1", lw=0.8)
for (j, name) in ((2, "input vacuum"), (3, "Gordon–Haus"), (4, "Raman bath"))
    ax.plot(first.(rows), [fs(r[j]) for r in rows], "o", color="C$(j - 2)", ms=4,
            label=name)
end
ax.set(xscale="log", yscale="log", xlabel="z / dispersion length",
       ylabel="timing jitter (fs)")
ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
ax.legend()
savefig("timing_jitter.png")
```

![Timing jitter from each noise source](figures/timing_jitter.png)

*Root-mean-square timing jitter from each source (dots) and the soliton perturbation theory for the vacuum and Gordon–Haus parts (lines).*

The vacuum and Gordon–Haus parts agree with soliton perturbation theory to
1e-4. The Gordon–Haus part, which grows as $z^{3/2}$, overtakes the vacuum
part between 4 and 8 dispersion lengths; the Raman part grows the same way
and stays below it here.

## 13. Amplifier noise figure

Every gain gets a matched spontaneous-emission reservoir (`GainBath(nsp)`)
and every loss a vacuum reservoir (`LossBath`). For a coherent input the
photon-number Fano factor after a distributed amplifier is
$F = 1 + 2 n_{sp} g (G - 1)/(g - \alpha)$, and the noise figure is `F/G`.
The truncated-Wigner ensemble with the same model agrees.

```julia
using PulsePropagation, Printf
c = 2.99792458e-4; λ0 = 1030e-9; ω0 = 2π * c / λ0
grid = TimeGrid(2^10, 20.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time), grid)
g, α, L = 2.5, 0.5, 2.3                          # gain and loss (1/m); 20 dB net gain
beta = TaylorBeta(reshape([0.0, 0.0, 0.02], :, 1))
parameters = MMGNLSEParameters(domain; length=L, beta, S=1 / 50e-12, n2=0.0,   # linear
                               omega0=ω0, alpha=α, gain=g)
A0 = gaussian_pulse(domain, 1; peak_power=1.0, fwhm=1.0)
dz = L / 200
solution = solve_mmgnlse(A0, parameters, dz)
N = SpectralPhotonNumber(filter=ones(grid.nt))
G = exp((g - α) * L)
for nsp in (1.0, 2.0)
    model = QuantumNoiseModel(gain=GainBath(nsp=nsp))
    qc = quantum_covariance(N, solution; noise_model=model)
    F = qc.covariance[1, 1] / qc.mean[1]
    @printf("nsp = %.0f: Fano factor %.1f (formula %.1f), noise figure %.2f dB\n",
            nsp, F, 1 + 2nsp * g * (G - 1) / (g - α), 10log10(F / G))
end
ensemble = solve_mmgnlse_stochastic(A0, parameters, dz, 8000; seed=1, store=:final)
stats = photon_statistics(ensemble, N)
@printf("ensemble, nsp = 1, 8000 trajectories: Fano factor %.1f ± %.1f\n",
        stats.fano[1], stats.covariance_error[1, 1] / stats.mean[1])
```

Output (8 s):

```text
nsp = 1: Fano factor 247.2 (formula 247.2), noise figure 3.95 dB
nsp = 2: Fano factor 493.4 (formula 493.4), noise figure 6.95 dB
ensemble, nsp = 1, 8000 trajectories: Fano factor 249.3 ± 4.1
```

Figure (PyPlot):

```julia
using PyPlot
lengths = range(0.05, L; length=12)
NF = zeros(length(lengths), 2)                                   # noise figures, nsp = 1, 2
for (i, ℓ) in enumerate(lengths)
    piece = MMGNLSEParameters(domain; length=ℓ, beta, S=1 / 50e-12, n2=0.0, omega0=ω0,
                              alpha=α, gain=g)
    amplified = solve_mmgnlse(A0, piece, ℓ / 200)
    for (j, nsp) in enumerate((1.0, 2.0))
        qc = quantum_covariance(N, amplified;
                                noise_model=QuantumNoiseModel(gain=GainBath(nsp=nsp)))
        NF[i, j] = qc.covariance[1, 1] / qc.mean[1] / exp((g - α) * ℓ)
    end
end
gains = exp.((g - α) .* lengths)
smooth = exp.((g - α) .* range(0, L; length=200))               # for the formula
F, σF = stats.fano[1], stats.covariance_error[1, 1] / stats.mean[1]
fig, ax = subplots(figsize=(4.6, 2.8), layout="constrained")
for (j, nsp) in enumerate((1.0, 2.0))
    formula = (1 .+ 2nsp * g .* (smooth .- 1) ./ (g - α)) ./ smooth
    ax.plot(10log10.(smooth), 10log10.(formula), color="C$(j - 1)", lw=0.8)
    ax.plot(10log10.(gains), 10log10.(NF[:, j]), "o", ms=3, color="C$(j - 1)",
            label="nsp = $(Int(nsp))")
end
ax.errorbar(10log10(G), 10log10(F / G), yerr=10 / log(10) * σF / F, fmt="s", ms=4,
            color="k", label="ensemble, nsp = 1")
ax.axhline(10log10(2), color="0.5", lw=0.6, ls=":")              # 3 dB
ax.set(xticks=0:5:20, xlabel="net gain (dB)", ylabel="noise figure (dB)")
ax.legend()
savefig("amplifier_noise.png")
```

![Noise figure against net gain](figures/amplifier_noise.png)

*Noise figure against net gain, from quantum_covariance (dots) and the formula (lines), with the ensemble at 20 dB; the dotted line is the 3 dB limit of an ideal high-gain amplifier.*

With distributed loss the effective inversion is $n_{sp} g/(g - \alpha) = 1.25$
for $n_{sp} = 1$, so the noise figure exceeds the 3 dB quantum limit by
about 1 dB.

## 14. Ensembles with multimode Raman noise and photon counting

`solve_mmgnlse_stochastic` runs truncated-Wigner trajectories in parallel,
each with the input vacuum and the multimode Raman bath (and loss and gain
reservoirs when present). `photon_statistics` turns stored fields into
normally ordered photon-count statistics behind a detector of given
efficiency, with batch error bars; `quantum_covariance` gives the same
moments to leading order from one adjoint per observable. Notebook:
`cpu_versions/stochastic_example_cpu`.

```julia
using PulsePropagation, Printf
grid = TimeGrid(2^11, 6.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
props = compute_fiber_properties(fiber, Silica(), 6)
parameters = MMGNLSEParameters(domain, props; length=0.2)
A0 = gaussian_pulse(domain, 6; peak_power=60e3, fwhm=0.2,
                    coefficients=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
dz = 1e-3
λ = wavelength_axis(grid, props.omega0)
red = SpectralPhotonNumber(filter=Float64.(λ .> 1030e-9))       # all modes
blue = SpectralPhotonNumber(filter=Float64.(λ .<= 1030e-9))
mode1 = SpectralPhotonNumber(filter=ones(grid.nt), modes=[1])
counts = (red, blue, mode1)

seconds = @elapsed ensemble = solve_mmgnlse_stochastic(A0, parameters, dz, 400;
                                                       seed=1, store=:final)
stats = photon_statistics(ensemble, counts...; efficiency=0.8)
solution = solve_mmgnlse(A0, parameters, dz)                    # the mean field
qc = quantum_covariance(counts, solution; efficiency=0.8)
@printf("400 trajectories in %.0f s on %d threads\n", seconds, Threads.nthreads())
for (i, name) in enumerate(("red half", "blue half", "mode 1"))
    @printf("%-9s Fano factor %.3f ± %.3f, linearized %.3f\n", name, stats.fano[i],
            stats.covariance_error[i, i] / stats.mean[i], qc.covariance[i, i] / qc.mean[i])
end
correlation(C) = C[1, 2] / sqrt(C[1, 1] * C[2, 2])
@printf("red-blue correlation: ensemble %.3f, linearized %.3f\n",
        correlation(stats.covariance), correlation(qc.covariance))
```

Output (2.2 min):

```text
400 trajectories in 122 s on 4 threads
red half  Fano factor 0.949 ± 0.042, linearized 0.940
blue half Fano factor 0.922 ± 0.052, linearized 0.931
mode 1    Fano factor 1.258 ± 0.086, linearized 1.184
red-blue correlation: ensemble 0.075, linearized 0.070
```

Figure (PyPlot):

```julia
using PyPlot
photons = photon_spectrum(solution; sum_modes=true)[:, 1, 1]
fig, (left, right) = subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")
left.axvspan(1030, 1200, color="C3", alpha=0.12)                 # red half
left.axvspan(800, 1030, color="C0", alpha=0.12)                  # blue half
left.plot(1e9 .* λ, 10log10.(photons ./ maximum(photons)), "k")
left.set(xlim=(930, 1150), ylim=(-50, 3), xlabel="wavelength (nm)",
         ylabel="mean spectrum (dB)")
errors = [stats.covariance_error[i, i] / stats.mean[i] for i in 1:3]
right.errorbar((1:3) .- 0.08, stats.fano, yerr=errors, fmt="o", ms=4, label="ensemble")
right.plot((1:3) .+ 0.08, [qc.covariance[i, i] / qc.mean[i] for i in 1:3], "s", ms=4,
           label="quantum_covariance")
right.axhline(1, color="0.5", lw=0.6)                            # shot noise
right.set_xticks(1:3, ["red half", "blue half", "mode 1"])
right.set(ylabel="Fano factor behind the detector")
right.legend()
savefig("ensemble_statistics.png")
```

![Mean spectrum and photon-number statistics](figures/ensemble_statistics.png)

*Mean output spectrum with the two halves that are counted (left), and the Fano factors from the ensemble, with statistical errors, and from the linearized covariance (right).*

Both halves of the spectrum stay below shot noise even behind the 80 %
detector, while the photon number of mode 1 alone fluctuates above it, as
photons move between modes. The ensemble and the linearized covariance agree
within the ensemble's statistical errors.

## 15. Vector modes

Three levels of description for the same step-index fiber: exact Maxwell
roots (`exact_step_index_vector_modes`), weak-guidance vector modes with
first-order polarization corrections (`polarization=:vector`, the
propagation model), and the full-vector finite-difference solver
(`solve_vector_modes`), whose derivatives with respect to the core radius,
NA and wavelength come from implicit differentiation of the eigenproblem.
The wavelength derivative gives the group index. Pass
`mode_solver=:full_vector` to `compute_fiber_properties` to propagate in the
finite-difference modes.

```julia
using PulsePropagation, Printf
λ = 1550e-9
fiber = StepIndex(; lambda0=λ, core_radius=4.5e-6, NA=0.2)    # LP01 and LP11 guided
material = Silica()
k0 = 2π / λ

exact = exact_step_index_vector_modes(fiber, material, λ)
exact_neff = sort(reduce(vcat, [fill(m.neff, m.multiplicity) for m in exact]); rev=true)
props = compute_fiber_properties(fiber, material, 6; polarization=:vector)
weak_neff = sort(props.modes.beta0 ./ k0; rev=true)
fd = solve_vector_modes(fiber, material, λ; nmodes=6, grid_size=160)
println("exact          weak guidance   full vector (FD)")
for i in 1:6
    @printf("%.8f     %+.2e       %+.2e\n", exact_neff[i], weak_neff[i] - exact_neff[i],
            fd.neff[i] - exact_neff[i])
end
labels = [string(l.family, l.l, l.m) for l in props.modes.labels]
println("weak-guidance mode labels: ", join(labels, ", "))

d = vector_mode_derivatives(fiber, material, λ; nmodes=6, grid_size=160, half_width=10e-6)
group_index = -(λ^2 / 2π) .* d.dbeta_dwavelength
@printf("group index of HE11: %.5f; dβ/da of HE11: %.4e 1/m per m\n",
        group_index[1], d.dbeta_dcore_radius[1])
```

Output (4 s):

```text
exact          weak guidance   full vector (FD)
1.44037952     +1.76e-07       -1.17e-05
1.44037952     +1.76e-07       -1.17e-05
1.43515114     +0.00e+00       -1.63e-05
1.43511840     +5.82e-07       -1.54e-05
1.43511671     +6.17e-07       -1.54e-05
1.43511671     +6.17e-07       -1.63e-05
weak-guidance mode labels: HE11, HE11, HE21, HE21, TM01, TE01
group index of HE11: 1.46453; dβ/da of HE11: 5.0500e+09 1/m per m
```

Figure (PyPlot):

```julia
using PyPlot
x, y = 1e6 .* fd.x, 1e6 .* fd.y                                  # µm
X, Y = [xi for yi in y, xi in x], [yi for yi in y, xi in x]
transverse(k) = (real.(fd.E[:, :, 1, k]), real.(fd.E[:, :, 2, k]))
radial(Ex, Ey) = sum(abs2, (X .* Ex .+ Y .* Ey) ./ hypot.(X, Y)) /
                 (sum(abs2, Ex) + sum(abs2, Ey))
keep = findall(abs.(x) .< 7.5)                                   # cells near the core
arrows = keep[1:cld(length(keep), 10):end]
fig, ax = subplots(2, 3, figsize=(6.5, 4.4), layout="constrained")
for (k, panel) in enumerate(permutedims(ax))
    Ex, Ey = transverse(k)
    r = radial(Ex, Ey)                                           # radial share of |E|²
    family = k <= 2 ? "HE11" : r > 0.9 ? "TM01" : r < 0.1 ? "TE01" : "HE21"
    panel.imshow((Ex .^ 2 .+ Ey .^ 2)[keep, keep], origin="lower", cmap="magma",
                 extent=(x[keep[1]], x[keep[end]], y[keep[1]], y[keep[end]]))
    panel.quiver(x[arrows], y[arrows], Ex[arrows, arrows], Ey[arrows, arrows],
                 color="white", pivot="mid")
    panel.set(title="mode $k: $family", xticks=[], yticks=[])
end
savefig("vector_modes.png")
```

![Transverse electric fields of the six full-vector modes](figures/vector_modes.png)

*Transverse electric field of the six finite-difference modes, 15 µm across: intensity, and the field direction as arrows. The radial share of the field tells TM01 (radial) and TE01 (azimuthal) from HE21.*

The first column is the exact effective index, in decreasing order: HE11
twice, TE01, TM01, then HE21 twice. Weak guidance is within 6e-7 of it, and
exact for TE01, whose characteristic equation is the scalar LP11 equation;
the finite-difference solver converges as the square of the cell size
(1.6e-5 at 160 cells). The group index includes material and waveguide
dispersion.

## 16. Launching a free-space beam

To launch a beam that is not a fiber mode — a focused Gaussian with an
offset, or a field shaped by a spatial light modulator — project it on the
mode fields stored in `props`. The coefficients set the launch;
`gaussian_pulse` normalizes them, so its `peak_power` is the coupled power.

```julia
using PulsePropagation, Printf
fiber = GRIN(; lambda0=1030e-9, core_radius=25e-6, NA=0.2)
props = compute_fiber_properties(fiber, Silica(), 21)       # 6 mode groups
x, y = mode_grid(props)
fields = props.modes.fields                                  # (y, x, mode), unit power
dA = (x[2] - x[1]) * (y[2] - y[1])

w, offset = 8e-6, 4e-6                                       # beam waist and x offset (m)
beam = [exp(-((xi - offset)^2 + yj^2) / w^2) for yj in y, xi in x]
beam ./= sqrt(sum(abs2, beam) * dA)                          # unit power
coefficients = [sum(conj.(fields[:, :, k]) .* beam) * dA for k in axes(fields, 3)]
coupled = sum(abs2, coefficients)
@printf("%.1f %% of the beam couples into the 21 modes\n", 100coupled)
for k in sortperm(abs2.(coefficients); rev=true)[1:4]
    label = props.modes.labels[k]                            # (nx, ny) of the HG mode
    @printf("  HG%d%d %5.1f %%\n", label.nx, label.ny, 100abs2(coefficients[k]))
end

grid = TimeGrid(2^11, 10.0)
domain = MMGNLSEDomain(degrees_of_freedom(:time, :space), grid)
A0 = gaussian_pulse(domain, 21; peak_power=coupled * 100e3, fwhm=0.2, coefficients)
solution = solve_mmgnlse(A0, MMGNLSEParameters(domain, props; length=0.1), 1e-4)
@printf("output energy %.2f nJ\n", sum(modal_energy(solution)))
```

Output (6 s):

```text
99.9 % of the beam couples into the 21 modes
  HG00  70.2 %
  HG10  16.7 %
  HG20   7.3 %
  HG30   2.2 %
output energy 21.25 nJ
```

Figure (PyPlot):

```julia
using PyPlot
projected = sum(coefficients[k] .* fields[:, :, k] for k in eachindex(coefficients))
output = get_spectrally_summed_spatial_intensity(solution, props)
images = (abs2.(beam), abs2.(projected), permutedims(output))   # all (y, x)
names = ("launched beam", "its projection on 21 modes", "after 10 cm")
fig, ax = subplots(1, 3, figsize=(6.5, 2.3), layout="constrained")
for (panel, image, name) in zip(ax, images, names)
    panel.imshow(image ./ maximum(image), extent=1e6 .* (x[1], x[end], y[1], y[end]),
                 origin="lower", cmap="magma")
    panel.set(xlim=(-20, 20), ylim=(-20, 20), xlabel="x (µm)", title=name)
end
ax[1].set_ylabel("y (µm)")
savefig("beam_launch.png")
```

![Launched beam, its projection and the output near field](figures/beam_launch.png)

*Intensity of the launched beam, of its projection on the 21 modes, and of the near field after 10 cm, each normalized to its peak. The off-centre beam swings across the core and back about every 1.1 mm (example 6), so the near field depends on where the fiber ends within that cycle; here it is close to the launch.*

The offset excites the modes that vary along x, and the 21 modes capture
99.9 % of the beam.
