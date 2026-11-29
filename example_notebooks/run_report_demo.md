# Example notebooks: `demo` runs

Written by `run_notebooks.jl` on 2026-11-29 11:21. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=demo`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | nbconvert | pass | 1.4 min | 4 | 3.1 / 4.1 | 2026-11-28T18:08 |
| `squeezing_spectral_filter` | nbconvert | pass | 46.7 s | 4 | 4.1 / 4.6 | 2026-11-28T18:10 |
| `soliton_jitter` | nbconvert | pass | 43.7 s | 4 | 4.6 / 3.2 | 2026-11-28T18:11 |
| `om4_1030` | nbconvert | pass | 2.1 min | 4 | 3.2 / 6.1 | 2026-11-28T18:11 |
| `birefringent_mm_soliton` | nbconvert | pass | 3.8 min | 4 | 6.1 / 3.7 | 2026-11-28T18:13 |
| `cpu_versions/cp_decomp_modecount_cpu` | nbconvert | pass | 6.6 min | 4 | 3.7 / 5.8 | 2026-11-28T18:17 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | nbconvert | pass | 2.4 min | 4 | 5.8 / 6.9 | 2026-11-28T18:24 |
| `cpu_versions/full_field_vs_cp_modal_cpu` | nbconvert | pass | 2.3 min | 4 | 12.3 / 9.8 | 2026-11-29T11:19 |
| `cpu_versions/manymode_prop_cpu` | nbconvert | pass | 7.4 min | 4 | 12.5 / 9.4 | 2026-11-29T08:46 |
| `cpu_versions/stochastic_example_cpu` | nbconvert | pass | 4.6 min | 4 | 3.2 / 6.2 | 2026-11-28T18:32 |

Total wall time: 31.9 min for 10 notebooks.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.0001755727335847443
- `fano_adjoint_dB` = -7.680832540975509
- `fano_autodiff_dB` = -7.680861269441658
- `fano_ensemble_input_only_dB` = -8.968716595933866
- `fano_ensemble_matched_dB` = -6.938039872103326
- `fano_qc_dense_input_dB` = -7.679139183989536
- `fano_qc_input_dB` = -7.68083254097551
- `fano_qc_raman_shot_noise_units` = 0.09984386484954125
- `fano_qc_total_dB` = -5.67855331482673

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.226767622804945
- `fano_optimal_filter_excess_pump_noise` = 0.37251500279130256
- `fano_optimal_filter_with_raman_legacy` = 0.2713478332112302
- `fano_optimal_filter_with_raman_wigner` = 0.2854681139525088
- `fano_peak_bin` = 1.0453516698094607
- `fano_qc_input` = 0.22676762280494486
- `fano_qc_raman` = 0.06276018426245535
- `fano_qc_total` = 0.28952780706740017

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.99019, 0.988389, 0.986838, 0.986157]
- `qc_over_notebook_raman_wigner` = [0.985494, 0.985356, 0.985344, 0.985335]
- `qc_over_notebook_vacuum` = [1.0, 1.0, 1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.00429, 1.00429, 1.00429]
- `t_gh_s2` = [2.1196231861952964e-33, 7.110629279724305e-32, 2.8496387977858856e-31, 7.812222090345983e-31]
- `t_raman_legacy_s2` = [1.051837361626372e-36, 9.735388520256965e-33, 7.239691418640847e-32, 2.382773481490254e-31]
- `t_raman_wigner_s2` = [1.0563556276513757e-36, 9.777196024185791e-33, 7.270773403733901e-32, 2.3930014532809935e-31]
- `t_vac_s2` = [4.2096235265906533e-32, 1.1686195010896048e-31, 3.275700650283093e-31, 6.742360722161571e-31]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.13369090164636946
- `cp1em3_vs_exact_spectra` = 0.0013900305187405301
- `cp21_ms_per_step` = 57.457841249999994
- `cp21_vs_exact_spectra` = 0.0001426449187075121
- `dense_ms_per_step` = 24.8626542
- `dense_vs_quadrature_segment_rel` = 4.335402595667191e-16
- `quadrature21_float32_ms_per_step` = 17.241618292
- `quadrature_ms_per_step` = 11.443811916

### `birefringent_mm_soliton`

- `adjoint_vs_autodiff_rel` = [9.203e-15, 4.274e-13]
- `benchmark_curve_rel_L2` = [0.01187, 0.006773, 0.01501, 0.00581]
- `benchmark_total_spectrum_rel_L2` = 0.007194670742793292
- `fano_single_bin` = 1.046239277616998
- `n_out` = 8.795623826104686e7

### `cpu_versions/cp_decomp_modecount_cpu`

- `ellipse_cp_seconds_per_step` = [0.0241 0.033 0.0428; 0.0465 0.059 0.0947; 0.0684 0.102 0.149]
- `ellipse_dense_seconds_per_step` = [0.0528, NaN, NaN]
- `ellipse_rank_agreement_with_gpu` = 1.0
- `ellipse_ranks` = [52 77 102; 102 127 227; 127 202 302]
- `grin_cp_seconds_per_step` = [0.02 0.02 0.0341; 0.0517 0.0482 0.0613; 0.0687 0.0923 0.103]
- `grin_dense_seconds_per_step` = [0.0517, NaN, NaN]
- `grin_quadrature_seconds_per_step` = [0.00881, 0.0181, 0.0297]
- `grin_rank_agreement_with_gpu` = 1.0
- `grin_ranks` = [52 52 77; 102 102 127; 127 177 202]
- `step_cp_seconds_per_step` = [0.0204 0.0255 0.0289; 0.0526 0.0638 0.0789; 0.0771 0.153 0.118]
- `step_dense_seconds_per_step` = [0.0956, NaN, NaN]
- `step_quadrature_seconds_per_step` = [0.225, 0.453, 0.541]
- `step_rank_agreement_with_gpu` = 1.0
- `step_ranks` = [52 52 77; 102 127 177; 127 177 227]

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 38.36
- `run_seconds` = 76.7
- `tied_cp_error` = 0.00047805098404618535
- `tied_cp_fit_seconds` = 47.7
- `tied_cp_rank` = 202

### `cpu_versions/full_field_vs_cp_modal_cpu`

- `modal_ms_per_step` = 1218.2
- `modal_seconds` = 121.8

### `cpu_versions/manymode_prop_cpu`

- `energy_ratio` = 1.0000261881313355
- `ms_per_step` = 1333.1
- `properties_seconds` = 74.9
- `run_seconds` = 133.3

### `cpu_versions/stochastic_example_cpu`

- `ensemble_relative_photon_spread` = 0.0007367611981817829
- `ensemble_seconds` = 123.1
- `matched_trajectory_steps_per_second` = 9.728
- `trajectory_steps_per_second` = 16.243

