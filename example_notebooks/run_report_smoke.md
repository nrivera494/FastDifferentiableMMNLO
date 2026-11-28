# Example notebooks: `smoke` runs

Written by `run_notebooks.jl` on 2026-11-28 16:01. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=smoke`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | script | pass | 1.5 min | 4 | 48.9 / 113.1 | 2026-11-28T15:24 |
| `squeezing_spectral_filter` | script | pass | 43.7 s | 4 | 113.1 / 80.4 | 2026-11-28T15:26 |
| `soliton_jitter` | script | pass | 41.7 s | 4 | 80.4 / 61.0 | 2026-11-28T15:26 |
| `om4_1030` | script | pass | 52.8 s | 4 | 61.0 / 63.1 | 2026-11-28T15:27 |
| `birefringent_mm_soliton` | script | pass | 39.2 s | 4 | 63.1 / 53.4 | 2026-11-28T15:28 |
| `cpu_versions/cp_decomp_modecount_cpu` | script | pass | 1.3 min | 4 | 53.4 / 44.8 | 2026-11-28T15:29 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | script | pass | 32.7 s | 4 | 44.8 / 47.7 | 2026-11-28T15:30 |
| `cpu_versions/full_field_vs_cp_modal_cpu` | script | pass | 33.7 s | 4 | 47.7 / 47.1 | 2026-11-28T15:30 |
| `cpu_versions/manymode_prop_cpu` | script | pass | 28.2 s | 4 | 47.1 / 47.4 | 2026-11-28T15:31 |
| `cpu_versions/stochastic_example_cpu` | script | pass | 32.2 s | 4 | 47.4 / 50.4 | 2026-11-28T15:31 |

Total wall time: 7.8 min for 10 notebooks.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.00016325279137950217
- `fano_adjoint_dB` = -7.774736595526787
- `fano_autodiff_dB` = 3.5746781209234015
- `fano_ensemble_input_only_dB` = -6.870032587774453
- `fano_ensemble_matched_dB` = -4.6020195212481045
- `fano_qc_dense_input_dB` = -7.773760334335121
- `fano_qc_input_dB` = -7.774736595526787
- `fano_qc_raman_shot_noise_units` = 0.10548307432952451
- `fano_qc_total_dB` = -5.647171614286915

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.26038013017238815
- `fano_optimal_filter_excess_pump_noise` = 0.671779314208521
- `fano_optimal_filter_with_raman_legacy` = 0.3071891040682896
- `fano_optimal_filter_with_raman_wigner` = 0.3224867970559173
- `fano_peak_bin` = 1.045902852971376
- `fano_qc_input` = 0.26038013017238815
- `fano_qc_raman` = 0.06562452767079241
- `fano_qc_total` = 0.32600465784318056

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.954518, 0.95175]
- `qc_over_notebook_raman_wigner` = [0.933515, 0.932489]
- `qc_over_notebook_vacuum` = [1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.00426]
- `t_gh_s2` = [2.1992538954881143e-33, 2.870299630020983e-32]
- `t_raman_legacy_s2` = [9.839944955258045e-37, 1.2921896749420903e-33]
- `t_raman_wigner_s2` = [9.882209163395277e-37, 1.2976980308659195e-33]
- `t_vac_s2` = [4.209623519259315e-32, 6.248678362185019e-32]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.13055953122960087
- `cp1em3_vs_exact_spectra` = 0.0014042161271326248
- `cp21_ms_per_step` = 111.48440415
- `cp21_vs_exact_spectra` = 0.00014294011502514732
- `dense_ms_per_step` = 77.8929795
- `dense_vs_quadrature_segment_rel` = 8.150619260528559e-16
- `quadrature21_float32_ms_per_step` = 127.7046229
- `quadrature_ms_per_step` = 308.78680415

### `birefringent_mm_soliton`

- `benchmark_curve_rel_L2` = [0.3093, 0.1854, 0.3031, 0.1997]
- `benchmark_total_spectrum_rel_L2` = 0.16475223578726875
- `fano_single_bin` = 1.0640949701619695
- `n_out` = 1.1074146694177364e8

### `cpu_versions/cp_decomp_modecount_cpu`

- `ellipse_cp_seconds_per_step` = [0.0491; 0.0532;;]
- `ellipse_dense_seconds_per_step` = [0.158, 0.725]
- `ellipse_rank_agreement_with_gpu` = nothing
- `ellipse_ranks` = [27; 27;;]
- `grin_cp_seconds_per_step` = [0.0281; 0.0367;;]
- `grin_dense_seconds_per_step` = [0.165, 0.677]
- `grin_quadrature_seconds_per_step` = [0.0185, 0.00933]
- `grin_rank_agreement_with_gpu` = nothing
- `grin_ranks` = [27; 52;;]
- `step_cp_seconds_per_step` = [0.0195; 0.0154;;]
- `step_dense_seconds_per_step` = [0.174, 0.741]
- `step_quadrature_seconds_per_step` = [0.203, 0.335]
- `step_rank_agreement_with_gpu` = nothing
- `step_ranks` = [27; 52;;]

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 415.4
- `run_seconds` = 8.3
- `tied_cp_error` = 0.02636391403687055
- `tied_cp_fit_seconds` = 4.1
- `tied_cp_rank` = 30

### `cpu_versions/full_field_vs_cp_modal_cpu`

- `modal_ms_per_step` = 1377.8
- `modal_seconds` = 13.8

### `cpu_versions/manymode_prop_cpu`

- `energy_ratio` = 0.9999955585617278
- `ms_per_step` = 788.5
- `properties_seconds` = 5.9
- `run_seconds` = 7.9

### `cpu_versions/stochastic_example_cpu`

- `ensemble_relative_photon_spread` = 0.000821053329499392
- `ensemble_seconds` = 2.9
- `matched_trajectory_steps_per_second` = 19.61
- `trajectory_steps_per_second` = 27.252

