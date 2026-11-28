# Example notebooks: `demo` runs

Written by `run_notebooks.jl` on 2026-11-28 16:01. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=demo`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | nbconvert | pass | 7.8 min | 4 | 38.8 / 35.0 | 2026-11-28T13:30 |
| `squeezing_spectral_filter` | nbconvert | pass | 2.1 min | 4 | 35.0 / 31.5 | 2026-11-28T13:38 |
| `soliton_jitter` | nbconvert | pass | 1.8 min | 4 | 31.5 / 30.0 | 2026-11-28T13:40 |
| `om4_1030` | nbconvert | pass | 7.8 min | 4 | 30.0 / 55.2 | 2026-11-28T13:42 |
| `birefringent_mm_soliton` | nbconvert | pass | 9.3 min | 4 | 44.5 / 26.5 | 2026-11-28T14:38 |
| `cpu_versions/cp_decomp_modecount_cpu` | nbconvert | pass | 12.8 min | 4 | 15.0 / 12.3 | 2026-11-28T12:54 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | nbconvert | pass | 4.2 min | 4 | 12.3 / 16.0 | 2026-11-28T13:07 |
| `cpu_versions/full_field_vs_cp_modal_cpu` | nbconvert | pass | 2.9 min | 4 | 16.0 / 21.2 | 2026-11-28T13:11 |
| `cpu_versions/manymode_prop_cpu` | nbconvert | pass | 6.0 min | 4 | 21.2 / 7.1 | 2026-11-28T13:14 |
| `cpu_versions/stochastic_example_cpu` | nbconvert | pass | 9.8 min | 4 | 7.1 / 44.9 | 2026-11-28T13:20 |

Total wall time: 1.08 h for 10 notebooks.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.00017557299717032082
- `fano_adjoint_dB` = -7.680830087863331
- `fano_autodiff_dB` = -7.680858817310333
- `fano_ensemble_input_only_dB` = -8.968715043439147
- `fano_ensemble_matched_dB` = -4.031961381800962
- `fano_qc_dense_input_dB` = -7.679136712827548
- `fano_qc_input_dB` = -7.680830087863331
- `fano_qc_raman_shot_noise_units` = 0.09984374785622281
- `fano_qc_total_dB` = -5.678553634293411

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.2267676228051052
- `fano_optimal_filter_excess_pump_noise` = 0.3725150027927127
- `fano_optimal_filter_with_raman_legacy` = 0.27134783321135586
- `fano_optimal_filter_with_raman_wigner` = 0.28546811395262667
- `fano_peak_bin` = 1.045351669809462
- `fano_qc_input` = 0.2267676228051053
- `fano_qc_raman` = 0.06276018426240304
- `fano_qc_total` = 0.28952780706750836

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.99019, 0.988389, 0.986838, 0.986157]
- `qc_over_notebook_raman_wigner` = [0.985494, 0.985356, 0.985344, 0.985335]
- `qc_over_notebook_vacuum` = [1.0, 1.0, 1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.00429, 1.00429, 1.00429]
- `t_gh_s2` = [2.1196231861952964e-33, 7.110629279724306e-32, 2.8496387977858865e-31, 7.812222090345991e-31]
- `t_raman_legacy_s2` = [1.051837361626372e-36, 9.735388520256965e-33, 7.239691418640851e-32, 2.3827734814902564e-31]
- `t_raman_wigner_s2` = [1.0563556276513757e-36, 9.777196024185791e-33, 7.270773403733907e-32, 2.3930014532809953e-31]
- `t_vac_s2` = [4.2096235265906544e-32, 1.1686195010896048e-31, 3.2757006502830948e-31, 6.7423607221615795e-31]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.13369090163201186
- `cp1em3_vs_exact_spectra` = 0.0013900305183953518
- `cp21_ms_per_step` = 249.01462925000004
- `cp21_vs_exact_spectra` = 0.0001423593895325047
- `dense_ms_per_step` = 542.2011625
- `dense_vs_quadrature_segment_rel` = 3.4057990595910046e-16
- `quadrature21_float32_ms_per_step` = 40.130614542
- `quadrature_ms_per_step` = 24.731079334

### `birefringent_mm_soliton`

- `adjoint_vs_autodiff_rel` = [9.426e-15, 4.28e-13]
- `benchmark_curve_rel_L2` = [0.01187, 0.006773, 0.01501, 0.00581]
- `benchmark_total_spectrum_rel_L2` = 0.007194670742793037
- `fano_single_bin` = 1.0462392776169986
- `n_out` = 8.795623826104693e7

### `cpu_versions/cp_decomp_modecount_cpu`

- `ellipse_cp_seconds_per_step` = [0.0502 0.06 0.0766; 0.091 0.124 0.173; 0.131 0.193 0.276]
- `ellipse_dense_seconds_per_step` = [2.77, NaN, NaN]
- `ellipse_rank_agreement_with_gpu` = 1.0
- `ellipse_ranks` = [52 77 102; 102 127 227; 127 202 302]
- `grin_cp_seconds_per_step` = [0.0451 0.0757 0.105; 0.0863 0.0918 0.106; 0.12 0.163 0.179]
- `grin_dense_seconds_per_step` = [3.31, NaN, NaN]
- `grin_quadrature_seconds_per_step` = [0.0164, 0.028, 0.0592]
- `grin_rank_agreement_with_gpu` = 1.0
- `grin_ranks` = [52 52 77; 102 102 127; 127 177 202]
- `step_cp_seconds_per_step` = [0.0605 0.0525 0.0802; 0.163 0.159 0.202; 0.193 0.261 0.207]
- `step_dense_seconds_per_step` = [3.46, NaN, NaN]
- `step_quadrature_seconds_per_step` = [1.15, 1.92, 1.76]
- `step_rank_agreement_with_gpu` = 1.0
- `step_ranks` = [52 52 77; 102 127 177; 127 177 227]

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 78.95
- `run_seconds` = 157.9
- `tied_cp_error` = 0.00047805098404618535
- `tied_cp_fit_seconds` = 77.8
- `tied_cp_rank` = 202

### `cpu_versions/full_field_vs_cp_modal_cpu`

- `modal_ms_per_step` = 1559.0
- `modal_seconds` = 155.9

### `cpu_versions/manymode_prop_cpu`

- `energy_ratio` = 1.0000261881313355
- `ms_per_step` = 1190.5
- `properties_seconds` = 60.8
- `run_seconds` = 119.1

### `cpu_versions/stochastic_example_cpu`

- `ensemble_relative_photon_spread` = 0.0007367617106183179
- `ensemble_seconds` = 275.9
- `matched_trajectory_steps_per_second` = 4.062
- `trajectory_steps_per_second` = 7.249

