# Example notebooks: `smoke` runs

Written by `run_notebooks.jl` on 2026-11-29 11:19. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=smoke`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | script | pass | 40.2 s | 4 | 3.4 / 11.5 | 2026-11-28T18:05 |
| `squeezing_spectral_filter` | script | pass | 15.6 s | 4 | 11.5 / 9.4 | 2026-11-28T18:06 |
| `soliton_jitter` | script | pass | 15.1 s | 4 | 9.4 / 7.7 | 2026-11-28T18:06 |
| `om4_1030` | script | pass | 23.1 s | 4 | 7.7 / 5.7 | 2026-11-28T18:06 |
| `birefringent_mm_soliton` | script | pass | 12.1 s | 4 | 5.7 / 5.5 | 2026-11-28T18:07 |
| `cpu_versions/cp_decomp_modecount_cpu` | script | pass | 27.6 s | 4 | 5.5 / 4.6 | 2026-11-28T18:07 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | script | pass | 15.6 s | 4 | 4.6 / 4.1 | 2026-11-28T18:07 |
| `cpu_versions/full_field_vs_cp_modal_cpu` | script | pass | 16.6 s | 4 | 13.7 / 12.3 | 2026-11-29T11:18 |
| `cpu_versions/manymode_prop_cpu` | script | pass | 13.6 s | 4 | 3.9 / 3.5 | 2026-11-28T18:08 |
| `cpu_versions/stochastic_example_cpu` | script | pass | 15.6 s | 4 | 3.5 / 3.1 | 2026-11-28T18:08 |

Total wall time: 3.3 min for 10 notebooks.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.00016325254942516895
- `fano_adjoint_dB` = -7.774735997656532
- `fano_autodiff_dB` = 3.574562905686847
- `fano_ensemble_input_only_dB` = -6.869997641142957
- `fano_ensemble_matched_dB` = -9.660274912815861
- `fano_qc_dense_input_dB` = -7.773759749055737
- `fano_qc_input_dB` = -7.774735997656535
- `fano_qc_raman_shot_noise_units` = 0.10548315396594748
- `fano_qc_total_dB` = -5.647169986166477

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.260380130172185
- `fano_optimal_filter_excess_pump_noise` = 0.6717793142067348
- `fano_optimal_filter_with_raman_legacy` = 0.30718910406808647
- `fano_optimal_filter_with_raman_wigner` = 0.32248679705571054
- `fano_peak_bin` = 1.0459028529713772
- `fano_qc_input` = 0.260380130172185
- `fano_qc_raman` = 0.06562452767080139
- `fano_qc_total` = 0.3260046578429864

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.954518, 0.95175]
- `qc_over_notebook_raman_wigner` = [0.933515, 0.932489]
- `qc_over_notebook_vacuum` = [1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.00426]
- `t_gh_s2` = [2.1992538954881143e-33, 2.870299630020983e-32]
- `t_raman_legacy_s2` = [9.839944955258042e-37, 1.2921896749420903e-33]
- `t_raman_wigner_s2` = [9.882209163395277e-37, 1.2976980308659195e-33]
- `t_vac_s2` = [4.2096235192593154e-32, 6.248678362185019e-32]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.13055953124114694
- `cp1em3_vs_exact_spectra` = 0.0014042161274772326
- `cp21_ms_per_step` = 31.675758350000002
- `cp21_vs_exact_spectra` = 0.0001430048825105435
- `dense_ms_per_step` = 1.6002290000000001
- `dense_vs_quadrature_segment_rel` = 8.295096434441453e-16
- `quadrature21_float32_ms_per_step` = 52.23223959999999
- `quadrature_ms_per_step` = 127.6363396

### `birefringent_mm_soliton`

- `benchmark_curve_rel_L2` = [0.3093, 0.1854, 0.3031, 0.1997]
- `benchmark_total_spectrum_rel_L2` = 0.1647522357872685
- `fano_single_bin` = 1.0640949701619709
- `n_out` = 1.1074146694177358e8

### `cpu_versions/cp_decomp_modecount_cpu`

- `ellipse_cp_seconds_per_step` = [0.00218; 0.00258;;]
- `ellipse_dense_seconds_per_step` = [0.00173, 0.00374]
- `ellipse_rank_agreement_with_gpu` = nothing
- `ellipse_ranks` = [27; 27;;]
- `grin_cp_seconds_per_step` = [0.0022; 0.00349;;]
- `grin_dense_seconds_per_step` = [0.00176, 0.00404]
- `grin_quadrature_seconds_per_step` = [0.00188, 0.00286]
- `grin_rank_agreement_with_gpu` = nothing
- `grin_ranks` = [27; 52;;]
- `step_cp_seconds_per_step` = [0.00215; 0.00345;;]
- `step_dense_seconds_per_step` = [0.0017, 0.00396]
- `step_quadrature_seconds_per_step` = [0.0147, 0.0491]
- `step_rank_agreement_with_gpu` = nothing
- `step_ranks` = [27; 52;;]

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 157.5
- `run_seconds` = 3.1
- `tied_cp_error` = 0.02636391403687055
- `tied_cp_fit_seconds` = 1.5
- `tied_cp_rank` = 30

### `cpu_versions/full_field_vs_cp_modal_cpu`

- `modal_ms_per_step` = 625.4
- `modal_seconds` = 6.3

### `cpu_versions/manymode_prop_cpu`

- `energy_ratio` = 0.9999955585617278
- `ms_per_step` = 286.3
- `properties_seconds` = 5.2
- `run_seconds` = 2.9

### `cpu_versions/stochastic_example_cpu`

- `ensemble_relative_photon_spread` = 0.0008210512660951061
- `ensemble_seconds` = 1.2
- `matched_trajectory_steps_per_second` = 50.308
- `trajectory_steps_per_second` = 65.816

