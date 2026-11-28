# Example notebooks: `full` runs

Written by `run_notebooks.jl` on 2026-11-28 16:38. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=full`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | nbconvert | pass | 31.7 min | 4 | 23.1 / 50.3 | 2026-11-28T14:06 |
| `squeezing_spectral_filter` | nbconvert | pass | 3.4 min | 4 | 22.6 / 24.2 | 2026-11-28T13:59 |
| `soliton_jitter` | nbconvert | pass | 3.9 min | 4 | 23.1 / 23.1 | 2026-11-28T14:02 |
| `om4_1030` | nbconvert | pass | 28.6 min | 4 | 6.7 / 17.4 | 2026-11-28T12:50 |
| `birefringent_mm_soliton` | nbconvert | pass | 28.8 min | 4 | 26.5 / 38.0 | 2026-11-28T14:47 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | nbconvert | pass | 1.32 h | 4 | 36.3 / 53.4 | 2026-11-28T15:16 |
| `cpu_versions/manymode_prop_cpu` | nbconvert | pass | 3.28 h | 6 | 6.8 / 11.3 | 2026-11-28T13:21 |

Total wall time: 6.20 h for 7 notebooks.

Not run at this size: `cpu_versions/cp_decomp_modecount_cpu`, `cpu_versions/full_field_vs_cp_modal_cpu`, `cpu_versions/stochastic_example_cpu`.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.0001755736953533604
- `fano_adjoint_dB` = -7.680829828823996
- `fano_autodiff_dB` = -7.680858802114837
- `fano_ensemble_input_only_dB` = -7.6999603785570025
- `fano_ensemble_matched_dB` = -5.300484181240823
- `fano_qc_dense_input_dB` = -7.679136449095523
- `fano_qc_input_dB` = -7.680829828823995
- `fano_qc_raman_shot_noise_units` = 0.09984366805591514
- `fano_qc_total_dB` = -5.678554749192801

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.22676956576058566
- `fano_optimal_filter_excess_pump_noise` = 0.37253075900089044
- `fano_optimal_filter_with_raman_legacy` = 0.27134753624710556
- `fano_optimal_filter_with_raman_wigner` = 0.28546700252204116
- `fano_peak_bin` = 1.0453514630534717
- `fano_qc_input` = 0.22676956576058566
- `fano_qc_raman` = 0.06275998998770645
- `fano_qc_total` = 0.2895295557482921

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.995046, 0.994704, 0.994132, 0.993661, 0.993342, 0.993134, 0.992996, 0.992901]
- `qc_over_notebook_raman_wigner` = [0.992721, 0.99259, 0.992586, 0.992583, 0.99258, 0.992577, 0.992575, 0.992573]
- `qc_over_notebook_vacuum` = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.0043, 1.00429, 1.00429, 1.00429, 1.00429, 1.00429, 1.00429]
- `t_gh_s2` = [2.109277568356057e-33, 2.6974952312902293e-32, 7.069459337412212e-32, 1.5037524786516787e-31, 2.83090645742697e-31, 4.858915348434239e-31, 7.758191664916116e-31, 1.169918299148768e-30]
- `t_raman_legacy_s2` = [1.0441416603902375e-36, 1.3894468302258869e-33, 9.664118629070594e-33, 3.107571188146951e-32, 7.186656395992278e-32, 1.3827364880989498e-31, 2.365317075204864e-31, 3.7287609507390414e-31]
- `t_raman_wigner_s2` = [1.048626868754428e-36, 1.3954145842071246e-33, 9.705619985826491e-33, 3.1209143976569153e-32, 7.217510570732581e-32, 1.3886723261019186e-31, 2.37547007874389e-31, 3.744765323856853e-31]
- `t_vac_s2` = [4.2096235265906495e-32, 6.2486797565136e-32, 1.1686194989877848e-31, 2.052225266164599e-31, 3.275700478774914e-31, 4.839068631767104e-31, 6.742358829686698e-31, 8.985598313021648e-31]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.1336907221471287
- `cp1em3_vs_exact_spectra` = 0.0013900278320665978
- `cp21_ms_per_step` = 93.28824698749999
- `cp21_vs_exact_spectra` = 0.0003949105377431321
- `dense_ms_per_step` = 402.84525835
- `dense_vs_quadrature_segment_rel` = 2.6878917664938314e-16
- `quadrature21_float32_ms_per_step` = 25.941974970899995
- `quadrature_ms_per_step` = 14.490404570800003

### `birefringent_mm_soliton`

- `adjoint_vs_autodiff_rel` = [4.327e-14, 9.942e-12]
- `benchmark_curve_rel_L2` = [0.002315, 0.003523, 0.003596, 0.00261]
- `benchmark_total_spectrum_rel_L2` = 0.0019394857075209712
- `fano_single_bin` = 1.048991038488942
- `n_out` = 8.715882129207121e7

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 203.65
- `run_seconds` = 4073.1
- `tied_cp_error` = 0.0001511447493828989
- `tied_cp_fit_seconds` = 650.2
- `tied_cp_rank` = 202
- `total_spectrum_vs_external` = 0.007451307827851731
- `total_spectrum_vs_gpu_dense` = 0.0063918100072943755

### `cpu_versions/manymode_prop_cpu`

- `energy_ratio` = 0.9729428963927736
- `intensity_vs_GPU_CP(1e-1)_output` = 0.06979251045370337
- `intensity_vs_GPU_CP(1e-3)_output` = 0.00470841350444301
- `intensity_vs_input` = 2.0907761536159172e-7
- `ms_per_step` = 1156.2
- `properties_seconds` = 77.4
- `run_seconds` = 11562.3
- `vs_gpu_CP(1e-1)_per_mode_spectra` = 0.14205412534031983
- `vs_gpu_CP(1e-1)_total_spectrum` = 0.0344286268487708
- `vs_gpu_CP(1e-3)_per_mode_spectra` = 0.01425482330955472
- `vs_gpu_CP(1e-3)_total_spectrum` = 0.004459953084644411

