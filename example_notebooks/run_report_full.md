# Example notebooks: `full` runs

Written by `run_notebooks.jl` on 2026-11-29 11:40. Machine: Apple M5, 10 cores (Sys.CPU_THREADS = 4), 32 GB memory, Julia 1.12.5, Darwin. Each notebook ran in a fresh process with `PP_NOTEBOOK_SIZE=full`; `script` runs the code cells as a script, `nbconvert` executes the notebook in Jupyter. The load average (1 min) at the start and end of each run shows how busy the machine was.

| notebook | mode | status | wall time | threads | load start/end | started |
|---|---|---|---|---|---|---|
| `step_index_squeezing` | nbconvert | pass | 4.3 min | 4 | 6.2 / 5.1 | 2026-11-28T18:37 |
| `squeezing_spectral_filter` | nbconvert | pass | 1.5 min | 4 | 5.1 / 3.2 | 2026-11-28T18:41 |
| `soliton_jitter` | nbconvert | pass | 1.9 min | 4 | 2.7 / 2.7 | 2026-11-28T20:45 |
| `om4_1030` | nbconvert | pass | 31.0 min | 4 | 3.7 / 6.0 | 2026-11-28T20:01 |
| `birefringent_mm_soliton` | nbconvert | pass | 9.0 min | 4 | 6.0 / 4.2 | 2026-11-28T20:32 |
| `cpu_versions/cp_decomposition_30mode_soliton_cpu` | nbconvert | pass | 1.32 h | 4 | 36.3 / 53.4 | 2026-11-28T15:16 |
| `cpu_versions/full_field_vs_cp_modal_cpu` | nbconvert | pass | 18.9 min | 4 | 9.3 / 6.2 | 2026-11-29T11:21 |
| `cpu_versions/manymode_prop_cpu` | nbconvert | pass | 3.28 h | 6 | 6.8 / 11.3 | 2026-11-28T13:21 |

Total wall time: 5.71 h for 8 notebooks.

Not run at this size: `cpu_versions/cp_decomp_modecount_cpu`, `cpu_versions/stochastic_example_cpu`.

## Key results

The `RESULT` lines that each notebook prints at its end.

### `step_index_squeezing`

- `cp_vs_dense_spectrum_rel_L2` = 0.00017557343178282024
- `fano_adjoint_dB` = -7.680832281942401
- `fano_autodiff_dB` = -7.680861254246308
- `fano_ensemble_input_only_dB` = -7.69996111702111
- `fano_ensemble_matched_dB` = -4.287837666944665
- `fano_qc_dense_input_dB` = -7.679138920263946
- `fano_qc_input_dB` = -7.6808322819424015
- `fano_qc_raman_shot_noise_units` = 0.09984378504913369
- `fano_qc_total_dB` = -5.678554429731795

### `squeezing_spectral_filter`

- `fano_optimal_filter` = 0.2267695657604956
- `fano_optimal_filter_excess_pump_noise` = 0.3725307590000896
- `fano_optimal_filter_with_raman_legacy` = 0.2713475362470414
- `fano_optimal_filter_with_raman_wigner` = 0.2854670025219832
- `fano_peak_bin` = 1.0453514630535186
- `fano_qc_input` = 0.22676956576049556
- `fano_qc_raman` = 0.06275998998774607
- `fano_qc_total` = 0.28952955574824163

### `soliton_jitter`

- `qc_over_notebook_gordon_haus` = [0.995046, 0.994704, 0.994132, 0.993661, 0.993342, 0.993134, 0.992996, 0.992901]
- `qc_over_notebook_raman_wigner` = [0.992721, 0.99259, 0.992586, 0.992583, 0.99258, 0.992577, 0.992575, 0.992573]
- `qc_over_notebook_vacuum` = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
- `raman_wigner_over_legacy` = [1.0043, 1.0043, 1.00429, 1.00429, 1.00429, 1.00429, 1.00429, 1.00429]
- `t_gh_s2` = [2.1092775683560578e-33, 2.6974952312902293e-32, 7.069459337412212e-32, 1.5037524786516776e-31, 2.830906457426972e-31, 4.858915348434238e-31, 7.758191664916112e-31, 1.1699182991487676e-30]
- `t_raman_legacy_s2` = [1.0441416603902375e-36, 1.3894468302258867e-33, 9.664118629070594e-33, 3.1075711881469503e-32, 7.186656395992281e-32, 1.3827364880989494e-31, 2.365317075204863e-31, 3.728760950739039e-31]
- `t_raman_wigner_s2` = [1.048626868754428e-36, 1.3954145842071243e-33, 9.70561998582649e-33, 3.120914397656915e-32, 7.217510570732584e-32, 1.3886723261019181e-31, 2.3754700787438887e-31, 3.7447653238568508e-31]
- `t_vac_s2` = [4.2096235265906495e-32, 6.2486797565136e-32, 1.1686194989877845e-31, 2.0522252661645984e-31, 3.275700478774915e-31, 4.839068631767103e-31, 6.742358829686696e-31, 8.98559831302164e-31]

### `om4_1030`

- `cp1em1_vs_exact_spectra` = 0.1336907221616254
- `cp1em3_vs_exact_spectra` = 0.0013900278324031252
- `cp21_ms_per_step` = 144.83336674580002
- `cp21_vs_exact_spectra` = 0.0003952217399870477
- `dense_ms_per_step` = 19.07541665
- `dense_vs_quadrature_segment_rel` = 2.774460923386327e-16
- `quadrature21_float32_ms_per_step` = 15.899514025
- `quadrature_ms_per_step` = 8.9738921875

### `birefringent_mm_soliton`

- `adjoint_vs_autodiff_rel` = [4.391e-14, 9.943e-12]
- `benchmark_curve_rel_L2` = [0.002315, 0.003523, 0.003596, 0.00261]
- `benchmark_total_spectrum_rel_L2` = 0.0019394857075203404
- `fano_single_bin` = 1.0489910384889414
- `n_out` = 8.715882129207116e7

### `cpu_versions/cp_decomposition_30mode_soliton_cpu`

- `ms_per_step` = 203.65
- `run_seconds` = 4073.1
- `tied_cp_error` = 0.0001511447493828989
- `tied_cp_fit_seconds` = 650.2
- `tied_cp_rank` = 202
- `total_spectrum_vs_external` = 0.007451307827851731
- `total_spectrum_vs_gpu_dense` = 0.0063918100072943755

### `cpu_versions/full_field_vs_cp_modal_cpu`

- `gpu_dense_mean_wavelength_nm` = 1576.7
- `gpu_dense_rms_width_nm` = 36.4
- `mean_wavelength_nm` = 1574.9
- `modal_ms_per_step` = 895.0
- `modal_seconds` = 1118.7
- `rms_width_nm` = 33.7
- `vs_gpu_0p0001_group_spectra` = 0.20017845216273508
- `vs_gpu_0p0001_total_spectrum` = 0.09950081025456972
- `vs_gpu_0p01_group_spectra` = 0.1994431414448635
- `vs_gpu_0p01_total_spectrum` = 0.0986125737038198
- `vs_gpu_dense_group_spectra` = 0.19987159889486367
- `vs_gpu_dense_total_spectrum` = 0.09911272650706715
- `vs_gpu_ff_group_spectra` = 0.1996564228064302
- `vs_gpu_ff_total_spectrum` = 0.09884261007551798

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

