# Step 21 — E04 Blind Final Evaluation

**Formal E04 blind evaluation.**

Pre-registered Step 21 candidate: `geo_proto_e2e + V3`, source-only Rule A `R < 5.0`. P1 did not approve its separate `R < 2.0` candidate for freezing.
10 subjects, 270 clips, 17 joints, 50 frames; all pose errors are in mm.
Candidate and internal controls only. External baselines were not read or scored.
Source R (XYZ): 0.899 / 18.954 / 158.452; locks: [True, False, False]; root γ: [0.0, 1.0, 1.0]; T_rel=1.
Within-room permutation hash: **4923349**.

| Model/control | Abs | Root | Rel | PA | Root RMSE XYZ |
|---|---:|---:|---:|---:|---|
| ours_v2 | 353.179 | 326.645 | 114.709 | 97.514 | 321.088 / 65.328 / 121.781 |
| const_sentinel | 357.575 | 329.616 | 117.966 | 101.548 | 321.088 / 68.099 / 128.915 |
| e04_permuted | 359.332 | 329.506 | 121.399 | 103.670 | 321.088 / 69.296 / 128.067 |
| const_root_fused_rel | 355.797 | 329.616 | 114.709 | 97.514 | 321.088 / 68.099 / 128.915 |

## Members and seeds

| Member | Abs | Root | Rel | PA | Root RMSE XYZ |
|---|---:|---:|---:|---:|---|
| ours seed 42 | 352.978 | 326.486 | 114.332 | 97.161 | 321.088 / 65.262 / 121.400 |
| ours seed 43 | 353.264 | 326.704 | 114.931 | 97.627 | 321.088 / 65.268 / 122.235 |
| ours seed 44 | 353.705 | 326.749 | 115.610 | 98.170 | 321.088 / 65.711 / 121.839 |

- Ours mean ± population SD (Abs / Root / Rel / PA): 353.316 ± 0.299 / 326.646 ± 0.115 / 114.957 ± 0.522 / 97.653 ± 0.412

## Paired inference

All exact tests enumerate 1024 flips without a +1 correction. MC control uses 10,000 seed-42 draws with +1 correction. Deltas are left − right; lower is better. Seeds are descriptive replicates, not extra subjects.


### 1_vs_const (m=4)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours_v2 | const_sentinel | abs_mpjpe_mm | -4.396 | 2.144 | 9/10 | 4/1024 | 0.003906 | 0.007812 | 0.003900 | 0.006399 |
| ours_v2 | const_sentinel | root_err_mm | -2.972 | 1.242 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | const_sentinel | rel_mpjpe_mm | -3.257 | 2.035 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | const_sentinel | pa_mpjpe_mm | -4.034 | 1.872 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

### 2_vs_perm (m=4)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours_v2 | e04_permuted | abs_mpjpe_mm | -6.153 | 2.325 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | root_err_mm | -2.861 | 1.517 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | rel_mpjpe_mm | -6.690 | 2.120 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | pa_mpjpe_mm | -6.156 | 2.084 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

### 3a_baselines_abs (m=5)

Not evaluated: the pre-registered family is incomplete (xfi, metafipp, hpeli, dtpose, graphposefi).

### 3b_baselines_pa (m=5)

Not evaluated: the pre-registered family is incomplete (xfi, metafipp, hpeli, dtpose, graphposefi).

## Baseline dynamics and staticization

| Baseline | Mean dynamic cosine | Mean variance ratio | Mean RMS ratio | Static Abs / Root / Rel / PA |
|---|---:|---:|---:|---|

[Per-subject JSON](step21_e04_results.json) · [Summary CSV](step21_e04_summary.csv)
