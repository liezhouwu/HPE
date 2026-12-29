# Step 21 — E04 Blind Final Evaluation

**Synthetic smoke only (no real data; not a benchmark result).**

Pre-registered Step 21 candidate: `geo_proto_e2e + V3`, source-only Rule A `R < 5.0`. P1 did not approve its separate `R < 2.0` candidate for freezing.
10 subjects, 270 clips, 17 joints, 50 frames; all pose errors are in mm. Five official baselines use WiFi only; seed 42 is primary.
Source R (XYZ): 0.000 / 35.699 / 172.274; locks: [True, False, False]; root γ: [0.0, 1.0, 1.0]; T_rel=1.
Within-room permutation hash: **4923349**.

| Model/control | Abs | Root | Rel | PA | Root RMSE XYZ |
|---|---:|---:|---:|---:|---|
| ours_v2 | 500.600 | 500.546 | 6.709 | 1.515 | 500.362 / 19.922 / 14.325 |
| const_sentinel | 521.749 | 510.166 | 110.500 | 104.844 | 500.362 / 52.696 / 86.923 |
| e04_permuted | 537.978 | 518.022 | 152.147 | 126.743 | 500.362 / 70.931 / 116.836 |
| const_root_fused_rel | 510.217 | 510.166 | 6.709 | 1.515 | 500.362 / 52.696 / 86.923 |
| hpeli | 1702.487 | 1439.483 | 387.358 | 218.656 | 840.996 / 860.981 / 791.811 |

## Members and seeds

| Member | Abs | Root | Rel | PA | Root RMSE XYZ |
|---|---:|---:|---:|---:|---|
| ours seed 42 | 500.600 | 500.546 | 6.709 | 1.515 | 500.362 / 19.922 / 14.325 |
| hpeli seed 42 | 1702.487 | 1439.483 | 387.358 | 218.656 | 840.996 / 860.981 / 791.811 |

## Paired inference

All exact tests enumerate 1024 flips without a +1 correction. MC control uses 10,000 seed-42 draws with +1 correction. Deltas are left − right; lower is better. Seeds are descriptive replicates, not extra subjects.


### 1_vs_const (m=4)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours_v2 | const_sentinel | abs_mpjpe_mm | -21.149 | 0.777 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | const_sentinel | root_err_mm | -9.620 | 0.378 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | const_sentinel | rel_mpjpe_mm | -103.791 | 0.000 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | const_sentinel | pa_mpjpe_mm | -103.329 | 0.000 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

### 2_vs_perm (m=4)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours_v2 | e04_permuted | abs_mpjpe_mm | -37.378 | 6.158 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | root_err_mm | -17.476 | 2.243 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | rel_mpjpe_mm | -145.438 | 6.507 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | e04_permuted | pa_mpjpe_mm | -125.229 | 5.507 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

### 3a_baselines_abs (m=5)

Not evaluated: the pre-registered family is incomplete (xfi, metafipp, dtpose, graphposefi).

### 3b_baselines_pa (m=5)

Not evaluated: the pre-registered family is incomplete (xfi, metafipp, dtpose, graphposefi).

### baseline_hpeli_4metrics (m=4)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ours_v2 | hpeli | abs_mpjpe_mm | -1201.887 | 10.577 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | hpeli | root_err_mm | -938.937 | 8.341 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | hpeli | rel_mpjpe_mm | -380.649 | 0.091 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| ours_v2 | hpeli | pa_mpjpe_mm | -217.141 | 0.019 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

## Baseline dynamics and staticization

| Baseline | Mean dynamic cosine | Mean variance ratio | Mean RMS ratio | Static Abs / Root / Rel / PA |
|---|---:|---:|---:|---|
| hpeli | -0.0017 | 1.5122 | 1.2281 | 1702.475 / 1439.474 / 387.250 / 218.637 |

### hpeli: static − original (separate four-endpoint Holm family)

| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hpeli_static | hpeli | abs_mpjpe_mm | -0.011 | 0.000 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| hpeli_static | hpeli | root_err_mm | -0.010 | 0.001 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| hpeli_static | hpeli | rel_mpjpe_mm | -0.108 | 0.003 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |
| hpeli_static | hpeli | pa_mpjpe_mm | -0.019 | 0.001 | 10/10 | 2/1024 | 0.001953 | 0.007812 | 0.001600 | 0.006399 |

[Per-subject JSON](step21_e04_results.json) · [Summary CSV](step21_e04_summary.csv)
