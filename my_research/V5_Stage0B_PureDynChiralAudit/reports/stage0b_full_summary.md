# Stage 0B 纯动态与手性审计

| 划分 | 臂 | 动态误差 mm | dyn_cos | 手性余弦 | 镜像增益 | 双臂余弦 | 叠加 Rel | 叠加 PA | 叠加 rPA | P2 Rel | OOF 收缩后 Rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LORO | Dyn_amp_m4 | 58.4812 | 0.0599 | 0.0795 | 0.0197 | 0.0713 | 112.6097 | 98.4611 | 103.6301 | 112.5357 | 112.5357 |
| LORO | Dyn_conj_raw_m4 | 58.5165 | 0.0818 | 0.1024 | 0.0206 | 0.0952 | 112.6304 | 98.4335 | 103.5948 | 112.5357 | 112.5357 |
| LORO | Dyn_conj_clutterfree_m4 | 59.0011 | 0.0952 | 0.1162 | 0.0210 | 0.1140 | 112.6553 | 98.3646 | 103.5361 | 112.5357 | 112.5357 |
| LORO_x_pair_LOAO | Dyn_conj_clutterfree_m4 | 65.6551 | 0.0315 | 0.0509 | 0.0195 | 0.0465 | 115.7795 | 100.4460 | 105.6606 | 112.5357 | 112.5357 |

镜像轴来自冻结的 P2 静态相对姿态。手性指标按段用真值选择较优方向。

## LORO 手性门禁与配对检验

- Dyn_amp_m4 · chiral_18 的镜像增益为 +0.0242，未达到 +0.15 门槛。
- Dyn_amp_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0198，未达到 +0.15 门槛。
- Dyn_conj_raw_m4 · chiral_18 的镜像增益为 +0.0236，未达到 +0.15 门槛。
- Dyn_conj_raw_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0228，未达到 +0.15 门槛。
- Dyn_conj_clutterfree_m4 · chiral_18 的镜像增益为 +0.0254，未达到 +0.15 门槛。
- Dyn_conj_clutterfree_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0202，未达到 +0.15 门槛。

| 臂 | 检验族 | 对照 | Rel 改善 mm | Holm p | 胜场 |
|---|---|---|---:|---:|---:|
| Dyn_amp_m4 | raw_composition_Rel | p2_only | -0.0740 | 0.030497 | 11/30 |
| Dyn_amp_m4 | raw_composition_Rel | output_time_reverse | +0.1663 | 0.000900 | 26/30 |
| Dyn_amp_m4 | raw_composition_Rel | input_frame_shuffle | +0.1649 | 0.000900 | 28/30 |
| Dyn_conj_raw_m4 | raw_composition_Rel | p2_only | -0.0946 | 0.006399 | 11/30 |
| Dyn_conj_raw_m4 | raw_composition_Rel | output_time_reverse | +0.2412 | 0.000900 | 28/30 |
| Dyn_conj_raw_m4 | raw_composition_Rel | input_frame_shuffle | +0.2272 | 0.000900 | 28/30 |
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | p2_only | -0.1196 | 0.000900 | 8/30 |
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | output_time_reverse | +0.2923 | 0.000900 | 29/30 |
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | input_frame_shuffle | +0.2759 | 0.000900 | 29/30 |
| Dyn_amp_m4 | source_oof_scaled_composition_Rel | p2_only | +0.0000 | 1.000000 | 0/30 |
| Dyn_amp_m4 | source_oof_scaled_composition_Rel | output_time_reverse | +0.0000 | 1.000000 | 0/30 |
| Dyn_amp_m4 | source_oof_scaled_composition_Rel | input_frame_shuffle | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_raw_m4 | source_oof_scaled_composition_Rel | p2_only | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_raw_m4 | source_oof_scaled_composition_Rel | output_time_reverse | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_raw_m4 | source_oof_scaled_composition_Rel | input_frame_shuffle | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | p2_only | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | output_time_reverse | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | input_frame_shuffle | +0.0000 | 1.000000 | 0/30 |

Chiral scores use held-out GT to select the better orientation for each metric.

## LORO_x_pair_LOAO 手性门禁与配对检验

- Dyn_conj_clutterfree_m4 · chiral_18 的镜像增益为 +0.0241，未达到 +0.15 门槛。
- Dyn_conj_clutterfree_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0203，未达到 +0.15 门槛。

| 臂 | 检验族 | 对照 | Rel 改善 mm | Holm p | 胜场 |
|---|---|---|---:|---:|---:|
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | p2_only | -3.2438 | 0.000300 | 0/30 |
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | output_time_reverse | +0.1901 | 0.000300 | 28/30 |
| Dyn_conj_clutterfree_m4 | raw_composition_Rel | input_frame_shuffle | +0.2443 | 0.000300 | 28/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | p2_only | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | output_time_reverse | +0.0000 | 1.000000 | 0/30 |
| Dyn_conj_clutterfree_m4 | source_oof_scaled_composition_Rel | input_frame_shuffle | +0.0000 | 1.000000 | 0/30 |

Dynamic decoder and OOF folds exclude held actions. Frozen historical P2 saw those actions in its source rooms.
