# Stage 0B 纯动态与手性审计

| 划分 | 臂 | 动态误差 mm | dyn_cos | 手性余弦 | 镜像增益 | 双臂余弦 | 叠加 Rel | 叠加 PA | 叠加 rPA | P2 Rel | OOF 收缩后 Rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LORO | Dyn_amp_m4 | 70.6921 | 0.0153 | 0.0321 | 0.0168 | 0.0193 | 119.0254 | 103.7832 | 108.6343 | 112.7729 | 112.7729 |
| LORO | Dyn_conj_raw_m4 | 68.5585 | 0.0317 | 0.0499 | 0.0182 | 0.0452 | 118.0399 | 102.9265 | 107.8044 | 112.7729 | 112.7729 |
| LORO | Dyn_conj_clutterfree_m4 | 74.1391 | 0.0387 | 0.0569 | 0.0182 | 0.0581 | 121.2542 | 104.9596 | 109.9214 | 112.7729 | 112.7729 |

镜像轴来自冻结的 P2 静态相对姿态。手性指标按段用真值选择较优方向。

## LORO 手性门禁与配对检验

- Dyn_amp_m4 · chiral_18 的镜像增益为 +0.0211，未达到 +0.15 门槛。
- Dyn_amp_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0188，未达到 +0.15 门槛。
- Dyn_conj_raw_m4 · chiral_18 的镜像增益为 +0.0222，未达到 +0.15 门槛。
- Dyn_conj_raw_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0219，未达到 +0.15 门槛。
- Dyn_conj_clutterfree_m4 · chiral_18 的镜像增益为 +0.0222，未达到 +0.15 门槛。
- Dyn_conj_clutterfree_m4 · weak_dyn_cos_lt_005 的镜像增益为 +0.0185，未达到 +0.15 门槛。

Chiral scores use held-out GT to select the better orientation for each metric.

Smoke 覆盖 E01 的 10 名受试者与 270 段，作为流程验证。N=30 检验随 Full 运行。
