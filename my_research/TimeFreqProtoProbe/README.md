# 第 17 步｜时频动力学特征与收缩原型路由

- **27 类分类**：完整时频特征的三折 Top-1 / Top-5 为 **23.21% / 64.81%**；第 16a 步幅度时序组合为 7.53% / 30.86%，随机基线为 3.70% / 18.52%。
- **零标签收缩**：相对 MPJPE **113.899 mm**，较常数 -1.458 mm（3/3 折降低，Holm p=0.05009，未证实显著下降）；较置换 -6.890 mm（Holm p=0.0009999）。
- 二态软路由为 114.461 mm（第 16b 步 114.827 mm）；27 类原始软路由为 116.482 mm。常数与真动作 Oracle 复现为 115.356980 与 81.094539 mm。六臂均为静态预测，动态恢复率为 0.000%。

## 跨房间分类与漂移

| 特征 | 维数 | Top-1 | Top-5 | AUROC | 平衡准确率 | Fisher 比 |
|---|---:|---:|---:|---:|---:|---:|
| `doppler_sym_psd` | 54 | 21.36% | 60.74% | 0.961 | 90.28% | 0.1036 |
| `amp_env_temporal` | 25 | 9.75% | 42.84% | 0.919 | 84.35% | 0.0235 |
| `temporal_rhythm` | 26 | 12.35% | 44.57% | 0.849 | 77.04% | 0.0088 |
| `tf_dyn_full` | 105 | 23.21% | 64.81% | 0.975 | 92.69% | 0.0599 |

三折等权；Fisher 比为最终源域标准化空间内的房间间与房间内平方和之比，只作描述。

## Held 结果

每格为相对 MPJPE / PA-MPJPE（mm）。

| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |
|---|---:|---:|---:|---:|---:|---:|
| `constant_geom_median` | 115.357 / 102.716 | 124.859 / 101.248 | 96.353 / 105.652 | 116.283 / 103.856 | 115.554 / 101.717 | 114.234 / 102.574 |
| `tf_binary_soft` | 114.461 / 101.868 | 124.506 / 100.832 | 94.372 / 103.940 | 115.298 / 102.845 | 114.717 / 101.041 | 113.370 / 101.719 |
| `tf_action27_raw` | 116.482 / 99.975 | 125.485 / 98.584 | 98.477 / 102.759 | 113.917 / 99.429 | 116.208 / 98.217 | 119.323 / 102.280 |
| `tf_action27_shrink` | 113.899 / 98.891 | 122.989 / 97.735 | 95.717 / 101.204 | 113.466 / 99.823 | 115.051 / 98.068 | 113.178 / 98.783 |
| `tf_action27_shrink_perm` | 120.789 / 105.444 | 129.506 / 104.691 | 103.354 / 106.950 | 120.556 / 106.416 | 123.108 / 105.502 | 118.702 / 104.413 |
| `oracle_action27_proto` | 81.095 / 65.590 | 89.078 / 66.956 | 65.129 / 62.859 | 79.054 / 64.834 | 84.287 / 66.815 | 79.943 / 65.122 |

| held | C* | T* | γ* | select 相对 MPJPE (mm) | raw C |
|---|---:|---:|---:|---:|---:|
| E01 | 0.1 | 0.5 | 0.5 | 108.213 | 0.1 |
| E02 | 0.3 | 1 | 0.7 | 102.436 | 0.1 |
| E03 | 1 | 2 | 0.7 | 107.280 | 1 |

原始软路由的 C 按 select Top-1 选取；收缩臂联合按 select MPJPE 选取。两者的差异包含选 C 目标的改变。γ 为每折固定值，不是逐样本置信度。

## 30 人配对检验

Δ 为实验臂减对照，单位 mm。10,000 次双侧符号翻转（seed 42），10 项联合 Holm 校正。

| 实验臂 | 对照 | 端点 | Δ (mm) | p | Holm p |
|---|---|---|---:|---:|---:|
| `tf_binary_soft` | `constant_geom_median` | `relative_mpjpe_mm` | -0.896 | 0.00010 | 0.00100 |
| `tf_binary_soft` | `constant_geom_median` | `pa_mpjpe_mm` | -0.847 | 0.00010 | 0.00100 |
| `tf_action27_raw` | `constant_geom_median` | `relative_mpjpe_mm` | +1.125 | 0.34937 | 0.34937 |
| `tf_action27_raw` | `constant_geom_median` | `pa_mpjpe_mm` | -2.740 | 0.01030 | 0.04120 |
| `tf_action27_shrink` | `constant_geom_median` | `relative_mpjpe_mm` | -1.458 | 0.01670 | 0.05009 |
| `tf_action27_shrink` | `constant_geom_median` | `pa_mpjpe_mm` | -3.824 | 0.00010 | 0.00100 |
| `tf_action27_shrink` | `tf_action27_shrink_perm` | `relative_mpjpe_mm` | -6.890 | 0.00010 | 0.00100 |
| `tf_action27_shrink` | `tf_action27_shrink_perm` | `pa_mpjpe_mm` | -6.552 | 0.00010 | 0.00100 |
| `tf_action27_shrink` | `tf_action27_raw` | `relative_mpjpe_mm` | -2.584 | 0.00010 | 0.00100 |
| `tf_action27_shrink` | `tf_action27_raw` | `pa_mpjpe_mm` | -1.084 | 0.08089 | 0.16178 |

## 口径与复现

仅读 E01–E03 原始 CSI 幅相与指定标签缓存。每段按标称 100 Hz 拼接；频谱使用同一录像的复数 CSI 和跨天线共轭乘积，分别去均值、加 Hann 窗、折叠正负频率。绝对幅度包络按 10 包聚合为 10 Hz，未做逐录像 RMS 归一化。极性不变性只对频率镜像成立，不保证去除其他跨房间漂移；标称频率不代表已用时间戳验证包间隔。

各折原型只由 432 段 fit 标签生成。分类器在 432 段 fit 上训练、108 段 select 上选参、540 段源域上重拟合；270 段 held 只用于推理和评分。

在仓库根目录运行（已有结果时用 `--out` 指定新路径）：

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -B my_method/TimeFreqProtoProbe/test_probe.py
python -B -u my_method/TimeFreqProtoProbe/run_probe.py
```

完整结果：[timefreq_proto_E01_E03.json](timefreq_proto_E01_E03.json)；特征缓存：`tf_features_E01_E03.npz`。
