# 第 18b 步：SpecCNNProtoProbe

## 结论

- **跨房间分类 Top-1：** CNN 相对 TF105 为 -2.22 个百分点。
- **是否显著超过 113.096 mm 基线：** 否。CNN 相对复现的 TF105 基线变化 +0.495 mm，Holm p=0.08969。
- **融合：** 相对 TF105 为 -0.480 mm（Holm p=0.0009999），相对 CNN 为 -0.974 mm（描述性比较，无预设配对检验）。Inner-LORO 的 α：E01=0.5, E02=0.25, E03=0.25。
  融合的点估计低于两个单臂，支持互补的可能；与 CNN 的差异尚未做显著性检验。
- 所有预测均为录像级静态相对姿态；不代表帧同步动态恢复、绝对定位或 E04 泛化。

## Held 27 类分类

AUROC 以 18 个大动作概率之和为得分；二分类准确率用固定 0.5 阈值。

| 分组 | 实验臂 | Top-1 | Top-5 | 大动作 vs 静根 AUROC | 二分类准确率 |
|---|---|---:|---:|---:|---:|
| overall | `ce_tf105_entropy` | 23.70% | 65.19% | 0.9626 | 92.22% |
| overall | `spec_cnn_entropy` | 21.48% | 65.68% | 0.9504 | 87.78% |
| overall | `spec_cnn_plus_tf105_entropy` | 26.79% | 68.27% | 0.9633 | 91.85% |
| E01 | `ce_tf105_entropy` | 27.41% | 75.56% | 0.9953 | 97.41% |
| E01 | `spec_cnn_entropy` | 20.37% | 69.26% | 0.9826 | 89.63% |
| E01 | `spec_cnn_plus_tf105_entropy` | 31.85% | 78.89% | 0.9956 | 95.19% |
| E02 | `ce_tf105_entropy` | 22.96% | 59.63% | 0.9141 | 88.52% |
| E02 | `spec_cnn_entropy` | 23.33% | 65.56% | 0.9296 | 86.30% |
| E02 | `spec_cnn_plus_tf105_entropy` | 24.44% | 60.74% | 0.9193 | 88.15% |
| E03 | `ce_tf105_entropy` | 20.74% | 60.37% | 0.9693 | 90.74% |
| E03 | `spec_cnn_entropy` | 20.74% | 62.22% | 0.9627 | 87.41% |
| E03 | `spec_cnn_plus_tf105_entropy` | 24.07% | 65.19% | 0.9756 | 92.22% |

## Held 静态六臂（相对 MPJPE / PA-MPJPE，mm）

| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |
|---|---:|---:|---:|---:|---:|---:|
| `constant_geom_median` | 115.357 / 102.716 | 124.859 / 101.248 | 96.353 / 105.652 | 116.283 / 103.856 | 115.554 / 101.717 | 114.234 / 102.574 |
| `ce_tf105_entropy` | 113.096 / 98.987 | 122.032 / 97.476 | 95.223 / 102.009 | 113.293 / 99.650 | 114.018 / 98.274 | 111.975 / 99.037 |
| `spec_cnn_entropy` | 113.590 / 99.838 | 122.761 / 98.784 | 95.249 / 101.946 | 114.185 / 100.454 | 113.922 / 99.067 | 112.665 / 99.993 |
| `spec_cnn_plus_tf105_entropy` | 112.616 / 98.457 | 121.386 / 96.946 | 95.076 / 101.477 | 112.656 / 98.719 | 113.465 / 98.007 | 111.727 / 98.644 |
| `spec_cnn_entropy_perm` | 116.896 / 103.399 | 126.221 / 102.447 | 98.247 / 105.301 | 117.652 / 104.491 | 117.562 / 102.632 | 115.475 / 103.073 |
| `oracle_action27_proto` | 81.095 / 65.590 | 89.078 / 66.956 | 65.129 / 62.859 | 79.054 / 64.834 | 84.287 / 66.815 | 79.943 / 65.122 |

## Inner-LORO 选参

| Held | TF105 C | TF105 T | TF105 γ₀ | CNN wd | CNN dropout | CNN T | CNN γ₀ | 融合 α | 融合 γ₀ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0.03 | 0.5 | 0.8 | 0.01 | 0.4 | 1 | 1 | 0.5 | 1 |
| E02 | 0.03 | 0.5 | 1 | 0.01 | 0.4 | 1 | 1 | 0.25 | 1 |
| E03 | 0.03 | 0.5 | 0.8 | 0.05 | 0.4 | 1 | 1 | 0.25 | 1 |

## 30 人配对统计

10,000 次双侧符号翻转，10 项联合 Holm 校正；负值表示实验臂误差较低。

| 实验臂 | 参照 | 端点 | Δ mm | p | Holm p |
|---|---|---|---:|---:|---:|
| `spec_cnn_entropy` | `constant_geom_median` | relative_mpjpe_mm | -1.767 | 9.999e-05 | 0.0009999 |
| `spec_cnn_entropy` | `constant_geom_median` | pa_mpjpe_mm | -2.877 | 9.999e-05 | 0.0009999 |
| `spec_cnn_entropy` | `ce_tf105_entropy` | relative_mpjpe_mm | +0.495 | 0.08969 | 0.08969 |
| `spec_cnn_entropy` | `ce_tf105_entropy` | pa_mpjpe_mm | +0.851 | 0.005699 | 0.0114 |
| `spec_cnn_entropy` | `spec_cnn_entropy_perm` | relative_mpjpe_mm | -3.306 | 9.999e-05 | 0.0009999 |
| `spec_cnn_entropy` | `spec_cnn_entropy_perm` | pa_mpjpe_mm | -3.561 | 9.999e-05 | 0.0009999 |
| `spec_cnn_plus_tf105_entropy` | `constant_geom_median` | relative_mpjpe_mm | -2.741 | 9.999e-05 | 0.0009999 |
| `spec_cnn_plus_tf105_entropy` | `constant_geom_median` | pa_mpjpe_mm | -4.259 | 9.999e-05 | 0.0009999 |
| `spec_cnn_plus_tf105_entropy` | `ce_tf105_entropy` | relative_mpjpe_mm | -0.480 | 0.0003 | 0.0009999 |
| `spec_cnn_plus_tf105_entropy` | `ce_tf105_entropy` | pa_mpjpe_mm | -0.530 | 0.0002 | 0.0009999 |

## 复现

从 `benchmark_research/gemini` 根目录运行；启用带 CUDA 的 PyTorch 环境。

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -B SpecCNNProtoProbe/test_probe.py
if ($LASTEXITCODE -ne 0) { throw "SpecCNNProtoProbe tests failed" }
python -B -u SpecCNNProtoProbe/run_probe.py --device cuda
```

- [正式结果](spec_cnn_proto_E01_E03.json)，[可续存的 2D 特征缓存](spec2d_E01_E03.npz)。
- 第 17 步与 18a 的实现、TF105 缓存和第 16b 步依赖从同一 `benchmark_research/gemini` 树复用。
- 810 段录像的 5×24×50 特征保留能量尺度；每次标准化与 BatchNorm 只从当次训练数据估计。
- 同一外层折的两个内层方向使用各自训练房的原型；最终部署原型只用外层 fit 432 段。
- CNN 使用 80 epochs；最终每折源域 540 段、三个种子平均 logits。融合在源域内用两个已校准温度选择 α 和 γ₀。
- 逐折详细网格、受试者级差值、复现哨兵和置换索引见 JSON。

