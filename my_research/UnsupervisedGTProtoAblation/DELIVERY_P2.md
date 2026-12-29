# P2 正式训练交付 — UnsupervisedGTProtoAblation

**已完成**：E01–E03 三折 LORO，共 30 人、810 段。每折 80 epoch，全源 refit seeds 42 / 43 / 44。以下为正式结果，不含 `smoke/` 产物。本次整理未重训、未改写预测或原始报告。

## 主要结果

四项误差均为 mm，越低越好。P2 主结果为三成员 logits 集成后经 V3 路由得到的姿态，并非三个单种子误差的平均。

| 方法 / 留出房间 | Abs MPJPE | Root | Rel MPJPE | PA MPJPE |
|---|---:|---:|---:|---:|
| **P2 V3 · Overall** | **225.400** | **182.478** | **112.536** | **98.477** |
| P2 V3 · E01 | 220.238 | 175.656 | 112.773 | 99.120 |
| P2 V3 · E02 | 209.176 | 162.989 | 113.327 | 97.833 |
| P2 V3 · E03 | 246.787 | 208.789 | 111.508 | 98.479 |
| 常量哨兵 · Overall | 227.957 | 183.267 | 115.357 | 102.716 |
| 同房置换 · Overall | 230.894 | 185.332 | 117.853 | 103.844 |
| 监督 v1 · Overall | 223.846 | 180.410 | 112.603 | 98.480 |
| P1 监督 v2 候选 · Overall | 223.848 | 180.933 | 112.111 | 97.943 |
| P2 单成员均值 ± 总体标准差 | 225.459 ± 0.120 | 182.482 ± 0.168 | 112.640 ± 0.063 | 98.542 ± 0.110 |

- 对常量哨兵：Abs / Rel / PA 显著下降（Holm p = 0.0351 / 0.0036 / 0.0036）；Root 平均下降 0.789 mm，但不显著（p = 1.0000）。对同房置换：四项均显著改善（Holm p ≤ 0.0135；hash 4923349）。
- 对五个官方基线：P2 的 Rel 和 PA 均显著更低（Holm p = 0.0036）；不是四项全胜，例如 Root 比 X-Fi 高 2.414 mm。
- 对监督模型：P2 的 Abs / Root 点估计均逊于 v1；相对误差接近 v1。对监督 v1、P1 监督 v2 候选均未检出显著差异；这不等于等效或不劣。P1 的 v2 候选未冻结。
- 同一 P2 相对头下，V3 较常量根将 Abs 从 227.075 降至 225.400、Root 从 184.501 降至 182.478 mm；这是描述性消融差值，原报告未对该组另做配对检验。
- 三折各 27 簇均非空，均只锁 X（γ = 0 / 1 / 1）。受试者 NMI 为 0.012–0.034，均低于各折置换机会水平 p95；动作 NMI 为 0.930–0.969，ARI 为 0.820–0.937。人工动作标签只作事后诊断；聚类和损失仍使用源域姿态 GT。内折共用由两个外折源房定义的簇空间，不能将内 OOF 当作对其验证源房 GT 完全盲。

## 产物索引

| 类别 | 文件 |
|---|---|
| 完整报告 | [P2_UNSUP_REPORT.md](outputs/P2_UNSUP_REPORT.md) |
| 结构化结果 | [p2_results.json](outputs/p2_results.json) · [p2_summary.csv](outputs/p2_summary.csv) |
| 三折预测、OOF logits、held 成员 logits、路由姿态 | [E01](predictions/unsup_geo_proto_E01.npz) · [E02](predictions/unsup_geo_proto_E02.npz) · [E03](predictions/unsup_geo_proto_E03.npz) |
| 正式训练日志 | [E01](logs/train_E01.json) · [E02](logs/train_E02.json) · [E03](logs/train_E03.json) |
| 聚类诊断 | [E01](logs/cluster_diag_E01.json) · [E02](logs/cluster_diag_E02.json) · [E03](logs/cluster_diag_E03.json) |
| 核心代码 | [聚类与原型](gt_manifold_cluster.py) · [训练、融合和路由](train_unsup_proto.py) · [模型与损失](p2_model.py) · [评估与报告](eval_and_report.py) · [数据与路径约束](p2_io.py) · [单测](test_p2_unit.py) |
| 运行说明 | [README.md](README.md) |

NPZ 保存预测、logits、原型和校准信息，不含网络权重；可以复核已有预测与评分，不能把 NPZ 当作可部署的模型权重。
