# My Research：WiFi CSI 人体姿态估计实验

本目录保留基准评估、跨房间泛化、信号诊断与锚点校准实验的源码、阶段总结和结果。各实验子目录保留原有结构。

## 结果入口

- [跨房间基准与评估说明](BaselineLOROBenchmark/README.md) · [基准审计](BaselineLOROBenchmark/BASELINE_AUDIT.md)
- [V4 Stage 2A 室内神经解码审计](V4_Stage2A_InRoomNeuralAudit/report.md) · [V4 Stage 2B 复数时频与原型审计](V4_Stage2B_CleanComplexTF_ProtoAudit/report.md)
- [V4 Stage 3 空间 CKM 结果](V4_Stage3_SpatialCKM_LockIn/full/RESULTS.md) · [V4 Stage 4 E04 最终盲测结果](V4_Stage4_E04_FinalBlindEval/full/RESULTS.md)
- [其他阶段记录](md/)

## 归档范围

保留 Markdown 报告、CSV 指标表、JSON 审计结果以及筛选后的 NumPy 结果。未收录原始数据集、模型权重、生成缓存、超过 50 MiB 的单文件及本地工具目录 `.codex/`、`.workbuddy/`、`_report/`。本目录不是完整的可运行环境；复现实验可能需要另行准备原始数据、权重和缓存，并按本地环境调整历史脚本中的路径。
