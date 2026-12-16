# GraphPose-Fi · MMFi P3 跨场景

从仓库根目录运行脚本。默认数据目录为 `D:/OUC/summer_vocation/dataset/my_dataset`，输入是 WiFi CSI 幅度，覆盖 P3 的 A01–A27。随附论文报告的是 P1；本工作区复用官方模型和训练方法，按下表运行 P3。

| 用途 | 数据 | 序列数 | 标签用途 |
| --- | --- | ---: | --- |
| 源域训练 | E01–E03，24 人 | 648 | 优化模型 |
| 源域验证 | E01–E03，另 6 人 | 162 | 按 MPJPE 选择 `best.pt` |
| `e04_all` | E04 / S31–S40 | 270 | 源域模型推理后评分 |
| `zero_label` | E04 / S32–S40 | 243 | 同一个源域模型推理后评分 |
| S31 微调 | E04 / S31 | 27 | 全帧标签微调 |
| `s31_adapt` | E04 / S32–S40 | 243 | 微调后的模型推理后评分 |

默认 seed 43，24/6 受试者划分与 MetaFi++ 一致。源域训练沿用官方每段前 296 帧、全局帧级洗牌、欧氏关节距离损失、AdamW（学习率 3e-4，权重衰减 0.02）、5 轮 warmup、余弦衰减、50 轮和梯度裁剪。验证、微调和测试每段使用 297 帧。**默认设备批大小 32，有效批大小 256，梯度累积 8 步**。BatchNorm 使用设备批的统计量。默认启用 BF16 autocast，损失使用 FP32 计算，预测转为 FP32 后用于评估。第 1 轮、每第 5 轮和最后一轮进行源域验证。S31 默认用 AdamW 以固定学习率 1e-4 微调 5 轮，导出最后一轮。模型副本将固定图张量注册为随设备迁移的非持久缓冲区；AdamW 参数组按模型顺序保存以正确恢复优化器状态。

## 最小验证

    python -B GraphPose-Fi/my_work/reproduce_graphpose_fi.py --smoke-test

验证数据划分、模型前后向、源域与微调断点恢复，以及三档各一段的推理和逐受试者评估。临时产物在测试结束后清理。

## 训练、微调和评估


```powershell
$run = 'GraphPose-Fi/my_work/reproduce_graphpose_fi.py'
python -B $run --train
python -B $run --predict-e04-all
python -B $run --predict-zero-label
python -B $run --adapt-s31
python -B $run --predict-s31-adapt
```

两阶段都在每轮结束时保存 `last.pt`。用原命令及相同训练参数加 `--resume` 可恢复训练。产物位于 `checkpoints/seed_<seed>/`，微调使用其下的 `s31_adapt_full/` 子目录。`source_validation.csv` 和 `training_time.json` 沿用 MetaFi++ 字段。

`results/` 中每档有同名 NPZ 与 CSV。NPZ 保存形状为 `[N,297,17,3]` 的预测和 `metadata`；共享评估脚本生成逐段、逐受试者和总体 MPJPE、PA-MPJPE，单位 mm。

## CSI 缓存

默认读共享缓存 `csi_cache/official_frames_v1`，缺失时读取原始 NPY 或 MAT 并做同样的归一化。以下命令在 `my_work/cache` 构建或续建独立缓存。`--cache-root=` 可只读原始 CSI；更换数据根目录时应使用对应缓存。

```powershell
python -B $run --build-cache
python -B $run --train --cache-root cache
```
