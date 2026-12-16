# X-Fi · MMFi P3 跨场景 · WiFi CSI

## 实验划分

P3 使用 `A01–A27`，每段含 297 帧。源 E01–E03 共 810 段。与 MetaFi++ 一样，按受试者划分源训练集和验证集，默认 seed 44，分别为 24 人／648 段和 6 人／162 段。两个源阶段均以源验证集 MPJPE 选模，实际受试者清单写入 `checkpoints/seed_44/source_manifest.json`。

| 评估入口 | 目标测试集 | 测试段数 | 权重 |
| --- | --- | ---: | --- |
| `--predict-e04-all` | E04，S31–S40 | 270 | 源验证集最佳 X-Fi |
| `--predict-zero-label` | E04，S32–S40 | 243 | 同一份源验证集最佳 X-Fi |
| `--predict-s31-adapt` | E04，S32–S40 | 243 | 源最佳 X-Fi 经 S31 全部 27 段标签微调，取最后一轮 |

目标预测先从 CSI 生成完整序列，再由 `evaluate/evaluate_predictions.py` 读取目标标签评分。S31 微调使用固定轮数，训练阶段只读 S31 的标签。

## 训练实现

- `--pretrain-csi` 从随机初始化开始在源训练集训练官方 ResNet-34 CSI 姿态回归器，并以源验证集选模。
- `--train` 从源 CSI 最佳权重提取编码器，冻结参数与 BatchNorm 统计量。沿用官方 CSI 投影、512 维／32 token、4 次融合迭代、XYZ 回归、MSE 和 AdamW。默认 batch size 16、学习率 0.001、100 轮、每轮最多 1,000 个随机帧批次，每 10 轮及最后一轮在源房间验证。使用 `--max-steps 0` 可遍历完整源训练集。
- `--adapt-s31` 从源 X-Fi 最佳权重开始，默认 AdamW、学习率 0.0001、5 轮，更新投影与融合层，使用 S31 所有帧。
- 官方 HPE 配置默认走随机划分，发布的骨干名为 `protocol3_random_1.pkl`，两份发布权重均缺少可验证的 E04 标签隔离记录。`--smoke-test` 用它们验证 CSI 分支兼容性。正式训练和评估所用权重由以上源训练与 S31 微调入口生成。

## 运行

从 `benchmark_research` 根目录在 PowerShell 运行。已在 `pytorch` 环境中使用 CUDA 完成冒烟验证。

```powershell
conda run --no-capture-output -n pytorch python -B X-Fi/my_work/run.py --smoke-test
```

冒烟使用真实 CSI 数据，在临时目录做各阶段的单批次训练、续训、三档各一段的推理与评估，结束后清理临时输出。

正式实验命令如下。

```powershell
$entry = 'X-Fi/my_work/run.py'
conda run --no-capture-output -n pytorch python -B $entry --pretrain-csi
conda run --no-capture-output -n pytorch python -B $entry --train
conda run --no-capture-output -n pytorch python -B $entry --predict-e04-all
conda run --no-capture-output -n pytorch python -B $entry --predict-zero-label
conda run --no-capture-output -n pytorch python -B $entry --adapt-s31
conda run --no-capture-output -n pytorch python -B $entry --predict-s31-adapt
```

三个训练入口均可加 `--resume`，从最近完成的 epoch 恢复模型、AdamW 和选模记录。恢复时沿用相同的 seed、数据路径和训练参数。`--epochs` 指总轮数。默认检查点分别位于 `checkpoints/seed_44/csi/`、`checkpoints/seed_44/` 和 `checkpoints/seed_44/s31/`。

默认以内存映射读取 `benchmark_research/csi_cache/official_frames_v1` 中已有的 CSI 幅度缓存，缺失时可读取 `my_work/cache` 中的缓存或回退到原始数据。`--build-cache` 可在 `my_work/cache` 构建缓存。使用其他数据根目录时，可通过 `--cache-root` 指定与数据对应的缓存根目录。

训练输出沿用 MetaFi++ 的 `seed`、`epoch`、`phase`、`batch` 和 `mse` 日志字段，以及 `source_validation.csv`、`training_time.json` 文件结构。三档结果写入 `results/` 下对应的 `.npz` 和 `.csv`，CSV 保留 `sequence`、`subject`、`overall` 三类记录，MPJPE 和 PA-MPJPE 均为毫米。
