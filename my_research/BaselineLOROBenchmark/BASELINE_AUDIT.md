# Step 20b 基线审计：E01–E03 WiFi-CSI LORO

五个包装器均加载工作区现有 `my_work` 中的网络实现，不调用历史训练入口，不加载旧模型权重。它们是官方模型的本地 MM-Fi 适配版；训练配方与官方代码存在的差异列在下面。历史步骤与官方仓库源码未改动。

- 每折采用策略 A：432 段/16 人用于训练，108 段/4 人只作源域验证，270 段/10 人仅作最终推理。已逐段对照历史 `split_fold`。DT-Pose 的无监督预训练在 fit 上按固定轮数取最后一轮，姿态阶段才按 select 的 MPJPE 选模。X-Fi 的 CSI 预训练和融合阶段均只按 select 选模。
- 输入仅为 `wifi-csi/frameNNN.npy` 的幅值（如缺失则读取对应 MAT 的 `CSIamp`），无相位或其他传感器。按帧填补非有限值、做 min–max，推理不使用房间级或测试批次统计。独立 `wifi_frame_v1` 只保存允许列表内的逐帧转换，不读取历史缓存数据。留出房间的 CSI 只在源域权重固定后为该折的推理打开，训练入口不读取留出房间标签。
- 五个模型均直接回归 MM-Fi 原生绝对 XYZ（米），直接以原始 GT 对应帧和 17 关节顺序监督，未置换关节、旋转坐标或外加根坐标。预测使用 `model.eval()` 和 `torch.inference_mode()`；最终取原始零基帧号 `linspace(10, 285, 50, dtype=int)`，乘 1000 保存为毫米；每折验收 `[270, 50, 17, 3]`、严格有序的段键和有限值。
- 使用 `pytorch` 环境的 CUDA；单 GPU 顺序运行，seed 42，DataLoader 0 workers。按轮保存 loss、select MPJPE 和耗时；checkpoint 可逐轮续跑；已完成的合法预测可跳过。运行异常记录在 `logs/<model>_error.txt`，不阻断下一基线。

| 基线 | 网络入口（相对 `benchmark_research`） | 正式训练配方 | E01 CUDA 冒烟 |
|---|---|---|---|
| MetaFi++ | `MetaFi++/my_work/models/mynetwork.py` | 30 轮，32 batch，SGD 动量 0.9，LR 0.001 线性衰减，MSE，FP16 AMP。延用本地 P3 64shot：每录像各取 64 个等分区间代表帧。 | 通过 |
| HPE-Li++ | `HPE-Li++/my_work/hpe_models/sknet_trans_mmfi.py` | 30 轮，32 batch，Adam，LR 0.001，MSE，FP32；fit 每段 297 帧。 | 通过 |
| GraphPose-Fi | `GraphPose-Fi/my_work/model/model.py` | 30 轮，256 有效 batch / 32 microbatch，AdamW，LR 0.0003（5 轮 warmup 后余弦），衰减 0.02，MPJPE，BF16，梯度裁剪 1；296 帧，随机初始化（沿用本地 P3）。 | 通过 |
| DT-Pose | `DT-Pose/my_work/dtpose_model.py` | 100 轮相邻帧 MAE 预训练，4096 有效 batch / 256 microbatch，AdamW，LR 0.0024，衰减 0.05；再训冻结编码器的姿态解码器 50 轮，32 batch，SGD，LR 0.001，衰减 0.01，MPJPE。轮数及批量取本地 `official_p3.json`；使用 `reproduce_dt_pose.py` 的基于 microbatch 样本数平均梯度和分段 warmup/余弦方案，不宣称与官方独立复刻脚本的梯度求和或 MAT 浮点路径逐位一致。 | 预训练、姿态及推理均通过 |
| X-Fi | `X-Fi/my_work/models/mynetwork.py` + `X-Fi/my_work/xfi_csi.py` | 纯 WiFi 分支：先训 CSI 骨干，再冻结骨干和 BN，训投影及融合头；各 100 轮，每轮最多 1,000 批，16 batch，AdamW，LR 0.001，MSE。未加载历史发布权重，也未调用其他模态编码器。 | 两阶段及推理均通过 |

正式训练保持原定轮数，即使单折超过 25 分钟。已观测 MetaFi++ E01 前 3 轮约 173–202 秒/轮、训练 MSE 从 0.40147 降到 0.02492 m²；首轮 select MPJPE 为 225.388 mm。按该早期速度外推，MetaFi++ 单折约 1.5 小时，尚不能据此确认收敛。其他基线每折耗时以正式日志为准。冒烟只执行极少量源域更新并完整推理留出房间，用于检查连通性，不用于模型比较。

正式结果见 [对标表](README.md) 和 [逐折日志](logs)。只有三折正式预测均通过校验的基线才进入总表和联合 Holm 校正。

<!-- FORMAL_STATUS -->

## Formal completion (seed 42)

All 15/15 folds completed and saved held-room predictions; the final fold (X-Fi E03) finished at `2026-12-28T09:43:56+08:00`. The formal aggregate includes all five baselines.

| Model | Completed folds | E01 (h) | E02 (h) | E03 (h) | Total (h) |
|---|---:|---:|---:|---:|---:|
| MetaFi++ | 3/3 | 1.42 | 1.36 | 1.48 | 4.26 |
| HPE-Li++ | 3/3 | 1.22 | 1.22 | 1.22 | 3.67 |
| GraphPose-Fi | 3/3 | 5.35 | 5.35 | 5.36 | 16.06 |
| DT-Pose | 3/3 | 13.38 | 10.64 | 9.96 | 33.98 |
| X-Fi | 3/3 | 2.36 | 2.36 | 2.35 | 7.06 |

Total: **65.04 h**, summed from per-fold `train_seconds` (not end-to-end wall time).
