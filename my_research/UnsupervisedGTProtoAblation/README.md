# P2：Unsupervised GT Proto Ablation

本目录独立于历史步骤。训练只读 E01–E03 的段谱（5×24×50）、TF105（105 维）和当折两个源房的 GT。录制目录的 `Axx` 部分仅作存储地址和缓存顺序校验；训练 API 不接收人工动作标注。`eval_and_report.py` 的 `posthoc_action_diagnostic` 才解码动作列，且不回传给训练。留出房的 GT 仅由评估器读取。

## 正式运行（Windows CMD）

在 `gemini` 根目录，激活 `pytorch` 环境后执行：

```cmd
python -B -u UnsupervisedGTProtoAblation\train_unsup_proto.py --full --device cuda && python -B -u UnsupervisedGTProtoAblation\eval_and_report.py --full
```

每折 80 epoch、内折 seed 42、全源 refit seeds 42/43/44。`predictions/` 和 `logs/` 中已通过协议校验的完整折可跳过；未完成的折从头运行。正式交付写入 `outputs/`。Smoke 只跑 2 epoch、refit seed 42，写入 `smoke/` 下对应的独立目录，不能充当正式结果。

## 方法口径

- 减骨盆后对 50 帧求均值；Frobenius 缩放标准化、无反射正旋转配准。参考以全源几何中位初始化，随后在对齐坐标中细化，避免面对方向均衡时参考退化。KMeans K=27、k-means++、20 次初始化、seed 42。
- 簇坐标系固定为整个外折的两个源房。内折模型、缩放器、原型写回仅用它的训练源房；共享簇坐标系本身看过两个源房的 GT，因此不能把内 OOF 称为对其验证源房 GT 完全盲。不存在某簇的内训练房按常量原型填充、logits 屏蔽；不使用验证房原型补缺。
- 写回用源段原始毫米坐标。相对簇原型是逐关节几何中位；全源根路由偏移是簇原始骨盆几何中位减去源常量骨盆。Arm 2 训练损失仍沿用训练受试者中心化的 Y/Z 项，不把 L2 根路由时的原始偏移与训练损失混用。
- 根方差对不平衡簇使用受试者内簇指示矩阵的正交投影。V3 逐轴 R < 5 锁定、重用已校准融合 logits（T_rel=1）；在其余轴联合选择最小源 OOF L2 的 γ，0.05 mm 误差带内偏好更接近 1 的门控。
- 共享历史 17 关节度量与配对符号翻转实现；只按房间/人员聚合。受试者 NMI 同时提供机会分布 p95 和 AMI，不作超参选择或删折依据。P1 监督 v2 对照是候选，不是已冻结模型。
