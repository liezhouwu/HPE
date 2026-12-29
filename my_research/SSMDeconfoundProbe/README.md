# 第 11 步：SSM 速度/动静/时间混淆剥离与逐录像去均值 Level 1.5 复核

## 目的与实验口径

- 仅处理 E01–E03 的 9 名受试者（S01/S05/S09、S11/S15/S19、S21/S25/S29）× A01–A27，共 243 段原始录像；协议记录 `reads_e04=false`，未读取 E04，未使用 `csi_cache`。
- 每段录像独立从原始 `.mat` 提取 lag4 与 lag0 的 `feat_mag`、`feat_dyn_cir`、`feat_cross_phase`、`feat_combined`。SSM 只在录像内计算，`non_overlap` 为帧索引间隔 ≥2，`long_range` 为间隔 ≥5。
- 偏相关先对各向量做秩变换，再用 OLS 残差法控制 `S_speed`、`S_energy`、`S_time`；root 结果仅在 18 个非静根大动作上汇总。
- Level 1.5 使用每段录像独立的 `x−mean_t(x)`，相对姿态标签使用 `y_rel−mean_t(y_rel)`；root 标签沿用录像内去均值的 `y_root_dyn`。扩展 Ridge 网格为 `1e1…1e7`。

## 结论摘要

1. **SSM 结构的正相关不能被速度、能量和时间邻近完全解释。** 在 lag4、non-overlap 下，`feat_dyn_cir` 的全控制偏相关均值为 **0.254（relative）/ 0.245（root）**，`feat_combined` 为 **0.285 / 0.270**；对应 `feat_mag` 仅 **0.162 / 0.140**。
2. **活跃帧筛选并未消除结构相关。** `feat_dyn_cir` 活跃 top-25 的全控制偏相关为 0.209（relative）/ 0.208（root），`feat_combined` 为 0.251 / 0.241；因此结果不只是静止帧与运动帧的二元能量差。
3. **同速异姿结果仍为正。** `feat_dyn_cir` 在速度差最小 25% 帧对上的 raw ρ 均值为 0.334（relative）/ 0.323（root），高于 `feat_mag` 的 0.286 / 0.240；单一能量相似度的直接相关为 0.207 / 0.143。
4. **cross-recording mismatch 接近零。** `feat_dyn_cir` lag4 与当前录像真值的 mismatch raw ρ 约 −0.001（relative）/ 0.014（root），说明原序正相关不是任意同人同房间特征统计量都能得到。lag4 的全控制偏相关也明显高于 lag0。
5. **逐录像去均值后，大动作 relative recovery 仅小幅转正，root recovery 仍明显为负。** `feat_dyn_cir_centered` large_18 relative recording recovery = **+0.88%**，但 root recovery = **−70.67%**；`feat_mag_centered` 分别为 +0.48% 与 −20.75%。全体动作 recovery 仍为负。
6. **主族 8 项检验经 Holm 校正后均为 p=0.03125。** 这表明在当前 9 名受试者的预设主端点上，正偏相关和相对 `feat_mag` 的差异具有探索性统计支持；但 Level 1.5 的动态解码仍未形成正向根位移恢复，不能据此宣称完整姿态可泛化。

## 子实验 A：偏相关主表（lag4，non_overlap）

单元格为录像均值：`raw / partial_speed / partial_full / energy_raw`。

|目标|特征|raw|控 speed|控 speed+energy+time|energy-only|
|---|---|---:|---:|---:|---:|
|相对姿态|Mag|0.260|0.241|0.162|0.207|
|相对姿态|Dynamic CIR|0.324|0.309|0.254|0.207|
|相对姿态|Cross-phase|0.245|0.236|0.212|0.207|
|相对姿态|Combined|0.355|0.339|0.285|0.207|
|根位移（large_18）|Mag|0.220|0.195|0.140|0.143|
|根位移（large_18）|Dynamic CIR|0.300|0.282|0.245|0.143|
|根位移（large_18）|Cross-phase|0.264|0.251|0.223|0.143|
|根位移（large_18）|Combined|0.324|0.303|0.270|0.143|

### 活跃帧与同速异姿

|目标|特征|active raw|active partial_full|same-speed raw|same-speed partial_full|
|---|---|---:|---:|---:|---:|
|相对姿态|Mag|0.265|0.167|0.286|0.192|
|相对姿态|Dynamic CIR|0.286|0.209|0.334|0.264|
|相对姿态|Combined|0.330|0.251|0.374|0.304|
|根位移（large_18）|Mag|0.237|0.149|0.240|0.162|
|根位移（large_18）|Dynamic CIR|0.276|0.208|0.323|0.264|
|根位移（large_18）|Combined|0.311|0.241|0.347|0.289|

### cross-recording mismatch 与 lag0

|目标|特征|lag4 mismatch raw|lag4 mismatch partial_full|lag0 original partial_full|lag4 original partial_full|
|---|---|---:|---:|---:|---:|
|相对姿态|Mag|-0.001|-0.003|0.084|0.162|
|相对姿态|Dynamic CIR|-0.001|-0.003|0.097|0.254|
|相对姿态|Combined|0.000|-0.003|0.117|0.285|
|根位移（large_18）|Mag|0.008|-0.003|0.076|0.140|
|根位移（large_18）|Dynamic CIR|0.014|0.001|0.090|0.245|
|根位移（large_18）|Combined|0.014|-0.001|0.109|0.270|

### 关键动作：lag4 原序全控制偏相关

|动作|Dyn relative|Combined relative|Dyn root|Combined root|Energy relative|
|---|---:|---:|---:|---:|---:|
|A21|0.319|0.342|0.595|0.609|0.182|
|A16|0.431|0.473|0.355|0.393|0.253|
|A12|0.485|0.512|0.364|0.376|0.301|
|A25|0.434|0.481|0.124|0.137|0.262|
|A09|0.362|0.398|0.430|0.475|0.301|
|A23|0.331|0.341|0.341|0.353|0.323|

## 8 项主检验族（9 名受试者、512 次精确符号翻转、Holm）

|端点|均值差|p|Holm p|
|---|---:|---:|---:|
|dyn_relative_partial_full_pos|0.254|0.003906|0.031250|
|dyn_root_partial_full_pos|0.245|0.003906|0.031250|
|dyn_vs_mag_relative_partial_full|0.092|0.003906|0.031250|
|dyn_vs_mag_root_partial_full|0.105|0.003906|0.031250|
|combined_vs_mag_relative_partial_full|0.124|0.003906|0.031250|
|combined_vs_mag_root_partial_full|0.130|0.003906|0.031250|
|dyn_same_speed_relative_pos|0.334|0.003906|0.031250|
|dyn_same_speed_root_pos|0.323|0.003906|0.031250|

## 子实验 B：逐录像去均值 Level 1.5

负 recovery 表示不如录像内 zero-dynamic 基线；`shuffle` 是在模型前向前置换测试录像的输入帧。

|臂|原序 overall rec|原序 large_18 rec|原序 pooled rec|原序 root rec|shuffle overall rec|
|---|---:|---:|---:|---:|---:|
|feat_mag_centered|-0.03%|0.00%|-0.01%|-20.75%|-0.04%|
|feat_dyn_cir_centered|-0.06%|0.01%|-0.02%|-70.67%|-0.07%|
|feat_mag_raw_ext|-2.85%|-0.72%|-1.40%|-11.27%|-3.24%|
|feat_dyn_cir_raw_ext|-3.53%|-1.07%|-1.67%|-22.62%|-4.22%|

### Alpha 选中频次

扩展网格为 `{1e1,1e2,1e3,1e4,1e5,1e6,1e7}`。相对姿态的 centered 两个臂均在全部 27 个折上选择 `1e7`，说明正则仍触及上边界；root 任务主要选择 `1e5–1e7`。这表明当前跨动作线性映射仍高度不稳定，不能把轻微 relative recovery 转正解释为稳健解码。

```text
feat_mag_centered: {'relative': {'10000000.0': 27}, 'root': {'1000000.0': 11, '10000000.0': 8, '100000.0': 7, '10000.0': 1}}
feat_mag_raw_ext: {'relative': {'10000000.0': 7, '1000000.0': 6, '100000.0': 13, '10000.0': 1}, 'root': {'1000000.0': 16, '10000000.0': 8, '100000.0': 3}}
feat_dyn_cir_centered: {'relative': {'10000000.0': 27}, 'root': {'10000.0': 2, '100000.0': 7, '10000000.0': 11, '1000000.0': 6, '1000.0': 1}}
feat_dyn_cir_raw_ext: {'relative': {'10000000.0': 10, '1000000.0': 7, '100000.0': 8, '10000.0': 2}, 'root': {'1000000.0': 9, '10000000.0': 15, '100000.0': 3}}
```

## 复现与产物

```powershell
python -B my_method/SSMDeconfoundProbe/test_probe.py
python -B -u my_method/SSMDeconfoundProbe/probe.py --workers 4
```

- 测试：3 项全部通过。
- 主实验已完成，JSON 记录 243 段录像、96 个 SSM 汇总行、8 项主检验和 4 个 Level 1.5 臂。
- 完整房间、受试者、动作分拆与所有 lag0/控制结果见 JSON。
