# TemporalDetrendScreen：21 帧短时窗口去静态筛查

## 目的

检验在 MM-Fi P3 的 E01–E03 上，允许同一录像内的 21 帧（约 2.1 秒）上下文，并对窗口沿时间轴去均值，是否能恢复去根相对姿态的录像内构型动态。所有结果仅覆盖 E01–E03；本实验不读取、不统计、不使用 E04。

## 口径

- 直接读取原始 `wifi-csi/frame001..297.mat` 的 `CSIamp` 与 `CSIphase`，不使用逐帧 min–max 的 `csi_cache`。幅度非有限值按当前帧/子载波有限中位数填充后截断至非负；相位非有限值报错。
- 每帧先对 10 个 packet 求幅度均值；复数支路逐 packet 还原 CSI、计算天线对 (0,1)/(1,2)/(0,2) 共轭乘积后再做复数均值。然后在每个录像内部取 50 个中心帧 `linspace(10,286,50)`，每个样本窗口为 `[t-10,t+10]`，不跨录像。
- `raw` 不做时间去均值；`detrend` 沿 21 帧轴减窗口均值。两者都以窗口整体 RMS 归一化，不做逐帧独立归一化。训练目标为中心帧 17 关节相对骨盆根姿态。
- 三折留一房间：held 为留出房间全部 10 人；两个源房间各自按 seed 42 切成 8 fit / 2 select（每折合计 16/4/10）。具体名单见 `screen_42.json`。
- 训练：seed 42、12 epochs、batch 128、AdamW(lr=1e-3)，按 select relative MPJPE 选 epoch。指标是三折等权均值；`recording_dynamic_recovery_pct` 是先逐录像计算、再对录像百分比取均值，pooled 值另存 JSON。
- 模型显式将根关节输出置零。`root_mm` 三折为 0.0。

## Select 与 held 三折均值

MPJPE/PA/shape 单位为 mm；动态恢复率单位为 %。动态恢复率 0% 是每录像自身时间均值（零动态）基线，负值表示预测构型比该基线更差。

| Arm | Select rel. MPJPE | Select PA | Select shape | Select dynamic recovery | Held rel. MPJPE | Held PA | Held shape | Held dynamic recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant_relative | 112.86 | 101.00 | 113.58 | 0.00 | 118.21 | 102.67 | 116.67 | 0.00 |
| win_amp_raw | 110.78 | 101.61 | 114.41 | -2.14 | 116.10 | 102.72 | 116.93 | -2.38 |
| win_amp_detrend | 111.20 | 101.42 | 114.29 | -9.00 | 115.84 | 102.82 | 116.98 | -8.71 |
| win_conj_detrend | 111.29 | 101.03 | 113.89 | -12.49 | 117.50 | 103.55 | 118.23 | -13.06 |

### 相对 constant_relative（MPJPE 差值，mm；负数较好）

| Arm | Select rel. MPJPE Δ | Select shape Δ | Select dynamic Δ (pp) | Held rel. MPJPE Δ | Held shape Δ | Held dynamic Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|
| win_amp_raw | -2.08 | +0.83 | -2.14 | -2.11 | +0.26 | -2.38 |
| win_amp_detrend | -1.66 | +0.71 | -9.00 | -2.36 | +0.31 | -8.71 |
| win_conj_detrend | -1.57 | +0.31 | -12.49 | -0.71 | +1.56 | -13.06 |

## 测试期时序防伪对照（held）

以下为扰动后相对原序的三折均值变化；MPJPE 正值表示误差上升，动态恢复率变化以百分点计。单次固定置换/单 seed 只作诊断，不构成显著性检验。

| Arm | Reverse Δ rel. MPJPE | Reverse Δ dynamic | Shuffle Δ rel. MPJPE | Shuffle Δ dynamic |
|---|---:|---:|---:|---:|
| win_amp_raw | -0.015 | +0.020 | +0.023 | +0.004 |
| win_amp_detrend | +0.003 | -0.013 | +0.845 | -0.299 |
| win_conj_detrend | +0.029 | +0.015 | +0.247 | +0.219 |

## 结论（回答研究问题）

**(a) 同房间 select 是否转正？** 否。raw、幅度 detrend、共轭 detrend 的录像等权动态恢复率依次为 -2.14%、-9.00%、-12.49%，没有一臂转正。

**(b) 跨房间 held 是否转正并稳定胜过底线及 raw？** 否。三种学习臂均为负（-2.38%、-8.71%、-13.06%），未超过 constant_relative 的零动态基线。虽然学习臂的 held relative MPJPE 比常数基线低约 0.71–2.36 mm，但 shape MPJPE 略差，且动态恢复为负；因此不能把整体 MPJPE 的小幅改善解读为构型动态恢复。相对 win_amp_raw，detrend 两臂动态表现更差。

**(c) 共轭 detrend 有无真实增量、扰动是否明显退化？** 没有观察到正向增量：相对 win_amp_detrend，win_conj_detrend 的 held relative MPJPE 高 1.66 mm、shape 高 1.26 mm、动态恢复低 4.35 个百分点。reverse 几乎不影响三臂；shuffle 对 detrend 臂的误差影响有限（共轭臂 +0.25 mm，幅度 detrend +0.84 mm），且动态恢复没有一致的显著退化。结果不支持模型强依赖时间方向或有序时序演化。

**总体判断：** 在本次三折、单 seed 最小筛查中，“21 帧窗口内时域去静态”没有将录像内构型动态净恢复率从负值拉到正值；加入跨天线共轭表征也未带来跨房间增益。该结果否定的是当前这套输入构造、骨干、训练预算和协议下的假设，不足以证明所有时序/域泛化机制都无效。指标为筛查性结果，未进行多 seed 或统计显著性检验。

## 产物与复现

- `model.py`：窗口输入轻量骨干与根关节置零。
- `screen.py`：原始 CSI 读取、逐录像聚合/取窗、三折训练评估及测试扰动。
- `test_protocol.py`：协议回归测试。
- `screen_42.json`：逐折受试者名单、逐 epoch 训练历史、select/held/reverse/shuffle 全指标及汇总。
- `raw_aggregate_cache/`：仅 E01–E03 的聚合中间缓存；不包含 E04。

测试：

```powershell
D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe -B my_method/TemporalDetrendScreen/test_protocol.py
```

运行：

```powershell
D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe -B -u my_method/TemporalDetrendScreen/screen.py --seed 42 --device cuda --out my_method/TemporalDetrendScreen/screen_42.json
```
