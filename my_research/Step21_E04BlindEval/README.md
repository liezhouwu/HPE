# Step 21 — E04 一次性盲测

本目录只实现用户确认的预注册候选 `geo_proto_e2e + V3`：三个源房重做 OOF，固定 `R < 5.0`，重用已校准融合 logits（`T_rel=1`），仅用源 OOF 的三维根 L2 选 γ。这不是 P1 通过冻结验收的版本。凡命中阈值的轴由规则锁定；不强制 X 或按目标房结果改阈值。

## 正式运行（Windows CMD，已激活 `pytorch`，从 `gemini` 根目录）

1. 候选模型，80 epoch；三折 OOF 使用 seed 42，全源 810 段 refit 使用 seeds 42/43/44：

   ```cmd
   python -B -u Step21_E04BlindEval\run_ours_v2_e04.py --full
   ```

2. 五个 WiFi 官方基线的主结果，使用源域 648 fit / 162 select：

   ```cmd
   python -B -u Step21_E04BlindEval\run_baselines_e04.py --model all --seed 42
   ```

3. 如需可选 Tier 2，建议在第一次查看真实 E04 指标前完成。不要根据主结果选择是否追加种子。

   ```cmd
   python -B -u Step21_E04BlindEval\run_baselines_e04.py --model xfi --seed 43 && python -B -u Step21_E04BlindEval\run_baselines_e04.py --model xfi --seed 44
   python -B -u Step21_E04BlindEval\run_baselines_e04.py --model metafipp --seed 43 && python -B -u Step21_E04BlindEval\run_baselines_e04.py --model metafipp --seed 44
   python -B -u Step21_E04BlindEval\run_baselines_e04.py --model hpeli --seed 43 && python -B -u Step21_E04BlindEval\run_baselines_e04.py --model hpeli --seed 44
   ```

4. 所有主预测就绪后执行终评：

   ```cmd
   python -B -u Step21_E04BlindEval\eval_e04_final.py --full
   ```

默认 CUDA。完成的预测包会校验后跳过；源训练保留可续跑 checkpoint。同一候选/基线在其源训练和选模结果落盘前不访问 E04。冻结后只读目标 WiFi，逐段 `eval()`；基线只在单段内部批处理帧。只有评估入口能读 E04 GT，且五个 seed-42 基线和候选全部通过预测包校验后才读。第一次评估后不要再根据 E04 结果改协议、选择模型或调参。

正式预测、日志、缓存分别进入 `predictions/`、`logs/`、`cache_e04/`；报告进入 `outputs/`。历史文件只读。`outputs/smoke/` 下全部为合成数据，包括 2 epoch seed-42 结果，不是正式基准。Smoke 只跑 HPE-Li++，因此 m=5 的两组只标记为未完成；完整家族由单测覆盖。
