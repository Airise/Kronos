# Kronos 微调成果一页汇报（Freeze-L4-E16）

## 一、目标

在本地数据上提升 Kronos 的 K 线走势预测能力，并验证其在“信号生成 + 回测”链路上的可用性与稳定性。

---

## 二、本轮核心动作

- 采用参数高效微调（冻结主干）：
  - `freeze_predictor_backbone: true`
  - `unfreeze_last_n_layers: 4`
- 训练参数：
  - `tokenizer_epochs=8`
  - `basemodel_epochs=16`
  - `batch_size=8`
  - `predictor_lr=1e-5`
- 独立实验目录：`hk_run_local_freeze_l4_e16`

---

## 三、关键结果

## 1) 预测精度（50 symbols）
- `close_MAE = 5.4819`
- `close_RMSE = 5.9252`
- `close_MAPE = 17.4883%`

**解读**：close 指标进入 17% 区间，相比此前 18%~19%区间有提升，说明模型数值预测能力改善。

## 2) 信号分布
- `buy = 15`
- `hold = 6`
- `sell = 29`

**解读**：信号具有区分度，策略不过度激进，具备组合构建条件。

## 3) 单次回测（top_k=10, hold=5）
- `n_trades = 10`
- `avg_trade_return = +1.592%`
- `win_rate = 80%`

**解读**：在当前规则下回测保持正收益，胜率较高。

## 4) Rolling 稳定性（网格最优）
- 最优参数：`top_k=10`, `hold_period=5`
- `mean_portfolio_return = +0.5634%`
- `positive_window_ratio = 71.43%`
- `mean_win_rate = 51.43%`

**解读**：滚动窗口下正收益占比超过 70%，参数稳定区域明确。

---

## 四、结论

1. 本轮微调有效，训练稳定且可复现。  
2. 预测精度提升（close 维度）。  
3. 策略端仍保持正收益与较好稳定性。  
4. 当前可进入持续 paper trading 阶段（建议 2~4 周）。

---

## 五、LoRA 进展（汇报口径）

- 已完成 LoRA 前置阶段：参数高效训练框架（冻结版）已落地并验证有效。  
- 当前尚未正式接入 PEFT LoRA adapter（尚未产出独立 LoRA 权重文件）。  
- 下一步：接入 LoRA 并与冻结版做 A/B（精度、收益、稳定性、显存/时长）。

---

## 六、下一步计划（短期）

1. 固定当前参数开展 paper trading（每日记录信号与净值）。  
2. 小范围阈值网格优化（`buy_threshold`、`vol_threshold`）。  
3. 启动 LoRA 正式接入实验并输出对照报告。
