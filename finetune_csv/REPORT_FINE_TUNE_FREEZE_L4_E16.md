# Kronos 微调阶段成果详细报告（Freeze-L4-E16）

## 1. 报告目的

本文档用于汇报本轮微调（`hk_run_local_freeze_l4_e16`）的技术动作、关键结果、指标意义、风险点与下一步计划，并补充说明当前 LoRA 微调的进展。

---

## 2. 本轮优化做了什么

## 2.1 训练策略：参数高效“冻结版”

在 `finetune_base_model.py` 中新增并启用了冻结策略：

- `freeze_predictor_backbone: true`
- `unfreeze_last_n_layers: 4`

含义：
- 先冻结 predictor 主干绝大部分参数
- 仅训练输出头部 + 最后 4 层（可训练参数显著减少）

这样做的目的：
1. 降低显存和计算压力（本地 3060 友好）
2. 降低过拟合风险
3. 提高训练稳定性与可复现性

## 2.2 超参数设置

本轮核心配置：

- `tokenizer_epochs: 8`
- `basemodel_epochs: 16`
- `batch_size: 8`
- `predictor_learning_rate: 1e-5`

解释：
- 较小 lr + 冻结主干，属于“保守微调”策略，优先稳健泛化

## 2.3 实验隔离

- `exp_name: hk_run_local_freeze_l4_e16`
- 输出目录：`finetune_csv/finetuned/hk_run_local_freeze_l4_e16/`

目的：避免覆盖历史最佳模型，便于 A/B 对比。

---

## 3. 训练结果与意义

### 3.1 训练完成情况

- 训练顺利结束（tokenizer + basemodel 完整跑完）
- 模型产物完整：
  - `tokenizer/best_model`
  - `basemodel/best_model`

### 3.2 最佳验证损失（Best Val Loss）意义

本轮训练日志显示 best validation loss 处于历史可接受区间（并有改善）。

**指标意义**：
- Validation loss 反映模型在“未参与训练的数据片段”上的拟合误差
- loss 下降通常表示学习有效
- 但 loss 不是交易收益的直接目标，必须结合后续预测指标与回测指标共同判断

---

## 4. 批量评估结果（预测能力）

脚本：`evaluate_finetuned_model_batch.py`（50 symbols）

核心结果：
- `close_MAE: 5.4819`
- `close_RMSE: 5.9252`
- `close_MAPE: 17.4883%`

### 4.1 每个指标是什么意思

1. **MAE（平均绝对误差）**
   - 含义：预测值与真实值偏差的平均绝对值
   - 越小越好
   - 对异常值不如 RMSE 敏感

2. **RMSE（均方根误差）**
   - 含义：误差平方后再开方
   - 越小越好
   - 对“大错一次”惩罚更重

3. **MAPE（平均绝对百分比误差）**
   - 含义：误差占真实值的百分比
   - 越小越好
   - 便于跨不同价位股票比较

### 4.2 本轮结果怎么解读

- `close_MAPE 17.49%` 优于此前常见 `18%~19%` 区间
- 说明在“close 价格预测精度”上本轮有实质提升

### 4.3 为什么 volume/amount 的 MAPE 很大

- 当真实值接近 0 时，MAPE 分母会导致数值爆炸
- 这类指标在量额字段上解释性弱
- 实践中应重点看 OHLC，尤其 `close`；量额可改用 MAE/SMAPE/分位误差

---

## 5. 信号结果与意义

脚本：`predict_and_signal.py`

信号分布（50 symbols）：
- `buy: 15`
- `hold: 6`
- `sell: 29`

### 5.1 指标意义

- `buy/hold/sell` 是由 `expected_return` 与 `predicted_volatility` 双阈值规则得到
- 不是“模型分类输出”，而是“模型预测 + 策略规则”的组合结果

### 5.2 本轮分布解读

- 有足够 buy（15）可构建组合，不是“几乎无交易”
- sell 占比高说明策略偏谨慎，不会盲目乐观
- hold 不多，表示当前阈值下信号分辨率较强

---

## 6. 单次回测结果与意义

脚本：`backtest_signals.py`  
参数：`top_k=10`, `hold_period=5`, `fee_bps=10`, `slippage_bps=5`

结果：
- `n_trades: 10`
- `avg_trade_return: +1.592%`
- `win_rate: 80%`

### 6.1 每个指标的业务含义

1. **n_trades**：交易笔数
   - 过少容易偶然性大

2. **avg_trade_return**：单笔平均收益
   - 直接反映交易质量

3. **win_rate**：胜率
   - 胜率高不一定收益高（还取决于盈亏比）

### 6.2 本轮解读

- 正收益 + 高胜率，说明当前参数下策略可用
- 但样本数（10）仍偏小，需 rolling + paper trading 进一步确认

---

## 7. Rolling Grid 结果与意义（稳定性）

脚本：`backtest_rolling_grid_search.py`

最优组合：
- `top_k=10`
- `hold_period=5`

关键值：
- `mean_portfolio_return: +0.5634%`
- `positive_window_ratio: 71.43%`
- `mean_win_rate: 51.43%`

### 7.1 指标意义

1. **mean_portfolio_return**：滚动窗口平均收益
2. **positive_window_ratio**：正收益窗口占比（稳定性核心指标）
3. **mean_win_rate**：窗口内平均胜率

### 7.2 本轮解读

- 正收益窗口占比 > 70%，说明不是只在单一窗口有效
- `top_k=10 + hold=5` 连续多轮都最优，参数鲁棒性较好

---

## 8. 本轮总体结论

1. 冻结版微调策略在本地硬件条件下有效，训练稳定。  
2. 预测精度（`close_MAPE`）有明确提升。  
3. 策略回测仍保持正收益与较高胜率。  
4. 当前可进入“持续 paper trading”阶段，但暂不建议直接实盘重仓。

---

## 9. LoRA 微调进展与当前决策（重点说明）

## 9.1 已完成尝试

- 已完成 LoRA 接入前置准备（配置与代码层）
- 已尝试在当前工程上接入 LoRA 训练路径并进行调试

## 9.2 当前状态与结论

- 由于当前项目为自定义 Kronos 结构，LoRA 需要与内部层命名精确匹配，调试复杂度较高。
- 在本阶段内，LoRA 路线未形成稳定、可复现实验闭环。
- **项目已决定阶段性暂停 LoRA 路线，回退到已验证稳定的“冻结版参数高效微调”作为当前基线方案。**

## 9.3 当前生产基线

- `use_lora: false`
- `freeze_predictor_backbone: true`
- `unfreeze_last_n_layers: 4`

该基线已验证：
- 训练稳定可跑通
- close 指标有改善
- 回测结果保持正向

---

## 10. 后续行动建议

1. 固定当前最优策略参数进行 2~4 周 paper trading
2. 对 `buy_threshold/vol_threshold` 做小网格收益优化
3. 启动 LoRA 正式接入并做对照实验

---

## 11. 关键产物路径

- 模型目录：
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/tokenizer/best_model`
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/basemodel/best_model`
- 评估：
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/eval_batch_metrics.csv`
- 信号：
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/signal_report.csv`
- 回测：
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/backtest_metrics.json`
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/rolling_grid_results.csv`
  - `finetune_csv/finetuned/hk_run_local_freeze_l4_e16/rolling_grid_best.json`
