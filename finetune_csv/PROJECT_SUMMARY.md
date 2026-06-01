# Kronos 项目阶段性总结（本地训练 + 评估 + 回测）

## 1. 项目目标

本阶段目标是基于自定义港股 CSV 数据完成 Kronos 微调，并验证其在“预测 K 线走势 + 信号生成 + 简化回测”上的可行性。

---

## 2. 已完成工作

### 2.1 数据处理
- 将原始宽表 Excel 转换为 Kronos 可用长表格式：
  - `symbol, timestamps, open, high, low, close, volume, amount`
- 数据文件：
  - `Y:/Kronos/data_kronos_long.csv`

### 2.2 训练流程打通
- 已完成 tokenizer + basemodel 顺序训练
- 支持本地 GPU/CPU 运行
- 已处理常见路径问题（工作目录、相对路径、模型路径层级）

### 2.3 评估脚本
已新增并验证可用：
- 单标评估：`evaluate_finetuned_model.py`
- 批量评估：`evaluate_finetuned_model_batch.py`

### 2.4 信号与回测脚本
已新增并验证可用：
- 信号生成：`predict_and_signal.py`
- 单次信号回测：`backtest_signals.py`
- 回测参数网格：`backtest_grid_search.py`
- 滚动窗口回测：`backtest_rolling_windows.py`
- 滚动窗口参数搜索：`backtest_rolling_grid_search.py`

### 2.5 参数高效微调（冻结版）
已在 `finetune_base_model.py` 中加入冻结策略：
- `freeze_predictor_backbone`
- `unfreeze_last_n_layers`

并在配置中启用（冻结主干，仅训练头部 + 最后若干层）。

---

## 3. 当前关键结果

## 3.1 训练结果
- Basemodel 最佳验证损失（冻结版）：`3.5463`
- 训练成功完成，无中断

## 3.2 批量评估（30 symbols）
- `close_MAPE ≈ 19.66%`
- 说明：模型具备走势学习能力，但仍有提升空间

## 3.3 滚动回测最优参数（当前数据）
- `top_k = 10`
- `hold_period = 5`
- 代表性结果（rolling grid）：
  - `mean_portfolio_return ≈ +0.56%`
  - `positive_window_ratio ≈ 71.43%`
  - `mean_win_rate ≈ 51.43%`

## 3.4 单次信号回测（最终一次）
- `n_trades = 10`
- `avg_trade_return ≈ +2.45%`
- `win_rate = 70%`
- `portfolio_return ≈ +2.45%`

> 结论：当前“模型 + 策略参数”可进入 paper trading 验证阶段。

---

## 4. 当前推荐参数（基线）

### 4.1 信号参数
- `buy_threshold = 0.005`
- `vol_threshold = 0.08`
- `pred_len = 24`
- `lookback = 192`

### 4.2 回测参数
- `top_k = 10`
- `hold_period = 5`
- `fee_bps = 10`
- `slippage_bps = 5`
- `min_price = 1e-6`

---

## 5. 下一步计划

### 5.1 短期（1~2周）
1. 固定当前参数进行 paper trading
2. 每日（或每周期）记录：
   - 信号列表
   - 调仓记录
   - 组合净值
3. 每周复盘：
   - 胜率
   - 回撤
   - 收益稳定性

### 5.2 中期优化
1. A/B 对比：冻结版 vs 全量微调
2. 增加滚动窗口数量（提高统计稳定性）
3. 调整学习率与 epoch（避免过拟合）
4. 引入更严格风控（仓位上限、止损、行业暴露）

### 5.3 长期
- 封装成可调用预测服务（API）供 Agent 使用
- 构建自动化 paper trading runner（持仓、交易、净值全自动记录）

---

## 6. 注意事项

1. `volume/amount` 的 MAPE 易受近零分母影响，优先关注 `close/open/high/low`。
2. 回测结果受样本窗口影响明显，需坚持滚动评估而非单窗口结论。
3. 当前策略仍属研究验证阶段，实盘前需长期纸上交易验证。

---

## 7. 关键产物路径（当前）

- 模型：
  - `finetune_csv/finetuned/hk_run_local_smoke/tokenizer/best_model`
  - `finetune_csv/finetuned/hk_run_local_smoke/basemodel/best_model`
- 评估：
  - `finetune_csv/finetuned/hk_run_local_smoke/eval_batch_metrics.csv`
- 信号：
  - `finetune_csv/finetuned/hk_run_local_smoke/signal_report.csv`
- 回测：
  - `finetune_csv/finetuned/hk_run_local_smoke/backtest_metrics.json`
  - `finetune_csv/finetuned/hk_run_local_smoke/rolling_grid_results.csv`
  - `finetune_csv/finetuned/hk_run_local_smoke/rolling_grid_best.json`

---

如需继续推进，建议下一步优先实现：`paper_trading_runner.py`（自动化记录持仓与净值）。
