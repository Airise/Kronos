# 本地微调与评估工作流总结（Kronos / CSV）

本文档记录当前仓库里已经完成的本地流程，方便你后续迁移到云端 4090 做正式训练。

## 1. 已完成内容

- 已将原始宽表 Excel（多股票、多列）转换为 Kronos 可用长表：`data_kronos_long.csv`
- 已完成一次本地 smoke 训练（Tokenizer + BaseModel）
- 已新增单标的评估脚本：`finetune_csv/evaluate_finetuned_model.py`
- 已新增批量评估脚本：`finetune_csv/evaluate_finetuned_model_batch.py`

## 2. 数据格式说明

训练与评估使用的长表 CSV 需要以下字段：

- `symbol`
- `timestamps`
- `open`
- `high`
- `low`
- `close`
- `volume`
- `amount`

当前数据文件：

- `Y:/Kronos/data_kronos_long.csv`

## 3. 本地 smoke 训练配置

配置文件：

- `finetune_csv/configs/config_ali09988_candle-5min.yaml`

当前用于本地验证的关键参数（已调整）：

- `tokenizer_epochs: 2`
- `basemodel_epochs: 2`
- `batch_size: 16`
- `num_workers: 2`
- `predictor_learning_rate: 4e-5`
- `exp_name: hk_run_local_smoke`

预训练模型来源：

- `NeoQuasar/Kronos-Tokenizer-base`
- `NeoQuasar/Kronos-small`

## 4. 本地训练结果（已完成）

训练成功完成，输出路径如下：

- Tokenizer best model:
  - `./finetune_csv/finetuned/hk_run_local_smoke/tokenizer/best_model`
- Basemodel best model:
  - `./finetune_csv/finetuned/hk_run_local_smoke/basemodel/best_model`

训练日志目录：

- `./finetune_csv/finetuned/hk_run_local_smoke/logs`

一次 smoke 结果（历史日志）：

- Basemodel best val loss: `3.5627`
- 总训练耗时约：`45 分钟`

## 5. 评估脚本使用

### 5.1 单标的评估

脚本：`finetune_csv/evaluate_finetuned_model.py`

示例命令（注意路径请与实际一致）：

```bash
python evaluate_finetuned_model.py \
  --data Y:/Kronos/data_kronos_long.csv \
  --symbol 00038.HK \
  --tokenizer Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/tokenizer/best_model \
  --model Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/basemodel/best_model \
  --lookback 192 \
  --pred_len 24
```

输出：

- 控制台打印每个字段的 `MAE / RMSE / MAPE`
- 预测明细 CSV：`./finetuned/hk_run_local_smoke/eval_prediction.csv`

> 说明：如果报 `Not enough rows`，说明该 symbol 历史长度不足，需要减小 `lookback + pred_len` 或换更长的 symbol。

### 5.2 批量评估

脚本：`finetune_csv/evaluate_finetuned_model_batch.py`

示例命令：

```bash
python evaluate_finetuned_model_batch.py \
  --data ../data_kronos_long.csv \
  --tokenizer Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/tokenizer/best_model \
  --model Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/basemodel/best_model \
  --lookback 192 \
  --pred_len 24 \
  --max_symbols 30 \
  --out_csv ./finetuned/hk_run_local_smoke/eval_batch_metrics.csv
```

输出：

- 控制台打印平均指标
- Top10 symbol（按 `close_MAPE(%)`）
- 完整批量指标 CSV：`eval_batch_metrics.csv`

## 6. 常见问题与处理

### 6.1 `ModuleNotFoundError: No module named 'model'`

请在 `finetune_csv` 目录内运行训练脚本，或设置 `PYTHONPATH` 指向项目根目录。

### 6.2 `Not enough rows for symbol`

该标的数据长度不足，调整：

- 减小 `lookback` / `pred_len`
- 或选择样本更长的 symbol

### 6.3 `HFValidationError`（本地路径被识别为 repo id）

通常是模型路径写错或目录不存在。优先用绝对路径。

## 7. 上云 4090 正式训练建议

建议在云端把 smoke 参数改为正式参数后再跑：

- `tokenizer_epochs: 10~20`
- `basemodel_epochs: 10~20`
- `batch_size: 16~24`（OOM 时降到 8/12）
- 保留验证集与 best checkpoint
- 训练后使用批量评估脚本对比本地 smoke 与云端结果

## 8. 从预测到投资建议的落地方案

可以做“投资决策辅助”，但不建议把模型输出当作单一买卖信号。建议采用三层结构：

1. 预测层（Kronos）
   - 输入：最近 `lookback` 根K线
   - 输出：未来 `pred_len` 的 OHLCV 预测结果

2. 策略层（规则/统计）
   - 把预测结果转成可执行信号（如看多/看空/观望）
   - 示例规则：
     - `expected_return = (pred_close_last - last_close) / last_close`
     - 若 `expected_return > buy_threshold` 且波动率低于阈值 -> 候选买入
     - 若 `expected_return < -sell_threshold` -> 候选减仓/卖出
     - 否则观望

3. 风控层（必须）
   - 单票最大仓位（如 5%）
   - 最大回撤阈值（如 10%）
   - 止损止盈规则（如 -3% / +6%）
   - 手续费、滑点、流动性过滤

### 8.1 最小建议输出格式（给 Agent）

建议把最终输出规范为结构化字段，便于 Agent 解读：

- `symbol`
- `signal`（buy / hold / sell）
- `expected_return`
- `predicted_volatility`
- `confidence_score`
- `risk_flags`（如高波动、低流动性、回撤超阈值）
- `reason`（自然语言解释）

### 8.2 先做“建议辅助”，再做“自动交易”

推荐阶段化推进：

- 阶段 1：仅输出建议 + 人工审核
- 阶段 2：小资金沙盒仿真（含交易成本）
- 阶段 3：实盘低仓位
- 阶段 4：持续监控与再训练

## 9. 备注

Kronos 属于时序预测模型，不是聊天型 LLM。
如果要用于 Agent，建议将预测过程封装为 API（如 `/predict`），由 Agent 调用并解释结果。