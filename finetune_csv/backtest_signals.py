import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return float(dd.min())


def annualized_return(equity: pd.Series, periods_per_year: int = 252) -> float:
    if len(equity) < 2:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    years = len(equity) / periods_per_year
    if years <= 0:
        return 0.0
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)


def sharpe_ratio(ret: pd.Series, periods_per_year: int = 252) -> float:
    mu = ret.mean()
    sigma = ret.std(ddof=1)
    if sigma == 0 or np.isnan(sigma):
        return 0.0
    return float((mu / sigma) * np.sqrt(periods_per_year))


def main():
    parser = argparse.ArgumentParser(description="Simple top-k backtest from signal report.")
    parser.add_argument("--data", default="../data_kronos_long.csv", help="Long-format OHLCV csv")
    parser.add_argument("--signal", default="./finetuned/hk_run_local_smoke/signal_report.csv", help="Signal report from predict_and_signal.py")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--fee_bps", type=float, default=10.0, help="One-way transaction fee in bps")
    parser.add_argument("--slippage_bps", type=float, default=5.0, help="One-way slippage in bps")
    parser.add_argument("--hold_period", type=int, default=1, help="Hold for N bars then exit")
    parser.add_argument("--out_dir", default="./finetune_csv/finetuned/hk_run_local_smoke")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    signals = pd.read_csv(args.signal)

    required_data_cols = {"symbol", "timestamps", "close"}
    required_sig_cols = {"symbol", "signal", "expected_return"}
    if not required_data_cols.issubset(set(data.columns)):
        raise ValueError(f"Data missing required columns: {required_data_cols - set(data.columns)}")
    if not required_sig_cols.issubset(set(signals.columns)):
        raise ValueError(f"Signal file missing required columns: {required_sig_cols - set(signals.columns)}")

    data["timestamps"] = pd.to_datetime(data["timestamps"], errors="coerce")
    data = data.dropna(subset=["timestamps"]).sort_values(["symbol", "timestamps"]).reset_index(drop=True)

    # pick buy candidates and rank by expected_return
    cands = signals[signals["signal"] == "buy"].copy()
    if cands.empty:
        print("No buy signals found. Backtest aborted.")
        return

    cands = cands.sort_values("expected_return", ascending=False).head(args.top_k)
    selected_symbols = cands["symbol"].tolist()

    # for each selected symbol, use last available close as entry, and close after hold_period bars
    rows = []
    total_cost = (args.fee_bps + args.slippage_bps) / 10000.0 * 2.0  # round trip

    for sym in selected_symbols:
        sdf = data[data["symbol"] == sym].copy().sort_values("timestamps").reset_index(drop=True)
        if len(sdf) < args.hold_period + 1:
            continue

        entry_idx = len(sdf) - (args.hold_period + 1)
        exit_idx = len(sdf) - 1

        entry_price = float(sdf.loc[entry_idx, "close"])
        exit_price = float(sdf.loc[exit_idx, "close"])
        gross_ret = exit_price / entry_price - 1.0
        net_ret = gross_ret - total_cost

        rows.append({
            "symbol": sym,
            "entry_time": sdf.loc[entry_idx, "timestamps"],
            "exit_time": sdf.loc[exit_idx, "timestamps"],
            "entry_close": entry_price,
            "exit_close": exit_price,
            "gross_return": gross_ret,
            "net_return": net_ret,
        })

    trades = pd.DataFrame(rows)
    if trades.empty:
        print("No valid trades generated after filtering.")
        return

    # equal-weight portfolio over generated trades (single rebalance snapshot style)
    portfolio_ret = trades["net_return"].mean()
    equity = pd.Series([1.0, 1.0 + portfolio_ret], name="equity")
    rets = equity.pct_change().dropna()

    metrics = {
        "n_trades": int(len(trades)),
        "top_k": int(args.top_k),
        "avg_trade_return": float(trades["net_return"].mean()),
        "win_rate": float((trades["net_return"] > 0).mean()),
        "portfolio_return": float(portfolio_ret),
        "annualized_return_proxy": annualized_return(equity),
        "max_drawdown_proxy": max_drawdown(equity),
        "sharpe_proxy": sharpe_ratio(rets) if len(rets) > 0 else 0.0,
        "fee_bps": float(args.fee_bps),
        "slippage_bps": float(args.slippage_bps),
        "hold_period": int(args.hold_period),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trades_path = out_dir / "backtest_trades.csv"
    equity_path = out_dir / "backtest_equity_curve.csv"
    metrics_path = out_dir / "backtest_metrics.json"

    trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    pd.DataFrame({"step": [0, 1], "equity": equity.values}).to_csv(equity_path, index=False, encoding="utf-8-sig")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Backtest completed")
    print(f"Trades saved: {trades_path.resolve()}")
    print(f"Equity saved: {equity_path.resolve()}")
    print(f"Metrics saved: {metrics_path.resolve()}")
    print("=" * 80)
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
