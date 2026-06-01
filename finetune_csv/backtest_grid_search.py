import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def run_one_backtest(signal_df: pd.DataFrame, data_df: pd.DataFrame,
                     buy_threshold: float, vol_threshold: float,
                     top_k: int, hold_period: int,
                     fee_bps: float, slippage_bps: float):
    df = signal_df.copy()
    cands = df[(df["expected_return"] > buy_threshold) & (df["predicted_volatility"] <= vol_threshold)].copy()
    cands = cands.sort_values("expected_return", ascending=False).head(top_k)

    total_cost = (fee_bps + slippage_bps) / 10000.0 * 2.0
    trades = []

    for sym in cands["symbol"].tolist():
        sdf = data_df[data_df["symbol"] == sym].copy().sort_values("timestamps").reset_index(drop=True)
        if len(sdf) < hold_period + 1:
            continue
        entry_idx = len(sdf) - (hold_period + 1)
        exit_idx = len(sdf) - 1
        entry = float(sdf.loc[entry_idx, "close"])
        exit_ = float(sdf.loc[exit_idx, "close"])
        gross = exit_ / entry - 1.0
        net = gross - total_cost
        trades.append(net)

    if len(trades) == 0:
        return {
            "n_trades": 0,
            "portfolio_return": np.nan,
            "avg_trade_return": np.nan,
            "win_rate": np.nan,
        }

    trades = np.array(trades, dtype=float)
    return {
        "n_trades": int(len(trades)),
        "portfolio_return": float(np.mean(trades)),
        "avg_trade_return": float(np.mean(trades)),
        "win_rate": float(np.mean(trades > 0)),
    }


def parse_list(s: str, cast_fn):
    return [cast_fn(x.strip()) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Grid search backtest on signal report.")
    parser.add_argument("--data", default="../data_kronos_long.csv")
    parser.add_argument("--signal", default="./finetune_csv/finetuned/hk_run_local_smoke/signal_report.csv")
    parser.add_argument("--buy_thresholds", default="0.005,0.01,0.015,0.02")
    parser.add_argument("--vol_thresholds", default="0.03,0.05,0.08")
    parser.add_argument("--top_ks", default="5,10,15,20")
    parser.add_argument("--hold_periods", default="1,3,5")
    parser.add_argument("--fee_bps", type=float, default=10.0)
    parser.add_argument("--slippage_bps", type=float, default=5.0)
    parser.add_argument("--out_csv", default="./finetune_csv/finetuned/hk_run_local_smoke/backtest_grid_results.csv")
    args = parser.parse_args()

    data_df = pd.read_csv(args.data)
    signal_df = pd.read_csv(args.signal)

    data_df["timestamps"] = pd.to_datetime(data_df["timestamps"], errors="coerce")
    data_df = data_df.dropna(subset=["timestamps"]).sort_values(["symbol", "timestamps"]).reset_index(drop=True)

    buy_thresholds = parse_list(args.buy_thresholds, float)
    vol_thresholds = parse_list(args.vol_thresholds, float)
    top_ks = parse_list(args.top_ks, int)
    hold_periods = parse_list(args.hold_periods, int)

    rows = []
    for bt, vt, tk, hp in product(buy_thresholds, vol_thresholds, top_ks, hold_periods):
        m = run_one_backtest(
            signal_df=signal_df,
            data_df=data_df,
            buy_threshold=bt,
            vol_threshold=vt,
            top_k=tk,
            hold_period=hp,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
        )
        rows.append({
            "buy_threshold": bt,
            "vol_threshold": vt,
            "top_k": tk,
            "hold_period": hp,
            **m,
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["portfolio_return", "win_rate"], ascending=[False, False], na_position="last").reset_index(drop=True)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"Grid search done. Total combos: {len(out)}")
    print(f"Saved: {out_path.resolve()}")
    print("Top 15 combos:")
    print(out.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
