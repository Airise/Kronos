import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run_window_backtest(
    df_window: pd.DataFrame,
    top_k: int,
    hold_period: int,
    fee_bps: float,
    slippage_bps: float,
    min_price: float,
):
    # simple cross-sectional momentum proxy from past hold_period return
    syms = []
    for sym, sdf in df_window.groupby("symbol"):
        sdf = sdf.sort_values("timestamps").reset_index(drop=True)
        if len(sdf) < hold_period + 2:
            continue

        # guard against invalid/zero prices
        p0 = float(sdf["close"].iloc[-(hold_period + 2)])
        p1 = float(sdf["close"].iloc[-2])
        p2 = float(sdf["close"].iloc[-1])

        if not np.isfinite(p0) or not np.isfinite(p1) or not np.isfinite(p2):
            continue
        if p0 <= min_price or p1 <= min_price or p2 <= min_price:
            continue

        # use past hold_period return as ranking signal
        past_ret = p1 / p0 - 1.0
        next_ret = p2 / p1 - 1.0
        if not np.isfinite(past_ret) or not np.isfinite(next_ret):
            continue

        syms.append((sym, float(past_ret), float(next_ret)))

    if not syms:
        return {"n_trades": 0, "portfolio_return": np.nan, "win_rate": np.nan}

    rank_df = pd.DataFrame(syms, columns=["symbol", "signal", "next_ret"]).sort_values("signal", ascending=False)
    pick = rank_df.head(top_k).copy()

    cost = (fee_bps + slippage_bps) / 10000.0 * 2.0
    pick["net_ret"] = pick["next_ret"] - cost

    return {
        "n_trades": int(len(pick)),
        "portfolio_return": float(pick["net_ret"].mean()),
        "win_rate": float((pick["net_ret"] > 0).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Rolling-window robustness backtest.")
    parser.add_argument("--data", default="../data_kronos_long.csv")
    parser.add_argument("--window_size", type=int, default=120)
    parser.add_argument("--step_size", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument("--hold_period", type=int, default=5)
    parser.add_argument("--fee_bps", type=float, default=10.0)
    parser.add_argument("--slippage_bps", type=float, default=5.0)
    parser.add_argument("--min_price", type=float, default=1e-8, help="Filter rows with close <= min_price")
    parser.add_argument("--out_dir", default="./finetune_csv/finetuned/hk_run_local_smoke")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if not {"symbol", "timestamps", "close"}.issubset(df.columns):
        raise ValueError("data must include symbol,timestamps,close")

    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="coerce")
    df = df.dropna(subset=["timestamps"]).sort_values(["timestamps", "symbol"]).reset_index(drop=True)

    unique_ts = sorted(df["timestamps"].unique())
    rows = []

    for start in range(0, max(0, len(unique_ts) - args.window_size), args.step_size):
        end = start + args.window_size
        if end >= len(unique_ts):
            break
        ts_start = unique_ts[start]
        ts_end = unique_ts[end - 1]

        df_window = df[(df["timestamps"] >= ts_start) & (df["timestamps"] <= ts_end)].copy()
        m = run_window_backtest(
            df_window,
            top_k=args.top_k,
            hold_period=args.hold_period,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            min_price=args.min_price,
        )
        rows.append({
            "window_start": ts_start,
            "window_end": ts_end,
            **m,
        })

    result = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_path = out_dir / "rolling_backtest_windows.csv"
    summary_path = out_dir / "rolling_backtest_summary.json"

    result.to_csv(detail_path, index=False, encoding="utf-8-sig")

    valid = result.dropna(subset=["portfolio_return"])
    summary = {
        "n_windows": int(len(result)),
        "n_valid_windows": int(len(valid)),
        "mean_portfolio_return": float(valid["portfolio_return"].mean()) if len(valid) else np.nan,
        "std_portfolio_return": float(valid["portfolio_return"].std(ddof=1)) if len(valid) > 1 else 0.0,
        "positive_window_ratio": float((valid["portfolio_return"] > 0).mean()) if len(valid) else np.nan,
        "mean_win_rate": float(valid["win_rate"].mean()) if len(valid) else np.nan,
        "top_k": int(args.top_k),
        "hold_period": int(args.hold_period),
        "fee_bps": float(args.fee_bps),
        "slippage_bps": float(args.slippage_bps),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("=" * 80)
    print("Rolling-window backtest completed")
    print(f"Detail saved: {detail_path.resolve()}")
    print(f"Summary saved: {summary_path.resolve()}")
    print("=" * 80)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
