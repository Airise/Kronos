import argparse
import json
from itertools import product
from pathlib import Path

import pandas as pd

from backtest_rolling_windows import run_window_backtest


def parse_list(s: str, cast):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def evaluate_combo(df, unique_ts, window_size, step_size, top_k, hold_period, fee_bps, slippage_bps, min_price):
    rows = []
    for start in range(0, max(0, len(unique_ts) - window_size), step_size):
        end = start + window_size
        if end >= len(unique_ts):
            break
        ts_start = unique_ts[start]
        ts_end = unique_ts[end - 1]

        df_window = df[(df["timestamps"] >= ts_start) & (df["timestamps"] <= ts_end)].copy()
        m = run_window_backtest(
            df_window=df_window,
            top_k=top_k,
            hold_period=hold_period,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            min_price=min_price,
        )
        rows.append(m)

    tmp = pd.DataFrame(rows)
    valid = tmp.dropna(subset=["portfolio_return"])
    if len(valid) == 0:
        return {
            "n_windows": len(tmp),
            "n_valid_windows": 0,
            "mean_portfolio_return": float("nan"),
            "std_portfolio_return": float("nan"),
            "positive_window_ratio": float("nan"),
            "mean_win_rate": float("nan"),
            "mean_n_trades": float("nan"),
        }

    return {
        "n_windows": int(len(tmp)),
        "n_valid_windows": int(len(valid)),
        "mean_portfolio_return": float(valid["portfolio_return"].mean()),
        "std_portfolio_return": float(valid["portfolio_return"].std(ddof=1)) if len(valid) > 1 else 0.0,
        "positive_window_ratio": float((valid["portfolio_return"] > 0).mean()),
        "mean_win_rate": float(valid["win_rate"].mean()),
        "mean_n_trades": float(valid["n_trades"].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Rolling-window grid search for robust strategy params.")
    parser.add_argument("--data", default="../data_kronos_long.csv")
    parser.add_argument("--window_size", type=int, default=120)
    parser.add_argument("--step_size", type=int, default=20)
    parser.add_argument("--top_ks", default="10,15,20")
    parser.add_argument("--hold_periods", default="3,5")
    parser.add_argument("--fee_bps", type=float, default=10.0)
    parser.add_argument("--slippage_bps", type=float, default=5.0)
    parser.add_argument("--min_price", type=float, default=1e-6)
    parser.add_argument("--out_dir", default="./finetune_csv/finetuned/hk_run_local_smoke")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if not {"symbol", "timestamps", "close"}.issubset(df.columns):
        raise ValueError("data must include symbol,timestamps,close")

    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="coerce")
    df = df.dropna(subset=["timestamps"]).sort_values(["timestamps", "symbol"]).reset_index(drop=True)
    unique_ts = sorted(df["timestamps"].unique())

    top_ks = parse_list(args.top_ks, int)
    hold_periods = parse_list(args.hold_periods, int)

    rows = []
    for tk, hp in product(top_ks, hold_periods):
        m = evaluate_combo(
            df=df,
            unique_ts=unique_ts,
            window_size=args.window_size,
            step_size=args.step_size,
            top_k=tk,
            hold_period=hp,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            min_price=args.min_price,
        )
        rows.append({"top_k": tk, "hold_period": hp, **m})

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values(
        ["mean_portfolio_return", "positive_window_ratio", "mean_win_rate"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "rolling_grid_results.csv"
    json_path = out_dir / "rolling_grid_best.json"

    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    best = out_df.iloc[0].to_dict() if len(out_df) else {}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2, default=str)

    print("=" * 80)
    print("Rolling grid search completed")
    print(f"Saved: {csv_path.resolve()}")
    print(f"Best:  {json_path.resolve()}")
    print("Top results:")
    print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
