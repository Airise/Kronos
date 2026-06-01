import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor


def make_signal(last_close: float, pred_close_last: float, pred_close_series: np.ndarray,
                buy_threshold: float, sell_threshold: float, vol_threshold: float):
    expected_return = (pred_close_last - last_close) / max(abs(last_close), 1e-8)
    pred_vol = float(np.std(pred_close_series) / max(abs(np.mean(pred_close_series)), 1e-8))

    if expected_return > buy_threshold and pred_vol <= vol_threshold:
        signal = "buy"
        reason = "expected return above buy threshold and volatility acceptable"
    elif expected_return < -sell_threshold:
        signal = "sell"
        reason = "expected return below negative sell threshold"
    else:
        signal = "hold"
        reason = "no strong edge or volatility too high"

    return signal, float(expected_return), pred_vol, reason


def main():
    parser = argparse.ArgumentParser(description="Run finetuned Kronos prediction and generate trading signals.")
    parser.add_argument("--data", default="../data_kronos_long.csv")
    parser.add_argument("--tokenizer", default="./finetuned/hk_run_local_lora_clean_v1/tokenizer/best_model")
    parser.add_argument("--model", default="./finetuned/hk_run_local_lora_clean_v1/basemodel/best_model")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--pred_len", type=int, default=24)
    parser.add_argument("--max_symbols", type=int, default=30)
    parser.add_argument("--buy_threshold", type=float, default=0.02)
    parser.add_argument("--sell_threshold", type=float, default=0.02)
    parser.add_argument("--vol_threshold", type=float, default=0.03)
    parser.add_argument("--sample_count", type=int, default=1)
    parser.add_argument("--out_csv", default="./finetuned/hk_run_local_smoke/signal_report.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    req = ["symbol", "timestamps", "open", "high", "low", "close", "volume", "amount"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="coerce")
    df = df.dropna(subset=["timestamps"]).sort_values(["symbol", "timestamps"]).reset_index(drop=True)

    min_rows = args.lookback + args.pred_len
    symbol_counts = df.groupby("symbol").size().sort_values(ascending=False)
    symbols = symbol_counts[symbol_counts >= min_rows].index.tolist()[: args.max_symbols]
    if not symbols:
        raise ValueError(f"No symbols with at least {min_rows} rows.")

    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    model = Kronos.from_pretrained(args.model)
    predictor = KronosPredictor(model, tokenizer, max_context=args.lookback)

    rows = []
    for sym in symbols:
        sdf = df[df["symbol"] == sym].copy().sort_values("timestamps").reset_index(drop=True)

        x_df = sdf.loc[: args.lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
        x_timestamp = sdf.loc[: args.lookback - 1, "timestamps"]
        y_timestamp = sdf.loc[args.lookback: args.lookback + args.pred_len - 1, "timestamps"]

        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=args.pred_len,
            T=1.0,
            top_p=0.9,
            sample_count=args.sample_count,
            verbose=False,
        ).reset_index(drop=True)

        last_close = float(x_df["close"].iloc[-1])
        pred_close_series = pred_df["close"].to_numpy(dtype=float)
        pred_close_last = float(pred_close_series[-1])

        signal, expected_return, pred_vol, reason = make_signal(
            last_close, pred_close_last, pred_close_series,
            args.buy_threshold, args.sell_threshold, args.vol_threshold
        )

        rows.append({
            "symbol": sym,
            "last_timestamp": x_timestamp.iloc[-1],
            "forecast_end_timestamp": y_timestamp.iloc[-1],
            "last_close": last_close,
            "pred_close_last": pred_close_last,
            "expected_return": expected_return,
            "predicted_volatility": pred_vol,
            "signal": signal,
            "reason": reason,
        })

    report = pd.DataFrame(rows).sort_values(["signal", "expected_return"], ascending=[True, False]).reset_index(drop=True)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"Signals generated for {len(report)} symbols")
    print(f"Saved report: {out_path.resolve()}")
    print("Signal counts:")
    print(report["signal"].value_counts())
    print("=" * 80)
    print(report.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
