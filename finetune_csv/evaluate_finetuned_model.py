import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def pick_symbol(df: pd.DataFrame, symbol: str | None) -> str:
    if symbol:
        return symbol
    return str(df["symbol"].iloc[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate finetuned Kronos model on custom CSV.")
    parser.add_argument("--data", default="../data_kronos_long.csv", help="Path to long-format CSV")
    parser.add_argument("--symbol", default=None, help="Symbol to evaluate, e.g. 00038.HK")
    parser.add_argument("--tokenizer", default="./finetuned/hk_run_local_lora_clean_v1/tokenizer/best_model", help="Finetuned tokenizer path")
    parser.add_argument("--model", default="./finetuned/hk_run_local_lora_clean_v1/basemodel/best_model", help="Finetuned basemodel path")
    parser.add_argument("--lookback", type=int, default=512)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--sample_count", type=int, default=1)
    parser.add_argument("--out_csv", default="./finetuned/hk_run_local_smoke/eval_prediction.csv")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path.resolve()}")

    df = pd.read_csv(data_path)
    required_cols = ["symbol", "timestamps", "open", "high", "low", "close", "volume", "amount"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="coerce")
    df = df.dropna(subset=["timestamps"]).sort_values(["symbol", "timestamps"]).reset_index(drop=True)

    symbol = pick_symbol(df, args.symbol)
    sdf = df[df["symbol"] == symbol].copy().sort_values("timestamps").reset_index(drop=True)
    if len(sdf) < args.lookback + args.pred_len:
        raise ValueError(
            f"Not enough rows for symbol={symbol}. Need at least {args.lookback + args.pred_len}, got {len(sdf)}"
        )

    x_df = sdf.loc[: args.lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = sdf.loc[: args.lookback - 1, "timestamps"]
    y_timestamp = sdf.loc[args.lookback : args.lookback + args.pred_len - 1, "timestamps"]
    y_true = sdf.loc[args.lookback : args.lookback + args.pred_len - 1, ["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)

    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    model = Kronos.from_pretrained(args.model)
    predictor = KronosPredictor(model, tokenizer, max_context=args.lookback)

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

    metrics = {}
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        y_t = y_true[col].to_numpy(dtype=float)
        y_p = pred_df[col].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(y_t - y_p)))
        rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
        mape = safe_mape(y_t, y_p)
        metrics[col] = {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape}

    pred_out = pred_df.copy()
    pred_out.insert(0, "timestamps", y_timestamp.reset_index(drop=True))
    pred_out.insert(0, "symbol", symbol)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"Evaluation symbol: {symbol}")
    print(f"Data rows for symbol: {len(sdf)}")
    print(f"Prediction rows: {len(pred_df)}")
    print(f"Prediction saved: {out_path.resolve()}")
    print("=" * 80)
    for k, v in metrics.items():
        print(f"[{k}] MAE={v['MAE']:.6f}, RMSE={v['RMSE']:.6f}, MAPE={v['MAPE(%)']:.4f}%")


if __name__ == "__main__":
    main()
