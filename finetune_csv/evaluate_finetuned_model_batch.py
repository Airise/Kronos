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


def calc_metrics(y_true: pd.DataFrame, y_pred: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for col in cols:
        t = y_true[col].to_numpy(dtype=float)
        p = y_pred[col].to_numpy(dtype=float)
        out[col] = {
            "MAE": float(np.mean(np.abs(t - p))),
            "RMSE": float(np.sqrt(np.mean((t - p) ** 2))),
            "MAPE(%)": safe_mape(t, p),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch evaluation for finetuned Kronos model.")
    parser.add_argument("--data", default="../data_kronos_long.csv")
    parser.add_argument("--tokenizer", default="Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/tokenizer/best_model")
    parser.add_argument("--model", default="Y:/Kronos/finetune_csv/finetune_csv/finetuned/hk_run_local_smoke/basemodel/best_model")
    parser.add_argument("--lookback", type=int, default=192)
    parser.add_argument("--pred_len", type=int, default=24)
    parser.add_argument("--max_symbols", type=int, default=30)
    parser.add_argument("--sample_count", type=int, default=1)
    parser.add_argument("--out_csv", default="./finetuned/hk_run_local_smoke/eval_batch_metrics.csv")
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

    min_rows = args.lookback + args.pred_len
    symbol_counts = df.groupby("symbol").size().sort_values(ascending=False)
    candidate_symbols = symbol_counts[symbol_counts >= min_rows].index.tolist()[: args.max_symbols]
    if not candidate_symbols:
        raise ValueError(f"No symbols with at least {min_rows} rows.")

    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    model = Kronos.from_pretrained(args.model)
    predictor = KronosPredictor(model, tokenizer, max_context=args.lookback)

    features = ["open", "high", "low", "close", "volume", "amount"]
    rows = []

    for sym in candidate_symbols:
        sdf = df[df["symbol"] == sym].copy().sort_values("timestamps").reset_index(drop=True)

        x_df = sdf.loc[: args.lookback - 1, features]
        x_timestamp = sdf.loc[: args.lookback - 1, "timestamps"]
        y_timestamp = sdf.loc[args.lookback : args.lookback + args.pred_len - 1, "timestamps"]
        y_true = sdf.loc[args.lookback : args.lookback + args.pred_len - 1, features].reset_index(drop=True)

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

        m = calc_metrics(y_true, pred_df, features)
        row = {"symbol": sym, "rows": len(sdf)}
        for col in features:
            row[f"{col}_MAE"] = m[col]["MAE"]
            row[f"{col}_RMSE"] = m[col]["RMSE"]
            row[f"{col}_MAPE(%)"] = m[col]["MAPE(%)"]
        rows.append(row)

    metrics_df = pd.DataFrame(rows).sort_values("close_MAPE(%)", ascending=True).reset_index(drop=True)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"Evaluated symbols: {len(metrics_df)}")
    print(f"Saved metrics: {out_path.resolve()}")
    print("=" * 80)

    avg_cols = [c for c in metrics_df.columns if c.endswith("_MAE") or c.endswith("_RMSE") or c.endswith("_MAPE(%)")]
    avg = metrics_df[avg_cols].mean(numeric_only=True)

    print("Average metrics:")
    for k, v in avg.items():
        print(f"  {k}: {v:.6f}")

    print("\nTop 10 symbols by close_MAPE(%):")
    print(metrics_df[["symbol", "rows", "close_MAE", "close_RMSE", "close_MAPE(%)"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
