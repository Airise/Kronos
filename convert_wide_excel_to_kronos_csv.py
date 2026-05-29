import argparse
from pathlib import Path

import pandas as pd


FIELD_MAP = {
    "开盘价": "open",
    "收盘价": "close",
    "最高价": "high",
    "最低价": "low",
    "成交量": "volume",
    "成交金额": "amount",
}


def normalize_symbol(raw: str) -> str:
    s = str(raw).strip()
    s = s.replace(" ", "")
    s = s.replace("\u3000", "")  # 全角空格
    return s


def normalize_field(raw: str) -> str:
    s = str(raw).strip()
    s = s.replace("\u3000", "")
    s = s.replace(" ", "")
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert wide Excel/CSV market table to Kronos long format.")
    parser.add_argument("--input", default="data.xlsx", help="Input xlsx/csv path")
    parser.add_argument("--sheet", default=0, help="Sheet name or index for xlsx")
    parser.add_argument("--output", default="data_kronos_long.csv", help="Output csv path")
    parser.add_argument("--preview", type=int, default=10, help="Rows to preview")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path.resolve()}")
        return

    try:
        if input_path.suffix.lower() in [".xlsx", ".xlsm", ".xls"]:
            df_raw = pd.read_excel(input_path, sheet_name=args.sheet, header=[0, 1], engine="openpyxl")
        else:
            # CSV 多级表头场景
            df_raw = pd.read_csv(input_path, header=[0, 1], encoding="utf-8")
    except Exception as e:
        print(f"[ERROR] Failed to load input file: {e}")
        return

    if df_raw.empty:
        print("[ERROR] Input is empty.")
        return

    # 你的文件结构：header=[0,1] 后，真正“字段名行”通常在数据第1行（index=0）
    # 例如：开盘价/收盘价/最高价/最低价/成交量/成交金额/换手率
    # 真正数据从 index=1 开始

    print("[INFO] First 12 column headers:")
    for i, c in enumerate(df_raw.columns[:12]):
        print(f"  {i}: {c}")

    field_row = df_raw.iloc[0]
    data_df = df_raw.iloc[1:].copy()

    dt_col = df_raw.columns[0]
    dt_series = pd.to_datetime(data_df[dt_col], errors="coerce")

    records = []
    matched_fields = set()

    for col_idx, col in enumerate(df_raw.columns[1:], start=1):
        # 第二层列名里是股票代码（如 00038.HK / 00038.HK.1）
        symbol_token = str(col[1]).strip()
        symbol = symbol_token.split(".")
        if len(symbol) >= 2:
            symbol = f"{symbol[0]}.{symbol[1]}"
        else:
            symbol = symbol_token
        symbol = normalize_symbol(symbol)

        field_raw = normalize_field(field_row.iloc[col_idx])
        if field_raw not in FIELD_MAP:
            continue

        target_field = FIELD_MAP[field_raw]
        matched_fields.add(field_raw)

        s = pd.to_numeric(data_df[col], errors="coerce")

        tmp = pd.DataFrame({
            "symbol": symbol,
            "timestamps": dt_series,
            target_field: s,
        })
        records.append(tmp)

    if not records:
        print("[ERROR] No usable OHLCVA columns were found.")
        print("[HINT] Expected second-level headers like: 开盘价/收盘价/最高价/最低价/成交量/成交金额")
        return

    print(f"[INFO] Matched fields: {sorted(matched_fields)}")

    # 合并同 symbol+timestamps 的不同字段
    merged = records[0]
    for r in records[1:]:
        merged = merged.merge(r, on=["symbol", "timestamps"], how="outer")

    # 只保留 Kronos 需要列顺序
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col not in merged.columns:
            merged[col] = 0.0

    merged = merged[["symbol", "timestamps", "open", "high", "low", "close", "volume", "amount"]]

    # 删除无时间数据
    merged = merged.dropna(subset=["timestamps"])

    # 基础清洗：OHLC 至少不能全空
    merged = merged.dropna(subset=["open", "high", "low", "close"], how="all")

    # 可选：缺失量额补 0
    merged["volume"] = merged["volume"].fillna(0.0)
    merged["amount"] = merged["amount"].fillna(0.0)

    merged = merged.sort_values(["symbol", "timestamps"]).reset_index(drop=True)

    output_path = Path(args.output)
    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"[OK] Converted file saved to: {output_path.resolve()}")
    print(f"Rows: {len(merged)} | Symbols: {merged['symbol'].nunique()}")
    print("Columns:", list(merged.columns))
    print("=" * 80)
    print(merged.head(args.preview).to_string(index=False))


if __name__ == "__main__":
    main()
