import argparse
import csv
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview CSV/XLSX rows and columns.")
    parser.add_argument("--path", default="data.csv", help="Path to CSV/XLSX file")
    parser.add_argument("--rows", type=int, default=10, help="Number of sample rows to print")
    parser.add_argument("--sep", default=None, help="Optional separator, e.g. ',' ';' '\\t' '|'")
    parser.add_argument("--sheet", default=None, help="Excel sheet name when reading .xlsx")
    args = parser.parse_args()

    file_path = Path(args.path)
    if not file_path.exists():
        print(f"[ERROR] File not found: {file_path.resolve()}")
        return

    if file_path.stat().st_size == 0:
        print(f"[WARN] File is empty: {file_path.resolve()}")
        return

    ext = file_path.suffix.lower()
    df = None
    used_encoding = None
    used_sep = None

    if ext in [".xlsx", ".xls"]:
        try:
            xls = pd.ExcelFile(file_path)
            print(f"Detected Excel file. Available sheets: {xls.sheet_names}")
            sheet_name = args.sheet if args.sheet is not None else xls.sheet_names[0]
            if sheet_name not in xls.sheet_names:
                print(f"[ERROR] Sheet '{sheet_name}' not found.")
                return
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            used_encoding = "excel-binary"
            used_sep = f"sheet={sheet_name}"
        except Exception as e:
            print(f"[ERROR] Failed to read Excel: {e}")
            return
    else:
        encodings_to_try = ["utf-8", "utf-8-sig", "gb18030", "gbk", "cp936", "latin1"]
        seps_to_try = [args.sep] if args.sep else [",", ";", "\t", "|", None]
        last_error = None

        for enc in encodings_to_try:
            for sep in seps_to_try:
                try:
                    if sep is None:
                        df = pd.read_csv(file_path, encoding=enc, sep=None, engine="python", on_bad_lines="skip")
                    else:
                        df = pd.read_csv(file_path, encoding=enc, sep=sep, on_bad_lines="skip")
                    used_encoding = enc
                    used_sep = "auto" if sep is None else repr(sep)
                    break
                except Exception as e:
                    last_error = e
            if df is not None:
                break

        if df is None:
            print(f"[ERROR] Failed to read CSV with tried encodings: {encodings_to_try}")
            print(f"[ERROR] Tried separators: {seps_to_try}")
            print(f"Last error: {last_error}")
            print("\nFirst 8 raw lines (for diagnosis):")
            for enc in encodings_to_try:
                try:
                    with open(file_path, "r", encoding=enc, errors="replace") as f:
                        for i in range(8):
                            line = f.readline()
                            if not line:
                                break
                            print(f"L{i+1}: {line.rstrip()}")
                    break
                except Exception:
                    continue
            return

    print("=" * 80)
    print(f"File: {file_path.resolve()}")
    print(f"Encoding used: {used_encoding}")
    print(f"Separator used: {used_sep}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Columns:")
    print(list(df.columns))
    print("=" * 80)

    if df.empty:
        print("[WARN] CSV has header only, no data rows.")
        return

    print(f"Top {min(args.rows, len(df))} rows:")
    print(df.head(args.rows).to_string(index=False))


if __name__ == "__main__":
    main()
