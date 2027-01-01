"""Convert the raw competition CSVs to Parquet. Usage: to_parquet.py RAW_DIR OUT_DIR"""
import sys, pathlib, polars as pl
raw, out = map(pathlib.Path, sys.argv[1:3])
for f in sorted(raw.glob("*.csv")):
    df = pl.scan_csv(f, infer_schema_length=200_000, null_values=["", "NA"])
    df.sink_parquet(out / f"{f.stem}.parquet")
    s = pl.scan_parquet(out / f"{f.stem}.parquet")
    print(f.stem, s.select(pl.len()).collect().item(), len(s.collect_schema()))
