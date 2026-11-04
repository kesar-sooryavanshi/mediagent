import json
from pathlib import Path
import pandas as pd

print("=== 1. CHECK SPLIT SUMMARY & PROCESSED DATA ===")
split_summary = Path("training/data/processed/split_summary.json")
if split_summary.exists():
    print("split_summary.json:")
    print(split_summary.read_text())
else:
    print("split_summary.json does not exist")

for split in ["train.csv", "val.csv", "test.csv"]:
    p = Path("training/data/processed") / split
    if p.exists():
        df = pd.read_csv(p)
        sub_cnt = df["subject_id"].nunique() if "subject_id" in df.columns else "No subject_id"
        print(f"{split}: rows={len(df)}, unique subjects={sub_cnt}")
        if "target" in df.columns:
            print(f"   target counts: {df['target'].value_counts().to_dict()}")
    else:
        print(f"{p} does not exist")

print("\n=== 2. CHECK TARGET SUMMARY ===")
tgt_summary = Path("training/data/processed/target_summary.json")
if tgt_summary.exists():
    print(tgt_summary.read_text())

print("\n=== 3. CHECK RAW DATA / EDSTAYS ===")
raw_p = Path("training/data/raw")
if raw_p.exists():
    for f in raw_p.glob("*.csv"):
        print(f"Raw: {f.name}, size={f.stat().st_size} bytes")

