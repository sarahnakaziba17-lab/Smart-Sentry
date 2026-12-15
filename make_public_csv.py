"""Make a share-safe copy of the tracker for a PUBLIC GitHub repo.

Run once on your computer, in the folder that holds the original CSV:
    python make_public_csv.py "dataset (1).csv"
It writes tracker_public.csv with ONLY the columns the app uses, so names of
responsible persons, work-order numbers, dates and other columns never leave your machine.
"""
import io
import sys

import pandas as pd

KEEP = ["Gap No.", "Problem", "Root Cause", "Root cause category", "Action", "Down time (Mins)"]

src = sys.argv[1] if len(sys.argv) > 1 else "dataset (1).csv"
raw = pd.read_csv(src, header=None, dtype=str)
hdr = next(i for i in range(min(len(raw), 100))
           if raw.iloc[i].astype(str).str.contains("Gap No", regex=False).any())
df = raw.iloc[hdr + 1:].copy()
df.columns = [str(c).strip() for c in raw.iloc[hdr]]
df = df.loc[:, ~pd.Index(df.columns).duplicated()]
df = df[df["Gap No."].notna() & df["Problem"].notna()]
out = df[[c for c in KEEP if c in df.columns]]
out.to_csv("tracker_public.csv", index=False)
print(f"Wrote tracker_public.csv: {len(out)} rows, columns = {list(out.columns)}")
print("Now open it and check Problem/Root Cause/Action text for personal names before you upload.")
