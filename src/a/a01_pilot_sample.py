"""Pilot sample for Sub-problem A.

Streams the official McAuley Lab Beauty & Personal Care review file (no full
download kept on disk) and draws a month-stratified reservoir sample of reviews
with 30+ words, Jan 2021 - Sep 2023. Mirrors Thamer's s02 design at a smaller
scale until his shared sample file is available.
"""
import gzip, json, random, sys, urllib.request
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd

URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
       "review_categories/Beauty_and_Personal_Care.jsonl.gz")
PER_MONTH = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
OUT = "data/a/pilot_sample.parquet"
random.seed(42)

res = defaultdict(list)   # month -> reservoir
seen = defaultdict(int)
n = 0
with gzip.GzipFile(fileobj=sys.stdin.buffer) as gz:  # fed by: curl -s URL | python a01_pilot_sample.py
    for line in gz:
        n += 1
        if n % 2_000_000 == 0:
            print(f"{n:,} lines read", flush=True)
        d = json.loads(line)
        dt = datetime.fromtimestamp(d["timestamp"] / 1000, tz=timezone.utc)
        if not (datetime(2021, 1, 1, tzinfo=timezone.utc) <= dt < datetime(2023, 10, 1, tzinfo=timezone.utc)):
            continue
        text = (d.get("text") or "").strip()
        if len(text.split()) < 30:
            continue
        m = dt.strftime("%Y-%m")
        seen[m] += 1
        rec = dict(month=m, timestamp=d["timestamp"], rating=d["rating"], title=d.get("title", ""),
                   text=text, asin=d["asin"], parent_asin=d["parent_asin"], user_id=d["user_id"],
                   helpful_vote=d["helpful_vote"], verified_purchase=d["verified_purchase"],
                   n_images=len(d.get("images") or []))
        if len(res[m]) < PER_MONTH:
            res[m].append(rec)
        else:
            j = random.randrange(seen[m])
            if j < PER_MONTH:
                res[m][j] = rec

rows = [r for m in sorted(res) for r in res[m]]
df = pd.DataFrame(rows)
pop = pd.Series(seen, name="month_pop_30w")
df = df.merge(pop, left_on="month", right_index=True)
df["weight"] = df["month_pop_30w"] / df.groupby("month")["month"].transform("size")
df.to_parquet(OUT, index=False)
print(f"done: {n:,} lines; kept {len(df):,} reviews across {df.month.nunique()} months -> {OUT}")
pop.sort_index().to_csv("data/a/month_population_30w.csv")
