"""Fresh pre-ChatGPT human pools for the final Sub-problem A detector.

Streams the local raw Beauty & Personal Care file, keeps reviews of 30+ words posted
1 Jan 2021 - 31 Oct 2022 (human by construction), excludes every review in the shared
sample and in the pilot pools, draws a reservoir sample (seed 2026), then splits by
PRODUCT (no product in two splits):
  twin_train  2,000  humans that get AI twins from the two training families (1,000 each)
  twin_test     300  humans that get AI twins from the held-out family
  test_human  1,000  extra human negatives for the held-out test (FPR resolution)
  calib_human 3,000  human validation set for isotonic calibration and the 1% FPR threshold
Product titles come from the local metadata file. Output: data/final_pools.parquet
"""
import gzip, json, random
from datetime import datetime, timezone
import pandas as pd, numpy as np

SEED = 2026; random.seed(SEED)
RAW = "data/raw/Beauty_and_Personal_Care.jsonl.gz"; META = "data/raw/meta_Beauty_and_Personal_Care.jsonl.gz"
SIZES = dict(twin_train=2000, twin_test=300, test_human=1000, calib_human=3000)
K = 9000
lo, hi = datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000, datetime(2022, 11, 1, tzinfo=timezone.utc).timestamp() * 1000

s = pd.read_parquet("data/sample.parquet", columns=["user_id", "timestamp"])
excl = set(s.user_id + "|" + s.timestamp.astype(str))
for f in ["train_pool", "heldout_pool"]:
    p = pd.read_parquet(f"data/a/{f}.parquet"); excl |= set(p.user_id + "|" + p.timestamp.astype(str))
print("excluded keys:", len(excl), flush=True)

res, seen, n = [], 0, 0
with gzip.open(RAW, "rt") as fh:
    for line in fh:
        n += 1
        if n % 3_000_000 == 0: print(f"{n:,} lines, {seen:,} eligible", flush=True)
        d = json.loads(line)
        if not (lo <= d["timestamp"] < hi): continue
        t = (d.get("text") or "").replace("<br />", " ").strip()
        if len(t.split()) < 30 or f"{d['user_id']}|{d['timestamp']}" in excl: continue
        seen += 1
        rec = (d["user_id"], d["timestamp"], d["parent_asin"], d["rating"], t, d["verified_purchase"], d["helpful_vote"])
        if len(res) < K: res.append(rec)
        else:
            j = random.randrange(seen)
            if j < K: res[j] = rec
df = pd.DataFrame(res, columns=["user_id", "timestamp", "parent_asin", "rating", "text", "verified_purchase", "helpful_vote"])
df = df.drop_duplicates("text")
df["month"] = pd.to_datetime(df.timestamp, unit="ms").dt.strftime("%Y-%m")
print(f"{n:,} lines read; {seen:,} eligible; sampled {len(df)}", flush=True)

need = set(df.parent_asin); titles = {}
with gzip.open(META, "rt") as fh:
    for line in fh:
        d = json.loads(line)
        if d.get("parent_asin") in need: titles[d["parent_asin"]] = d.get("title") or ""
df["product_title"] = df.parent_asin.map(titles).fillna("")
df = df[df.product_title.str.len() > 0]

# split by product
prods = df.parent_asin.unique(); rng = np.random.default_rng(SEED); rng.shuffle(prods)
df["split"] = ""
order = list(SIZES); cur = {k: 0 for k in order}; g = df.groupby("parent_asin").indices
for pa in prods:
    idx = g[pa]
    for k in order:
        if cur[k] < SIZES[k]:
            df.iloc[idx, df.columns.get_loc("split")] = k; cur[k] += len(idx); break
df = df[df.split != ""]
df = pd.concat([df[df.split == k].head(SIZES[k]) for k in order]).reset_index(drop=True)
df["hid"] = ["H%05d" % i for i in range(len(df))]
df.to_parquet("data/a/final_pools.parquet", index=False)
print(df.split.value_counts().to_dict(), "products:", df.parent_asin.nunique())
