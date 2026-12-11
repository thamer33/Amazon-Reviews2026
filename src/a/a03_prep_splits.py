"""Split the pilot sample: human training pool and held-out humans come from
pre-ChatGPT months and are removed from the placebo / target sets."""
import pandas as pd
df = pd.read_parquet("data/a/pilot_sample.parquet").reset_index(drop=True)
df["rid"] = df.index
df["period"] = (df.month >= "2022-12").map({True: "post", False: "pre"})
pre = df[df.period == "pre"]
pool = pre.sample(n=1600, random_state=7)
pool.iloc[:1200].assign(split="train_pool").to_parquet("data/a/train_pool.parquet", index=False)
pool.iloc[1200:].assign(split="heldout_pool").to_parquet("data/a/heldout_pool.parquet", index=False)
rest = df.drop(pool.index)
rest.to_parquet("data/a/eval_sample.parquet", index=False)
print(df.period.value_counts().to_dict(), "| eval sample:", len(rest), "| placebo:", (rest.period == "pre").sum())
