"""Generate AI-written twins with a local 4-bit LLM via MLX (free, on the Mac GPU).

Same design as the pilot (a02): for each human review, one twin with the same product
title, star rating and target length, in one of three modes: scratch 40%, rewrite 40%,
notes 20%. Temperature varied over {0.7, 0.85, 1.0}. Resumable: progress is saved every batch.

Usage: python a13_generate_twins_mlx.py <mlx_repo> <tag> <split> <n> <offset>
  split  = split in data/final_pools.parquet whose humans get twins
  n, offset = which humans in that split (so two models can take disjoint halves)
Output: data/ai_final_<tag>.parquet
"""
import os, random, re, sys, time
import pandas as pd
from huggingface_hub import snapshot_download
from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import make_sampler

repo, tag, split, N, OFF = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
OUT = f"data/a/ai_final_{tag}.parquet"
random.seed(sum(map(ord, tag)))

pool = pd.read_parquet("data/a/final_pools.parquet")
pool = pool[pool.split == split].iloc[OFF:OFF + N]
done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame()
todo = pool[~pool.hid.isin(set(done.human_id))] if len(done) else pool
print(f"{tag}: {len(todo)} to do ({len(done)} already done)", flush=True)

STOP = set("the a an and or but i it is was this that to of for in on my with have has be are as at so very not they them".split())
def keywords(t, k=5):
    seen = []
    for x in (x.lower() for x in re.findall(r"[A-Za-z']{4,}", t)):
        if x not in STOP and x not in seen: seen.append(x)
    return ", ".join(seen[:k])

def prompt(r, mode):
    stars, words = int(r.rating), max(30, len(r.text.split()))
    prod = r.product_title[:200]
    if mode == "scratch":
        return (f"Write an Amazon customer review for this product: {prod}. You give it {stars} out of 5 stars. "
                f"Write about {words} words. Output only the review text, no title, no star line.")
    if mode == "rewrite":
        return (f"Polish and improve this Amazon review so it reads well. Keep the same opinion and about the same "
                f"length ({words} words). Output only the improved review.\n\nReview: {r.text}")
    return (f"Write a {stars}-star Amazon review of about {words} words for {prod}, based on these notes: "
            f"{keywords(r.text)}. Output only the review text.")

local = snapshot_download(repo, local_dir=f"data/a/models/llm/{tag}")
model, tok = load(local)
recs = list(todo.itertuples())
modes = random.choices(["scratch", "rewrite", "notes"], weights=[40, 40, 20], k=len(recs))
rows, B, t0 = [], 8, time.time()
for i in range(0, len(recs), B):
    batch, bm = recs[i:i + B], modes[i:i + B]
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt(r, m)}], add_generation_prompt=True)
               for r, m in zip(batch, bm)]
    temp = random.choice([0.7, 0.85, 1.0])
    maxt = [min(500, int(len(r.text.split()) * 1.8) + 40) for r in batch]
    out = batch_generate(model, tok, prompts, max_tokens=maxt, sampler=make_sampler(temp=temp, top_p=0.95))
    for r, m, txt in zip(batch, bm, out.texts):
        rows.append(dict(human_id=r.hid, parent_asin=r.parent_asin, rating=r.rating, month=r.month, mode=m,
                         generator=tag, temperature=temp, text=txt.strip().strip('"'), human_words=len(r.text.split())))
    pd.concat([done, pd.DataFrame(rows)]).to_parquet(OUT, index=False)
    el = time.time() - t0
    print(f"{tag}: {len(rows)}/{len(recs)} in {el:.0f}s (~{el / len(rows) * (len(recs) - len(rows)) / 60:.0f} min left)", flush=True)
print("saved", OUT, flush=True)
