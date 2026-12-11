"""Generate AI-written twins of pre-ChatGPT human reviews (pilot).

For each human review in the training pool, a local open LLM writes a twin with
the same product title, star rating and target length, in one of three modes:
scratch (40%), rewrite (40%), notes (20%). Free, runs on the Mac (MPS).

Usage: python a02_generate_ai.py <hf_model_id> <tag> <n> <seed> [pool.parquet]
"""
import json, random, re, sys, time
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id, tag, N, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
random.seed(seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

pool = pd.read_parquet(sys.argv[5] if len(sys.argv) > 5 else "data/a/train_pool.parquet")
titles = pd.read_parquet("data/a/product_titles.parquet").set_index("parent_asin")["product_title"].to_dict() \
    if __import__("os").path.exists("data/a/product_titles.parquet") else {}
pool = pool.sample(n=min(N, len(pool)), random_state=seed)

STOP = set("the a an and or but i it is was this that to of for in on my with have has be are as at so very not they them".split())
def keywords(t, k=5):
    w = [x.lower() for x in re.findall(r"[A-Za-z']{4,}", t) if x.lower() not in STOP]
    seen = []
    for x in w:
        if x not in seen: seen.append(x)
    return ", ".join(seen[:k])

def prompt(r, mode):
    stars = int(r.rating); words = max(30, len(r.text.split()))
    prod = titles.get(r.parent_asin) or "a beauty / personal care product"
    if mode == "scratch":
        return (f"Write an Amazon customer review for this product: {prod}. "
                f"You give it {stars} out of 5 stars. Write about {words} words. "
                "Output only the review text, no title, no star line.")
    if mode == "rewrite":
        return (f"Polish and improve this Amazon review so it reads well. Keep the same opinion and about the same length "
                f"({words} words). Output only the improved review.\n\nReview: {r.text}")
    return (f"Write a {stars}-star Amazon review of about {words} words for {prod}, based on these notes: "
            f"{keywords(r.text)}. Output only the review text.")

tok = AutoTokenizer.from_pretrained(model_id)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(dev).eval()

modes = random.choices(["scratch", "rewrite", "notes"], weights=[40, 40, 20], k=len(pool))
rows, B, t0 = [], 16, time.time()
recs = list(pool.itertuples())
for i in range(0, len(recs), B):
    batch = recs[i:i+B]; bm = modes[i:i+B]
    msgs = [tok.apply_chat_template([{"role": "user", "content": prompt(r, m)}], tokenize=False, add_generation_prompt=True)
            for r, m in zip(batch, bm)]
    enc = tok(msgs, return_tensors="pt", padding=True).to(dev)
    maxw = max(len(r.text.split()) for r in batch)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=min(400, int(maxw * 1.8) + 40), do_sample=True,
                             temperature=random.choice([0.7, 0.85, 1.0]), top_p=0.95, pad_token_id=tok.pad_token_id)
    for r, m, o in zip(batch, bm, out):
        txt = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip('"')
        rows.append(dict(human_id=r.rid, parent_asin=r.parent_asin, rating=r.rating, month=r.month,
                         mode=m, generator=tag, text=txt, human_words=len(r.text.split())))
    print(f"{tag}: {len(rows)}/{len(recs)} in {time.time()-t0:.0f}s", flush=True)

pd.DataFrame(rows).to_parquet(f"data/a/ai_{tag}.parquet", index=False)
print("saved", f"data/a/ai_{tag}.parquet")
