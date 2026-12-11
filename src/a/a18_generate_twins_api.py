"""AI twins from commercial models (GPT and Claude) via Lama's own API keys in Project/.env.

Same design as a13 (same prompts, three modes 40/40/20, same product title, star rating and
target length). Keys are read from .env and never printed or logged.
  GPT:    smallest current "mini" model available to the key (picked from the models list), reasoning kept minimal
  Claude: claude-haiku-5-5 (temperature is fixed by the API on this model, so it is not varied)
Cost guard: estimates cost from token counts before calling; stops if the estimate exceeds $5.

Usage: python a18_generate_twins_api.py gpt|claude <n> <offset> [--estimate-only]
Output: data/ai_final_gpt.parquet / data/ai_final_claude.parquet
"""
import os, random, re, sys, time
import pandas as pd

which, N, OFF = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for line in open(".env"):
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.strip().split("=", 1); os.environ[k.strip()] = v.strip().strip('"').strip("'")

import importlib.util
spec = importlib.util.spec_from_file_location("p", "a13_generate_twins_mlx.py")
src = open("src/a/a13_generate_twins_mlx.py").read()
ns = {"re": re}; exec(src[src.index("STOP = "):src.index("local = snapshot_download")], ns)  # reuse keywords() and prompt()
prompt = ns["prompt"]

OUT = f"data/a/ai_final_{which}.parquet"
random.seed(sum(map(ord, which)))
pool = pd.read_parquet("data/a/final_pools.parquet")
pool = pool[pool.split == "twin_train"].iloc[OFF:OFF + N]
done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame()
todo = pool[~pool.hid.isin(set(done.human_id))] if len(done) else pool
recs = list(todo.itertuples())
modes = random.choices(["scratch", "rewrite", "notes"], weights=[40, 40, 20], k=len(recs))
prompts = [prompt(r, m) for r, m in zip(recs, modes)]

# rough token estimate: 1.35 tokens per word
in_tok = sum(len(p.split()) * 1.35 + 20 for p in prompts)
out_tok = sum(len(r.text.split()) * 1.35 + 20 for r in recs)

if which == "gpt":
    from openai import OpenAI
    cli = OpenAI()
    ids = sorted(m.id for m in cli.models.list())
    PRICE = {"gpt-5.4-mini": (1.0, 6.0), "gpt-5-mini": (0.25, 2.0), "gpt-4.1-mini": (0.40, 1.60), "gpt-4o-mini": (0.15, 0.60)}  # $/1M in, out (CHECK current)
    model = next((m for m in ["gpt-5.4-mini", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"] if m in ids), None)
    if model is None: sys.exit("no known mini model available to this key: " + ", ".join(i for i in ids if "mini" in i))
    pin, pout = PRICE[model]; extra_out = 2.0 if model.startswith("gpt-5") else 1.0  # allowance for reasoning tokens
else:
    import anthropic
    cli = anthropic.Anthropic(); model = "claude-haiku-5-5"; pin, pout, extra_out = 0.10, 0.50, 1.0
est = (in_tok * pin + out_tok * extra_out * pout) / 1e6
print(f"{which}: model {model}, {len(recs)} twins, est. {in_tok:,.0f} in / {out_tok * extra_out:,.0f} out tokens -> ~${est:.2f}", flush=True)
if est > 5: sys.exit("cost estimate above $5: stopped")
if "--estimate-only" in sys.argv: sys.exit(0)

def call(p):
    if which == "gpt":
        kw = dict(model=model, messages=[{"role": "user", "content": p}])
        if model.startswith("gpt-5"): kw["reasoning_effort"] = "none" if model.startswith("gpt-5.4") else "minimal"
        else: kw["temperature"] = random.choice([0.7, 0.85, 1.0])
        r = cli.chat.completions.create(**kw)
        return r.choices[0].message.content or "", kw.get("temperature"), r.usage.prompt_tokens, r.usage.completion_tokens
    r = cli.messages.create(model=model, max_tokens=1024, thinking={"type": "disabled"}, output_config={"effort": "low"},
                            messages=[{"role": "user", "content": p}])
    if r.stop_reason == "refusal": return "", None, r.usage.input_tokens, r.usage.output_tokens
    return "".join(b.text for b in r.content if b.type == "text"), None, r.usage.input_tokens, r.usage.output_tokens

rows, tin, tout, t0, errs = [], 0, 0, time.time(), 0
for i, (r, m, p) in enumerate(zip(recs, modes, prompts)):
    try:
        txt, temp, a, b = call(p)
    except Exception as e:
        errs += 1; print(f"  error on {r.hid}: {type(e).__name__}", flush=True)
        if errs >= 3 and not rows: sys.exit(f"stopped: first calls all failed ({type(e).__name__}); check the account's credits")
        continue
    tin += a; tout += b
    rows.append(dict(human_id=r.hid, parent_asin=r.parent_asin, rating=r.rating, month=r.month, mode=m, generator=which,
                     model=model, temperature=temp, text=txt.strip().strip('"'), human_words=len(r.text.split())))
    if (i + 1) % 20 == 0 or i + 1 == len(recs):
        pd.concat([done, pd.DataFrame(rows)]).to_parquet(OUT, index=False)
        print(f"{which}: {i + 1}/{len(recs)} in {time.time() - t0:.0f}s, actual tokens {tin:,} in / {tout:,} out, "
              f"actual cost ~${(tin * pin + tout * pout) / 1e6:.3f}", flush=True)
print("saved", OUT, flush=True)
