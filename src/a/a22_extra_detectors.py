"""Two more comparison detectors on the same 8,495 texts as Fast-DetectGPT (a17):
  1) desklib/ai-text-detector-v1.01 (DeBERTa-v3-large fine-tuned on RAID; MIT licence) -> p_desklib (higher = AI)
  2) Binoculars (Hans et al., 2024) with a small pair that fits 16 GB:
     observer Qwen2.5-1.5B (base), performer Qwen2.5-1.5B-Instruct; score = log-PPL / cross-PPL (lower = AI);
     we store bino_ai = -score so that higher = AI for every detector.
Usage: python a22_extra_detectors.py [desklib|binoculars|both]
Output: results/a22_extra_scores.parquet (one row per text of results/a17_fastdetectgpt_scores.parquet)
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, AutoConfig, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

dev = "mps" if torch.backends.mps.is_available() else "cpu"
which = sys.argv[1] if len(sys.argv) > 1 else "both"
OUT = "results/a/a22_extra_scores.parquet"
d = pd.read_parquet("results/a/a17_fastdetectgpt_scores.parquet")
out = pd.read_parquet(OUT) if os.path.exists(OUT) else d[["review_id", "set", "generator"]].copy()
texts = d.text.astype(str).tolist(); order = np.argsort([len(t) for t in texts])

if which in ("desklib", "both"):
    p = snapshot_download("desklib/ai-text-detector-v1.01")
    class Desklib(nn.Module):   # architecture as on the model card: DeBERTa encoder, mean pooling, linear head, sigmoid
        def __init__(self, cfg):
            super().__init__(); self.model = AutoModel.from_config(cfg); self.classifier = nn.Linear(cfg.hidden_size, 1)
        def forward(self, ids, mask):
            h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float(); return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(-1)
    cfg = AutoConfig.from_pretrained(p); tok = AutoTokenizer.from_pretrained(p)
    m = Desklib(cfg); missing = m.load_state_dict(load_file(p + "/model.safetensors"), strict=False); print("load:", missing, flush=True)
    m = m.to(dev).eval(); res = np.empty(len(texts)); t0 = time.time()
    for i in range(0, len(texts), 16):
        idx = order[i:i + 16]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(): res[idx] = torch.sigmoid(m(enc.input_ids, enc.attention_mask).float()).cpu().numpy()
        if i % 1600 == 0: print(f"desklib {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    out["p_desklib"] = res; out.to_parquet(OUT, index=False); del m
    if dev == "mps": torch.mps.empty_cache()

if which in ("binoculars", "both"):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"); tok.padding_side = "right"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    obs = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float16).to(dev).eval()
    per = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.float16).to(dev).eval()
    res = np.empty(len(texts)); t0 = time.time()
    for i in range(0, len(texts), 2):
        idx = order[i:i + 2]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            lo = obs(**enc).logits[:, :-1].float(); lp = per(**enc).logits[:, :-1].float()
            lab = enc.input_ids[:, 1:]; mask = enc.attention_mask[:, 1:].float()
            # log-perplexity of the text under the performer (as in the reference implementation)
            ppl = (nn.functional.cross_entropy(lp.transpose(1, 2), lab, reduction="none") * mask).sum(1) / mask.sum(1)
            # cross-perplexity: observer's next-token distribution scored against the performer's log-probabilities
            x = -(torch.softmax(lo, -1) * torch.log_softmax(lp, -1)).sum(-1); del lo, lp
            xppl = (x * mask).sum(1) / mask.sum(1)
        res[idx] = (-(ppl / xppl)).cpu().numpy()
        if i % 800 == 0:
            print(f"binoculars {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
            if dev == "mps": torch.mps.empty_cache()
    out["bino_ai"] = res; out.to_parquet(OUT, index=False)
print("A22_DONE", flush=True)
