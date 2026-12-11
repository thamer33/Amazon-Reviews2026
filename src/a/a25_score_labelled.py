"""Score the 200 hand-labelled reviews with the three detectors that were run only on a subsample
(desklib DeBERTa, Binoculars, Fast-DetectGPT), using exactly the settings of a17/a22 on the original text.
Input: labelling/ANSWER_KEY_do_not_open_until_both_done.xlsx (opened only after both labellers finished).
Output: results/a25_labelled_scores.parquet (item_id, review_id, p_desklib, bino_ai, fdg)
"""
import numpy as np, pandas as pd, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel, AutoConfig, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

dev = "mps" if torch.backends.mps.is_available() else "cpu"
k = pd.read_excel("data/a/labelling/ANSWER_KEY_do_not_open_until_both_done.xlsx", "key", dtype={"review_id": str})
texts = k.original_text.astype(str).tolist(); order = np.argsort([len(t) for t in texts])
out = k[["item_id", "review_id"]].copy()

p = snapshot_download("desklib/ai-text-detector-v1.01")
class Desklib(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.model = AutoModel.from_config(cfg); self.classifier = nn.Linear(cfg.hidden_size, 1)
    def forward(self, ids, mask):
        h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float(); return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).squeeze(-1)
cfg = AutoConfig.from_pretrained(p); tk = AutoTokenizer.from_pretrained(p)
m = Desklib(cfg); m.load_state_dict(load_file(p + "/model.safetensors"), strict=False); m = m.to(dev).eval()
res = np.empty(len(texts))
for i in range(0, len(texts), 16):
    idx = order[i:i + 16]
    enc = tk([texts[j] for j in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
    with torch.no_grad(): res[idx] = torch.sigmoid(m(enc.input_ids, enc.attention_mask).float()).cpu().numpy()
out["p_desklib"] = res; del m
if dev == "mps": torch.mps.empty_cache()

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct"); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
obs = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float16).to(dev).eval()
per = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.float16).to(dev).eval()
bino = np.empty(len(texts)); fdg = np.empty(len(texts))
for i in range(0, len(texts), 2):
    idx = order[i:i + 2]
    enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
    with torch.no_grad():
        lo = obs(**enc).logits[:, :-1].float(); lp = per(**enc).logits[:, :-1].float()
        lab = enc.input_ids[:, 1:]; mask = enc.attention_mask[:, 1:].float()
        ppl = (nn.functional.cross_entropy(lp.transpose(1, 2), lab, reduction="none") * mask).sum(1) / mask.sum(1)
        x = -(torch.softmax(lo, -1) * torch.log_softmax(lp, -1)).sum(-1); del lo
        bino[idx] = (-(ppl / ((x * mask).sum(1) / mask.sum(1)))).cpu().numpy()
        # Fast-DetectGPT (analytic), scoring model = performer (Qwen2.5-1.5B-Instruct), as in a17
        lq = torch.log_softmax(lp, -1); del lp
        ll = lq.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        pq = lq.exp(); mu = (pq * lq).sum(-1); e2 = (pq * lq * lq).sum(-1); del pq, lq
        var = e2 - mu.pow(2)
        fdg[idx] = (((ll - mu) * mask).sum(1) / ((var * mask).sum(1).clamp_min(1e-6)).sqrt()).cpu().numpy()
out["bino_ai"] = bino; out["fdg"] = fdg
out.to_parquet("results/a/a25_labelled_scores.parquet", index=False); print(out.describe()); print("A25_DONE")
