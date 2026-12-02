"""Sub-problem B, step 1: give every review an AI-likelihood score.

Uses an off-the-shelf detector so Student B can start on day 1 without
waiting for Student A's detector. A's detector is swapped in later as a
robustness check.

Detectors (Hugging Face model ids):
  fakespot  fakespot-ai/roberta-base-ai-text-detection-v1   (primary)
            RoBERTa-base fine-tuned on 14 AI-text datasets; its training
            data reportedly includes the Amazon Reviews 2023 corpus.
  hc3       Hello-SimpleAI/chatgpt-detector-roberta          (robustness)
            RoBERTa-base fine-tuned on the HC3 corpus (Guo et al., 2023).

Only reviews with at least MIN_WORDS words are scored, because
detectors are unreliable on short text. The score is the model's
probability that the text is AI-written (0..1).

Progress is saved every --save-every reviews, so a stopped run resumes
where it left off. Scores are small (review_id + score), so they are
saved in results/scores/ and committed to git: cloud sessions lose
data/ when they end, and the sample itself can be rebuilt from the
fixed seed.

--limit N scores a random N reviews (fixed seed), not the first N, so a
test run is representative of the whole sample.

Usage:
    python src/b01_score_ai.py --detector fakespot
    python src/b01_score_ai.py --detector fakespot --limit 2000   # quick test
    python src/b01_score_ai.py --detector hc3
    python src/b01_score_ai.py --detector fakespot --dataset panel
"""

import argparse
import re

import pandas as pd

from config import DATASETS, MIN_WORDS, RESULTS, SEED, tag
from io_utils import load_table, save_table

DETECTORS = {
    "fakespot": "fakespot-ai/roberta-base-ai-text-detection-v1",
    "hc3": "Hello-SimpleAI/chatgpt-detector-roberta",
}
# Words that identify the "AI" class in a model's label names.
AI_LABEL_HINTS = ("ai", "fake", "chatgpt", "machine", "generated", "llm")


def clean(text):
    """Light normalisation: collapse whitespace, strip HTML line breaks."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def find_ai_label(id2label):
    """Return the label id whose name marks the AI class; stop if unclear."""
    hits = [i for i, name in id2label.items()
            if any(h in name.lower() for h in AI_LABEL_HINTS)]
    if len(hits) != 1:
        raise SystemExit(
            f"Cannot tell which label means 'AI-written': {id2label}. "
            "Check the model card and pass --ai-label <id>."
        )
    return int(hits[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=DETECTORS, default="fakespot")
    ap.add_argument("--dataset", choices=DATASETS, default="sample")
    ap.add_argument("--limit", type=int, default=None, help="score only N reviews")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--ai-label", type=int, default=None,
                    help="label id of the AI class, if the names are unclear")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = DETECTORS[args.detector]
    out_path = RESULTS / "scores" / f"b_scores_{args.detector}{tag(args.dataset)}.parquet"

    df = load_table(DATASETS[args.dataset])
    df["n_words"] = df["text"].str.split().str.len()
    todo = df.loc[df["n_words"] >= MIN_WORDS, ["review_id", "text"]]
    if args.limit:
        todo = todo.sample(n=min(args.limit, len(todo)), random_state=SEED)

    done = load_table(out_path) if out_path.exists() else pd.DataFrame(
        columns=["review_id", "ai_score"])
    todo = todo[~todo["review_id"].isin(done["review_id"])]
    print(f"Detector: {model_id}")
    print(f"{len(done):,} already scored, {len(todo):,} to go "
          f"(reviews with >= {MIN_WORDS} words)")
    if todo.empty:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
    ai_id = (args.ai_label if args.ai_label is not None
             else find_ai_label(model.config.id2label))
    print(f"Device: {device}. AI class = label {ai_id} "
          f"('{model.config.id2label[ai_id]}')")

    results = [done]
    buffer = []
    texts = todo["text"].map(clean).tolist()
    ids = todo["review_id"].tolist()
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start:start + args.batch_size]
        enc = tok(batch, truncation=True, max_length=512, padding=True,
                  return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)[:, ai_id]
        buffer.extend(zip(ids[start:start + len(batch)], probs.cpu().tolist()))

        if len(buffer) >= args.save_every or start + args.batch_size >= len(texts):
            results.append(pd.DataFrame(buffer, columns=["review_id", "ai_score"]))
            buffer = []
            merged = pd.concat(results, ignore_index=True)
            save_table(merged, out_path)
            results = [merged]
            print(f"  saved {len(merged):,} scores")

    print(f"Done. Scores in {out_path}")


if __name__ == "__main__":
    main()
