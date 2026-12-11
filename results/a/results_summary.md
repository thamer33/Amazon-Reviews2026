# Sub-problem A: results summary (final run, 11 Dec 2026)

Every number below gives the script and the output file it comes from. Paths are relative to `Project/`.
The `labelling/` folder (the blind hand labels) was not opened or used anywhere.

## 1. Data and AI twins

| Item | Value | Source |
|---|---|---|
| New human pool (pre-ChatGPT, Jan 2021–Oct 2022, 30+ words, outside the shared sample), split by product | 6,300 = 2,000 twin humans + 1,300 test humans + 3,000 calibration humans | `a12_build_human_pools.py` → `data/final_pools.parquet` |
| Qwen2.5-7B-Instruct, 4-bit MLX (local) | 400 generated, 380 kept; about 2.4 s per review (16 min) | `a13_generate_twins_mlx.py` → `data/ai_final_qwen7b.parquet`, `results/logs/a13_qwen7b.log` |
| Llama-3.1-8B-Instruct, 4-bit MLX (local) | 400 generated, 398 kept; about 3.9 s per review (26 min) | `a13_generate_twins_mlx.py` → `data/ai_final_llama8b.parquet` |
| GPT-5.4-mini (OpenAI API) | 195 of 200 calls succeeded, 194 kept; cost $0.114 | `a18_generate_twins_api.py` → `data/ai_final_gpt.parquet`, `results/logs/a18_gpt.log` |
| Claude Haiku 5.5 (Anthropic API) | 200 generated, 200 kept; cost $0.015 | `a18_generate_twins_api.py` → `data/ai_final_claude.parquet`, `results/logs/a18_claude.log` |
| Pilot twins (also used in training) | Qwen2.5-1.5B 600/535, SmolLM2 600/504, TinyLlama 300/67 | `a14_train_final.py` (the generation_quality field) |
| Total API cost | about $0.13 | logs above |
| Handoff for B (agreed format) | `results/scores/a_scores.parquet` (review_id, a_score, a_flag; 684 flagged) and `b_scores_lama.parquet` (review_id, ai_score) | `a24_handoff.py` |
| Training set after matching on rating × 5 length bands | 3,864 reviews (1,932 human, 1,932 AI). Star mix is the same on both sides: 14.0 / 7.5 / 9.6 / 12.6 / 56.3% | `a14_train_final.py`, `results/a20_rating_mix.csv` |

## 2. Exploratory analysis of the twins

Medians for humans vs the four main families (`a20_eda_twins.py` → `results/a20_eda_features.csv`, figures `paper/figures/fig_eda_features.pdf` and `fig_logodds.pdf`):

| Measure | Human | AI (Qwen-7B / Llama / GPT / Claude) |
|---|---|---|
| Words | 52 | 42 / 50 / 52 / 49.5 |
| Lexical diversity (MATTR) | 0.81 | 0.87 / 0.87 / 0.85 / 0.86 |
| Punctuation marks per 100 words | 13.0 | 18.0 / 19.6 / 14.1 / 17.9 |
| First-person words per 100 words | 6.3 | 4.0 / 5.7 / 5.1 / 5.4 |
| Flesch reading ease (higher is easier) | 80 | 66 / 57 / 72 / 73 |

Phrases that mark AI twins, as the share of AI vs human reviews containing them (`results/a20_logodds.csv`):
- "highly recommend": 24% vs 3%
- "perfect for": 15% vs 2%
- "for anyone": 10% vs 1%
- "absolutely": 13% vs 3%

Phrases that mark human reviews: "I have" (4% vs 20%), "so", "very", "it is", "because", "don't".

Why twins were dropped (`results/a20_drop_reasons.csv`):
- Qwen-7B: 20 too short
- SmolLM2: 42 "here is…" preambles and 46 too short
- TinyLlama: 220 too long

## 3. Detector evaluation (`a14_train_final.py` → `results/a14_detector_eval.json`, `results/a14_by_family.csv`)

Calibration:
- Model: RoBERTa-base, 2 epochs, isotonic calibration.
- The threshold is the 99th percentile of the 3,000 calibration humans, so their false-positive rate is 1.00%.
- On the 1,300 separate test humans the false-positive rate is 1.46%.
- At the 0.5 cut-off the false-positive rate on test humans would be 9.6%.
- 91.4% of calibration twins are caught.

Leave-one-family-out (retrained without the family, then tested on all of its twins against the 1,300 test humans). TPR is the share caught at the threshold:

| Family held out | n twins | AUROC | TPR at 1% FPR | Scratch | Rewrite | Notes |
|---|---|---|---|---|---|---|
| Qwen (7B + pilot 1.5B) | 915 | 0.996 | 92.3% | 95.3% | 91.4% | 89.1% |
| Llama | 398 | 0.999 | 98.2% | 98.8% | 100% | 93.8% |
| GPT | 194 | 0.950 | 57.7% | 91.9% | **13.4%** | 86.8% |
| Claude | 200 | 0.997 | 95.0% | 98.8% | 89.0% | 100% |
| **Mean over families** | | | **85.8%** | | | |

The same twins at each comparison detector's own 1% false-positive threshold (`results/a14_by_family.csv`, `fig_lofo.pdf`). Values are TPR, with AUROC in brackets:

| Family | Fakespot | HC3 | Stylometric LR (unseen twins only) |
|---|---|---|---|
| Qwen | 66.6% (0.960) | 4.8% (0.803) | 41.3% (0.951) |
| Llama | 75.1% (0.975) | 1.5% (0.812) | 64.9% (0.981) |
| GPT | 20.1% (0.888) | 9.8% (0.856) | 32.8% (0.884) |
| Claude | 39.5% (0.931) | 6.0% (0.847) | 26.2% (0.940) |

In-family test of the final detector (15% of products held out). TPR at threshold:
- Qwen 94% (n=54)
- Llama 100% (n=44)
- Claude 96% (n=26)
- GPT 60% (n=30); its rewrites are all missed.

## 4. Rescoring (`a15_score_final.py`)

- Shared sample: 54,448 reviews of 30+ words. 24 of them overlap the pilot pools and are excluded from prevalence. Output: `results/a15_scores_shared.parquet`; the hand-off for Sub-problem B is `results/a15_handoff_for_B.csv`.
- 2026 snapshot: 142 of 400 flagged (35.5%) → `results/a15_scores_snapshot.xlsx`. This set was not sampled like the shared sample, so the figure is descriptive only.

## 5. Prevalence (`a16_prevalence_robustness.py`, 1,000 bootstrap resamples, sample-weighted)

Method: Rogan-Gladen correction, π = (p − FPR) / (TPR − FPR).
- FPR is the weighted flag rate on pre-ChatGPT shared-sample reviews (the placebo).
- TPR is the mean over families of unseen-family sensitivity.
- The bootstrap resamples the months, the placebo reviews and the twins.

| Detector | Placebo FPR | TPR used | Post-ChatGPT flag rate | Corrected post-ChatGPT AI share (95% CI) |
|---|---|---|---|---|
| **Ours** | 0.97% | 85.8% | 1.70% | **0.86% (0.57–1.11%)** |
| Fakespot @ 0.5 | 2.86% | 64.1% | 4.12% | 2.07% (1.44–2.70%) |
| Fakespot @ own 1% FPR | 0.73% | 50.5% | 1.61% | 1.77% (1.32–2.23%) |
| HC3 @ 0.5 | 9.44% | 30.8% | 11.5% | 9.7% (6.5–13.3%); monthly 0–19%, not usable |
| HC3 @ own 1% FPR | 1.57% | 5.4% | 2.25% | 17.9% (9.7–31.8%); TPR too low, not usable |

Month by month for our detector (`results/a16_monthly_corrected.csv`):
- 2021–Jan 2023: corrected share about 0–0.4%; every CI includes 0.
- Feb–Apr 2023: 1.1–1.3%.
- Jul–Sep 2023: **1.9–2.1%** (CIs about 1.0–3.2%).

Liang et al. mixture estimate (word-occurrence model, independent of any threshold) (`results/a16_monthly_mixture.csv`, `results/a16_summary.json`):
- α is 1.4% before ChatGPT (the model's baseline) and 2.5% after, a rise of +1.1 points.
- The monthly peak is 4.4% in August 2023.

Figures: `paper/figures/fig_prevalence.pdf` (made by `a21_paper_figures.py`) and `results/a16_prevalence.png`.

## 6. Robustness: false-positive rate on pre-ChatGPT shared-sample reviews (`results/a16_robustness_fpr.csv`)

| Group | Ours | Fakespot @ 0.5 | HC3 @ 0.5 |
|---|---|---|---|
| 30–60 words | 1.13% | 2.37% | 10.8% |
| 61–150 words | 0.78% | 3.67% | 7.4% |
| 150+ words | 0.23% | 3.51% | 6.1% |
| 1★ / 3★ / 5★ | 0.68 / 0.54 / 1.20% | 2.2 / 2.2 / 3.2% | 6.1 / 9.2 / 10.2% |
| Verified / unverified | 0.85 / 1.63% | 2.5 / 4.6% | 8.3 / 15.6% |
| Correlation of the flag with rating / log length (pre-ChatGPT) | 0.02 / −0.03 | 0.02 / 0.03 | 0.05 / −0.08 |

Cohen's kappa between flags: ours vs Fakespot@0.5 = 0.23, ours vs HC3@0.5 = 0.06, Fakespot vs HC3 = 0.11, so the detectors largely flag different reviews (`results/a16_summary.json`).

What drives the rise (RQ-A3): our detector's corrected post-ChatGPT share by group (`results/a16_drivers_A.csv`), each corrected against its own group's placebo FPR:

| Comparison | Corrected share |
|---|---|
| Unverified vs verified | 1.09% vs 0.62% |
| 150+ words / 61–150 words / 30–60 words | 2.64% / 1.31% / 0.39% |
| 4★ and 5★ vs 2★ and 3★ | 0.9% vs 0.35–0.38% |
| Returning reviewers (a 30+ word review before 30 Nov 2022) vs new | 1.10% vs 0.67% |

## 7. Zero-shot detector (`a17_fast_detectgpt.py` → `results/a17_fastdetectgpt.json`, `results/a17_fastdetectgpt_scores.parquet`)

Setup:
- Method: analytic Fast-DetectGPT, with Qwen2.5-1.5B-Instruct as the scoring model and up to 256 tokens per text.
- Threshold: the 99th percentile on 1,000 calibration humans. That gives a 1.62% false-positive rate on the 1,300 test humans.
- The twins scored are all generated twins, before the quality filter.

| Generator | n | AUROC | TPR at threshold | Scratch / rewrite / notes |
|---|---|---|---|---|
| Qwen-7B | 400 | 0.670 | 7.0% | 11.8 / 2.5 / 7.1% |
| Llama-8B | 400 | 0.684 | 7.0% | 11.6 / 1.9 / 7.5% |
| GPT-5.4-mini | 195 | 0.719 | 2.1% | 0 / 4.8 / 0% |
| Claude Haiku 5.5 | 200 | 0.690 | 4.0% | 7.2 / 1.2 / 2.9% |

On the 5,000-review shared-sample subsample (2,500 pre-ChatGPT and 2,500 post-ChatGPT, weighted):
- It flags 1.38% of pre-ChatGPT reviews and 1.19% of post-ChatGPT reviews, so it shows **no rise** after ChatGPT.
- Its correlation with rating on pre-ChatGPT reviews is 0.05.

Conclusion: a zero-shot detector does not work on review-length text, which justifies the supervised, twin-trained detector.

## 7b. Two more comparison detectors (`a22_extra_detectors.py`, `a23_eval_extra.py` → `results/a23_extra_by_family.csv`, `a23_extra_summary.json`, `a23_extra_robustness.csv`)

Scored on the same 8,495 texts as Fast-DetectGPT. Each detector's 1% threshold is set on 1,000 calibration humans.

**DeBERTa** (`desklib/ai-text-detector-v1.01`, DeBERTa-v3-large fine-tuned on RAID, MIT licence):

| Family | AUROC | TPR at own 1% FPR | TPR at 0.5 cut-off | Rewrite recall at 1% |
|---|---|---|---|---|
| Qwen | 0.904 | 28.2% | 86.5% | 17.2% |
| Llama | 0.954 | 54.0% | 94.8% | 48.7% |
| GPT | 0.816 | 18.5% | 68.7% | 3.6% |
| Claude | 0.903 | 22.5% | 88.0% | 12.2% |

- Test-human false-positive rate: 0.8% at its 1% threshold, but **23.7% at the 0.5 cut-off**.
- On the subsample, the placebo false-positive rate is 0.61% and the post-ChatGPT flag rate 1.17%. Corrected share: 1.8%, but sensitivity is only 31%, so the estimate is very uncertain.
- **Length bias:** on pre-ChatGPT reviews its score correlates **−0.34** with log length (ours −0.03) and 0.14 with rating.

**Binoculars** (observer Qwen2.5-1.5B, performer Qwen2.5-1.5B-Instruct; up to 256 tokens):

| Family | AUROC | TPR at own 1% FPR | TPR at the published low-FPR cut-off (0.8536) |
|---|---|---|---|
| Qwen | 0.673 | 9.5% | 12.5% |
| Llama | 0.682 | 5.8% | 10.0% |
| GPT | 0.729 | 4.1% | 8.2% |
| Claude | 0.708 | 4.5% | 7.5% |

- On the subsample it flags 1.67% of pre-ChatGPT reviews and 1.21% after, so it sees **no rise**, like Fast-DetectGPT.
- Correlation with rating 0.04 and with log length 0.07.
- Its published cut-off was calibrated for Falcon-7B. With our small Qwen pair it gives a 3.5% false-positive rate on test humans.

**Ours on the same subsample:** placebo false-positive rate 1.00%, post-ChatGPT flag rate 1.60%.

## 8. Training curves (`a19_training_curves.py` → `results/a19_training_curves.csv`; figure `paper/figures/fig_training_curves.pdf` from `a21_paper_figures.py`)

Setup: same data and settings as the final detector, run for 3 epochs and evaluated every quarter epoch. The validation set is the calibration twins plus rating- and length-matched calibration humans (n = 374, 187 per class).

- **Validation AUROC:** 0.47 before training and 0.994 after a quarter epoch. It then stays at 0.995–0.997.
- **Validation loss:** lowest at epoch 1.25 (0.084). It is 0.110 at epoch 2 and rises to 0.22 at epoch 3, while training loss keeps falling (0.068 at epoch 2, 0.030 at epoch 3). The third epoch starts to overfit, so 2 epochs is the right choice.

## Caveats

- **The detector misses GPT rewrites.** A GPT-5.4-mini rewrite of a real review is detected only 13% of the time when GPT is held out of training. The final detector does include GPT twins, but in-family GPT rewrites are still missed. The estimates are therefore best read as a lower bound for "AI-polished" reviews, and a closer estimate for reviews written mostly by AI.
- **Test humans show a slightly higher false-positive rate.** The 1,300 test humans give 1.46% vs 1.00% on the calibration humans. The prevalence correction uses the shared-sample placebo rate (0.97%), not either of these.
- **Some estimates rest on few twins.** The GPT and Claude in-family test sets are small (26–30 twins), so treat those rates as rough.
- **Pilot data was reused in training.** The 24 shared-sample reviews that are also in the pilot pools are excluded from prevalence.

## 9. Blind hand labels (`a25_score_labelled.py`, `a26_hand_labels.py` → `results/a26_*.csv`)

The 200 reviews were labelled independently by Lama and Thamer. The answer key was opened only after both finished. These results use the two independent labels. The 97 disagreements are listed in `labelling/labelling_merged.xlsx` (sheet "Disagreements") for joint resolution; that file is not committed because it contains review text.

**Agreement**

- Raw agreement 51.5%.
- Cohen's κ: 0.11 with 3 classes, 0.09 for AI vs not-AI, 0.20 on the 115 items with no "unsure".
- By block (κ for AI vs not-AI):
  - pre-ChatGPT: 0.00 (Lama marked none as AI)
  - post-ChatGPT: −0.15
  - 2026: 0.32
- Flagged items: raw agreement 42%. Unflagged items: 61%.
- Label counts: Lama 10 AI, 72 unsure, 118 human. Thamer 40 AI, 23 unsure, 137 human. Both marked AI on 4 items, all from 2026.

**Share labelled AI by block** (population-weighted to undo the 50/50 flagged oversampling; 1,000 stratified bootstrap resamples)

| Block | Lama | Thamer | Either | Both |
|---|---|---|---|---|
| Pre-ChatGPT (all human) | 0% | 13.1% (5.9–21.2) | 13.1% | 0% |
| Post-ChatGPT 2022–23 | 4.9% | 7.6% | 12.6% (4.5–22.5) | 0% |
| 2026 snapshot | 9.7% | 42.3% | 44.3% (38.1–51.7) | 7.7% |

Pre-ChatGPT "AI" labels are human false alarms on AI-like style. The post-ChatGPT block is no higher than pre. The 2026 snapshot stands apart.

**Detectors vs the human AI-score** (mean of the two labels: human 0, unsure 0.5, AI 1; weighted)

| Detector | Spearman, all | Pre | Post | 2026 | AUROC vs "either AI" |
|---|---|---|---|---|---|
| Ours | **0.62** (0.55–0.70) | 0.20 | **0.38** | **0.75** | 0.79 (0.73–0.87) |
| Fakespot | 0.46 (0.36–0.56) | 0.16 | 0.09 | 0.68 | 0.78 |
| HC3 | 0.44 (0.30–0.56) | **0.25** | 0.27 | 0.59 | 0.80 |
| DeBERTa | 0.44 (0.32–0.56) | 0.21 | −0.10 | **0.75** | 0.79 |
| Binoculars | 0.26 (0.11–0.39) | 0.06 | 0.19 | 0.36 | 0.71 |
| Fast-DetectGPT | 0.25 (0.10–0.39) | 0.09 | 0.21 | 0.36 | 0.70 |

On the 89 items both labellers marked human, the share flagged at each detector's 1%-FPR threshold is:

| Detector | Flagged |
|---|---|
| Ours | 14% |
| DeBERTa | 11% |
| Fakespot | 9% |
| Fast-DetectGPT | 3% |
| Binoculars | 2% |
| HC3 | <1% |

These flags are mostly 2026 reviews. Only 4 items were marked AI by both labellers, so consensus sensitivity cannot be estimated.

**What drives the human AI-labels** (weighted Spearman with the human score)

| Feature | Spearman |
|---|---|
| Commas | +0.31 |
| Rating | +0.29 |
| Log length | +0.27 |
| Flesch readability | −0.26 |
| First-person words | −0.25 |

MATTR, sentence length, punctuation and exclamation marks are all n.s.

**Most common reasons**

- **For "AI":** Thamer gave "formal writing" (20), "list of adjectives" (10) and "exaggeration" (5). Lama gave "too much info" (4) and "lists" (3).
- **For "human":** personal experience, everyday or casual wording, negative points, slang, and typos or spelling errors.

**Caveats**

- 2026 reviews are about twice as long (median 98 vs 50–52 words), which labellers could notice.
- Pooled correlations partly reflect differences between blocks.
