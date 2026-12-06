# Sub-problem A: AI-review detector (Lama), agreed plan

Summary of Lama's methodology (5 Dec 2026), agreed at the 6 Dec meeting.
Lama owns this sub-problem; edit this file as the plan changes.

## Goal

Build a detector trained on our own Beauty & Personal Care reviews, validate
it, and estimate monthly AI prevalence, Jan 2021 - Sep 2023. Then hand B a
score for every review so B can separate real AI use from AI-like style.

## Core idea

Every review written before 30 Nov 2022 is almost surely human. Take a
held-out set of those reviews and have LLMs write a matching "twin" for each
(same product, same star rating, similar length). Train a classifier to tell
the two apart. Because the twins share product, rating and length, the
detector cannot win on sentiment or length.

## Data splits

| Split | Source | Size (target) | Use |
| --- | --- | --- | --- |
| Human train pool | Pre-ChatGPT reviews (Jan 2021 - Oct 2022), full 9.08M, **excluding the 148K main sample** | 10,000 | Human side of training + LLM prompts |
| Human validation | Same pool, disjoint products | 2,000 | Threshold and calibration |
| Placebo | Pre-ChatGPT reviews in the main sample (30+ words) | ~38,000 | False-positive rate; should be near 0 |
| Target | Post-ChatGPT reviews in the main sample (30+ words) | ~16,500 | Prevalence and B's regressions |
| Gold | Jointly hand-labelled reviews | 200 + 40 known | Final check and detector comparison |

## Generating the AI side

One twin per human review, three modes:

| Mode | Prompt | Share |
| --- | --- | --- |
| Write from scratch | Product title, category, star rating, target word count | 40% |
| Rewrite | "Polish this review" + the human review | 40% |
| Expand from notes | 3-5 keywords from the human review + rating | 20% |

At least three LLM families (e.g. GPT-4o-mini, Claude Haiku, Llama 3.1 8B),
temperature 0.7-1.0; one family held out for testing. Drop refusals, texts
that mention being an AI, and texts more than 50% off the target length;
match length distributions by binning. Cost: a few US dollars on small API
models.

## Detectors compared

| Model | Role |
| --- | --- |
| Logistic regression on style features (length, MATTR, punctuation, function words, readability) | Interpretable baseline |
| Fakespot RoBERTa (off the shelf) | B's primary detector |
| HC3 RoBERTa (off the shelf) | B's robustness detector |
| Binoculars or Fast-DetectGPT (zero-shot) | Training-free check |
| **Fine-tuned RoBERTa-base / DeBERTa-v3-base on the paired set** | **Main detector** |

Calibration: isotonic regression on the human-validation set plus held-out AI.

## Evaluation (same four tests for every detector)

1. Held-out synthetic test: AUROC, F1, TPR at 1% FPR, by generation mode;
   leave-one-LLM-out.
2. Pre-ChatGPT placebo: share flagged (Fakespot 2.9%, HC3 9.4%; target ~1%);
   the monthly series must be flat before Nov 2022.
3. Robustness: accuracy by length (30-60, 60-150, 150+ words), star rating,
   verified status.
4. Hand labels: kappa and accuracy against each detector; Lama-Thamer agreement.

## Hand labelling (joint)

- Five strata x 40: both Fakespot and HC3 flag; Fakespot only; HC3 only;
  neither; A's detector only. Half pre-, half post-ChatGPT.
- 40 known items mixed in blind (20 pre-ChatGPT human, 20 generated AI) to
  measure each labeller's accuracy.
- Labels: human / unsure / AI, with a one-line reason; resolve disagreements
  together afterwards.
- Report agreement with stratum weights.
- Needs A's detector (fifth stratum), so it happens after step 4 below.

## Prevalence

1. Corrected per-review share (Rogan-Gladen):
   pi_t = (p_t - FPR) / (TPR - FPR), FPR from the placebo, TPR from the
   synthetic test.
2. Corpus-level mixture estimate (Liang et al., 2024, "Monitoring
   AI-Modified Content at Scale"): each month as a mix of the human and AI
   distributions; mixing weight by maximum likelihood.

Both with sample weights and 1,000 within-month bootstrap resamples for 95% CIs.

## What A gives B

See CLAUDE.md section 5 for file names and columns. In short: A's
calibrated score and flag for the main sample, booster and panel; a verdict
on Fakespot vs HC3; monthly prevalence with CIs; scores for pre-ChatGPT
reviews so B can rerun the placebo with A's detector.

## Steps

1. Repository access and local setup (PyTorch, Transformers). Done 6 Dec.
2. Build the 10,000-review human pool and generate the paired AI set (1-2 days).
3. Train the baseline and the fine-tuned detector; synthetic and placebo tests (2 days).
4. Score the main sample, booster and panel with all detectors (1 day).
5. Labelling sheet (240 items); both label blind (~3 hours each).
6. Prevalence with both estimators and CIs; handoff files to B (2 days).
7. A's literature table, merged into the joint 15-20 paper table.
