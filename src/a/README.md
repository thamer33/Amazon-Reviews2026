# Sub-problem A: detector, validation and prevalence (Lama)

Scripts are run from the repository root, e.g. `python src/a/a14_train_final.py`.
They read the shared main sample from `data/sample.parquet` (built by `src/s02_build_sample.py`,
seed 42, unchanged) and Thamer's Fakespot/HC3 scores from `results/scores/b_scores_*.parquet`.
A's own intermediate data (human pools, AI twins, models) lives in `data/a/` (git-ignored);
outputs go to `results/a/`. The full set of numbers, with the script behind each, is in
`results/a/results_summary.md`.

## Final pipeline (the one reported in the paper)

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `a12_build_human_pools.py` | Streams the raw review file; draws 6,300 pre-ChatGPT reviews (Jan 2021 - Oct 2022, 30+ words) **outside the 148K main sample**, split by product: 2,000 twin humans, 1,300 test humans, 3,000 calibration humans | `data/a/final_pools.parquet` |
| 2a | `a13_generate_twins_mlx.py <repo> <tag> twin_train <n> <offset>` | AI twins from local open models (Apple-silicon MLX, 4-bit): Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct | `data/a/ai_final_<tag>.parquet` |
| 2b | `a18_generate_twins_api.py gpt\|claude <n> <offset>` | AI twins from GPT-5.4-mini and Claude Haiku 5.5 via API; estimates cost first and stops above US$5 | `data/a/ai_final_{gpt,claude}.parquet` |
| 3 | `a14_train_final.py` | Quality filters; rating x length matching; fine-tunes RoBERTa-base (2 epochs); isotonic calibration; threshold at 1% FPR on calibration humans; per-family evaluation of ours, Fakespot, HC3, stylometric LR; leave-one-family-out (Qwen, Llama, GPT, Claude) | `results/a/a14_*` |
| 4 | `a15_score_final.py` | Scores the 54,448 main-sample reviews (30+ words) and the 2026 snapshot | `results/a/a15_*` |
| 5 | `a16_prevalence_robustness.py 1000` | Rogan-Gladen corrected monthly share with 1,000 bootstrap resamples; Liang et al. mixture estimate; robustness FPR by length/rating/verified; drivers (RQ-A3) | `results/a/a16_*` |
| 6 | `a17_fast_detectgpt.py` | Zero-shot Fast-DetectGPT (Qwen2.5-1.5B) on a 5,000-review subsample + all twins | `results/a/a17_fastdetectgpt.json` |
| 7 | `a22_extra_detectors.py` + `a23_eval_extra.py` | Two more comparison detectors on the same texts: desklib DeBERTa-v3 (MIT) and Binoculars (Qwen2.5-1.5B base/instruct pair) | `results/a/a23_*` |
| 8 | `a19_training_curves.py` | Train/validation loss and AUROC every quarter epoch (3 epochs) | `results/a/a19_training_curves.csv` |
| 9 | `a20_eda_twins.py`, `a21_paper_figures.py` | Exploratory analysis of the twin data; paper figures | `paper/figures/*.pdf` |
| 9b | `a25_score_labelled.py`, `a26_hand_labels.py` | Blind hand labels: agreement, human AI-share by block, detectors vs labels (population-weighted, bootstrap CIs) | `results/a/a26_*`, `results/a/labels/` |
| 10 | `a24_handoff.py` | Agreed handoff files for B | `results/scores/a_scores.parquet`, `results/scores/b_scores_lama.parquet`, `results/a/a_detector_comparison.csv`, `results/a/a_monthly_prevalence.csv` |

Pilot scripts kept for the record: `a01`-`a06` (first pilot with small open models: Qwen2.5-1.5B,
SmolLM2-1.7B, TinyLlama-1.1B; their twins are also used in final training), `a08` (Steam pilot),
`a09`-`a10` (parse and score the hand-saved 2026 snapshot; the raw pages are not committed).
Hand labels: `a11_build_labelling_200.py` builds the blind 200-review set (sheets and answer key in
`data/a/labelling/`, not committed; `a07` is the earlier 240-item version). After both labellers
finished, `a25_score_labelled.py` scores the 200 reviews with DeBERTa, Binoculars and Fast-DetectGPT and
`a26_hand_labels.py` merges the sheets, computes agreement and compares every detector with the labels
(`results/a/a26_*`, ids and labels without text in `results/a/labels/`).

## Models used

- Twin generators: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (mlx-community 4-bit), GPT-5.4-mini
  (OpenAI API, reasoning effort none), Claude Haiku 5.5 (Anthropic API, thinking off, low effort);
  pilot: Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, TinyLlama-1.1B-Chat.
- Detector: `FacebookAI/roberta-base`, fine-tuned. Comparisons: Fakespot and HC3 (Thamer's scores),
  stylometric logistic regression, Fast-DetectGPT and Binoculars (Qwen2.5-1.5B), `desklib/ai-text-detector-v1.01`.
- Prompts: `prompt()` in `a13_generate_twins_mlx.py` (three modes: scratch 40%, rewrite 40%, notes 20%);
  verbatim in the paper's appendix.

## Setup

`pip install -r requirements.txt` (adds scikit-learn, safetensors, huggingface_hub, openai, anthropic,
and mlx-lm on Apple silicon). API keys are needed only for `a18`: put `OPENAI_API_KEY=...` and
`ANTHROPIC_API_KEY=...` in a local `.env` file at the repository root. `.env` is git-ignored; never commit it.
Total API cost of the final run: about US$0.13.
