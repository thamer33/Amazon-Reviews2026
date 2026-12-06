# CLAUDE.md: Amazon Reviews 2026 research project

Read this file first. It tells you what the project is, who owns what,
where things are, and the rules for working in this repository.

## 1. The project in one paragraph

Two-student course research project (Lama Dajam and Thamer Alamoudi,
supervised by a professor who reviews progress weekly). Question: after
ChatGPT's release (30 Nov 2022), how much did AI-written text enter Amazon
reviews, and how do readers respond to it? Data: Amazon Reviews 2023
(McAuley Lab), category **Beauty & Personal Care** (fixed, agreed by both),
reviews from 2021-01-01 to 2023-09-30 (9.08M reviews). The final paper is
one joint document: introduction, related work, discussion and conclusion
are joint; each student writes method, experiments and results for their
own sub-problem.

## 2. Who does what

| | Sub-problem A (Lama) | Sub-problem B (Thamer) |
| --- | --- | --- |
| Question | How accurately can AI-written reviews be detected, and how did their share change 2021-2023? | Do AI-like reviews get fewer helpful votes and higher ratings? |
| Status | Starting (method agreed, see `docs/subproblem_A_plan.md`) | First full results done (see section 4) |
| Code | `src/a/` (Lama's own folder) | `src/b*.py` |
| Results | `results/a/` and `results/scores/a_*` | `results/b_*`, `results/fig_b_*` |
| Notes | `docs/subproblem_A_plan.md` | `docs/subproblem_B_steps.md` |

**How they connect:** B found that readers give fewer helpful votes to
AI-like writing, but the effect is the same size before ChatGPT, so it
reflects style, not AI use. A's detector is meant to separate reviews that
are really AI-written from human reviews that only read that way. B then
reruns its models with A's scores.

## 3. Repository map

```
src/config.py        all shared settings (category, window, seed 42, sample sizes, file paths)
src/io_utils.py      save_table / load_table (parquet)
src/models.py        shared negative binomial helper with convergence check
src/s01_download.py  download raw review + metadata files to data/raw/   (shared)
src/s02_build_sample.py  main sample: 148,158 reviews, month-stratified  (shared)
src/s03_build_extra.py   unverified booster (56,821) + 5,000-reviewer panel (shared)
src/s04_export_for_a.py  the samples as CSV in exports/ (not committed)
src/b01..b06         Sub-problem B: scoring, variables, models, robustness, placebo
src/a/               Sub-problem A: Lama's scripts go here
results/             committed tables, figures, logs
results/scores/      detector scores per review: b_scores_<detector>[_panel|_unverified].parquet
docs/                method notes for A and B
data/                raw and processed data, NOT committed (rebuild with s01-s03)
```

Key shared identifiers: `review_id` is assigned by `s02_build_sample.py`
(main sample) and `s03_build_extra.py` (booster, panel). Because the seed is
fixed, rerunning s01 -> s02 -> s03 rebuilds exactly the same reviews with the
same `review_id`s. Always join on `review_id` within a sample.

## 4. Where Sub-problem B stands (so A can build on it)

Main sample: 54,448 reviews of 30+ words scored by two off-the-shelf detectors.

- **Prevalence (Fakespot):** AI-flagged share 2.9% before ChatGPT (false-positive
  baseline) -> 4.4% after; 6.4% in Aug 2023. HC3 flags 9.4% before and its
  series rises before ChatGPT, so it is not used for prevalence.
- **Detectors disagree:** Cohen's kappa 0.11; only 548 reviews flagged by both.
- **H1 votes:** higher AI score -> fewer helpful votes (Fakespot IRR 0.979 per
  +0.1, HC3 0.969). **Placebo:** same size before ChatGPT; interaction with
  post-ChatGPT not significant; 7 style measures do not explain it. So H1 is
  about AI-like style, not proven AI use.
- **H1a verified badge:** detectors disagree; unresolved.
- **H2 ratings:** higher AI score -> higher rating; Fakespot effect ~2.4x larger
  after ChatGPT, HC3 the same before and after; unresolved.
- **H3 same 5,000 reviewers:** AI-flagged share 2.8% -> 3.4% after ChatGPT (p = 0.018).

Tables: `results/b_placebo_table.md`, `results/b_robustness_summary.csv`,
`results/b_nb_models.csv`. Full meeting notes are in `docs/subproblem_B_steps.md`.

## 5. What Sub-problem A will deliver (agreed handoff)

Full method in `docs/subproblem_A_plan.md`. Deliverables to B:

1. `results/scores/a_scores.parquet`: columns `review_id`, `a_score`
   (calibrated 0-1), `a_flag` (0/1 at the chosen threshold), for the 54,448
   main-sample reviews of 30+ words. Same for the booster and panel:
   `a_scores_unverified.parquet`, `a_scores_panel.parquet`.
   B's scripts read `results/scores/b_scores_<detector>...`; to plug A in,
   also save a copy named `b_scores_lama.parquet` with columns
   `review_id`, `ai_score` (and `_unverified` / `_panel` versions).
2. `results/a/a_detector_comparison.csv`: every detector (A's, Fakespot, HC3,
   stylometric baseline, zero-shot) on the synthetic test, the pre-ChatGPT
   placebo, robustness slices, and the hand labels.
3. `results/a/a_monthly_prevalence.csv`: month, estimator (rogan_gladen,
   mixture), share, ci_low, ci_high.
4. The 240-item hand-labelling sheet (200 stratified + 40 known items) and
   both students' labels, in `results/a/labels/`.

## 6. Rules for working here

- **Stay in your own files.** Lama's code goes in `src/a/`, outputs in
  `results/a/` and `results/scores/a_*`. Do not edit `src/b*.py`,
  `src/s0*.py`, `src/config.py` or `src/models.py` without agreeing with
  Thamer first; if a shared change is needed, propose it in a pull request
  and say why.
- **Never change the shared sample.** Do not change the seed, window,
  category or sample sizes in `config.py`. The training data for A's detector
  must come from outside the 148K main sample (s02 output).
- **Never commit data.** `data/` and `exports/` are git-ignored. Raw text of
  the generated AI reviews may be committed only if small (< 20 MB); otherwise
  keep it in `data/a/`.
- **Branches and pull requests.** Work on a branch (`a/<topic>` for Lama,
  `b/<topic>` for Thamer), open a pull request to `main`, and describe what
  changed and what was run. Do not push directly to `main`.
- **Commit results, not caches.** Commit small result tables, figures, logs
  and score files (`results/`); not model weights, not `__pycache__`.
- **Cloud sessions lose `data/` when they end.** Rebuild with
  `python src/s01_download.py && python src/s02_build_sample.py && python src/s03_build_extra.py`
  (about an hour). Commit anything you need to keep into `results/`.
- **If a download or install fails, stop and report the exact error.** Do not
  work around network restrictions.
- **Report honestly.** If a model fails to converge or a result changes sign
  across detectors, say so; never drop a model silently.

## 7. Running code

```
pip install -r requirements.txt
python src/s01_download.py && python src/s02_build_sample.py && python src/s03_build_extra.py
```

Scripts in `src/a/` import the shared helpers like this:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from config import DATA, RESULTS, SAMPLE_FILE, PANEL_FILE, UNVERIFIED_FILE, CHATGPT_DATE, SEED
from io_utils import load_table, save_table
```

Then run them from the repository root: `python src/a/a01_build_training_set.py`.
Add any new packages A needs to `requirements.txt` in the same pull request.

## 8. Timeline

- Weekly meetings with the professor.
- A: first working detector and placebo result about one week after data
  access (6 Dec 2026); full handoff to B about two weeks after.
- Joint: 240-item hand labelling once A's detector exists (needed for the
  fifth stratum); merged literature table of 15-20 papers.
