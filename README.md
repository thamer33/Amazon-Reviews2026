# Amazon Reviews2026

How much did generative AI enter Amazon reviews after ChatGPT (Nov 2022),
and does the platform's helpful-vote system reward or penalise it?

- **Data:** Amazon Reviews 2023 (McAuley Lab), category
  `Beauty_and_Personal_Care` (set in `src/config.py`), reviews from
  2021-01-01 to 2023-09-30, month-stratified sample of ~150K.
- **Sub-problem A (Lama):** detecting AI-written reviews and measuring
  their monthly share.
- **Sub-problem B (Thamer):** effect of AI-written reviews on helpful
  votes and ratings.

## Run order

```
pip install -r requirements.txt

# shared
python src/s01_download.py        # downloads raw files to data/raw/
python src/s02_build_sample.py    # builds data/sample.parquet

# sub-problem B
python src/b01_score_ai.py --detector fakespot --limit 2000   # quick test
python src/b01_score_ai.py --detector fakespot                # full run (resumable)
python src/b02_build_variables.py --detector fakespot
python src/b03_analysis.py                                    # regressions + figures

# sub-problem B, extra samples (H1a power, H3 panel)
python src/s03_build_extra.py                                 # data/panel.parquet, data/unverified.parquet
python src/s04_export_for_a.py                                # CSV files for Student A in exports/
python src/b01_score_ai.py --detector fakespot --dataset panel
python src/b01_score_ai.py --detector fakespot --dataset unverified
python src/b02_build_variables.py --detector fakespot --dataset panel
python src/b02_build_variables.py --detector fakespot --dataset unverified
python src/b04_extra_analysis.py                              # pooled H1a + panel H3

# robustness: second detector on the main sample
python src/b01_score_ai.py --detector hc3
python src/b05_robustness.py                                  # both detectors side by side
python src/b06_style_placebo.py                               # AI use or writing style? (placebo + style controls)
```

Scores already in `results/scores/` are skipped, so a re-run only scores
what is missing.

Every setting (category, dates, sample size, seed, minimum words) lives in
`src/config.py`. Raw and processed data stay in `data/` and are not
committed. Sample logs, detector scores (`results/scores/`) and result
tables are written to `results/` and committed, so they survive the end of
a cloud session.

Start here: `CLAUDE.md` (project story, who owns what, working rules).
Sub-problem A plan: `docs/subproblem_A_plan.md`. Sub-problem B notes: `docs/subproblem_B_steps.md`.

## Project structure

```
.
├── data/          # raw and processed data (not tracked by git)
├── docs/          # method notes
├── notebooks/     # exploration notebooks
├── src/           # pipeline scripts (s* = shared, b* = sub-problem B)
│   └── a/         # sub-problem A scripts (Lama)
├── results/       # tables, figures, sample logs (b_* = B)
│   ├── a/         # sub-problem A results
│   └── scores/    # detector scores per review
├── CLAUDE.md      # read first: story, roles, rules
├── requirements.txt
└── README.md
```
