# AI-written reviews in the wild: Amazon Reviews 2023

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
```

Every setting (category, dates, sample size, seed, minimum words) lives in
`src/config.py`. Raw and processed data stay in `data/` and are not
committed. Sample logs and result tables are written to `results/`.

Step-by-step notes for sub-problem B: `docs/subproblem_B_steps.md`.

## Project structure

```
.
├── data/          # raw and processed data (not tracked by git)
├── docs/          # method notes
├── notebooks/     # exploration notebooks
├── src/           # pipeline scripts (s* = shared, b* = sub-problem B)
├── results/       # tables, figures, sample logs
├── requirements.txt
└── README.md
```
