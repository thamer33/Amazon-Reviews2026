"""Shared settings for the whole project. Change values here, not in scripts.

Both students read the same sample, so these values must be agreed on
before anyone builds it. Record any change in the README.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"

# ---- Category -----------------------------------------------------------
# Lama's proposal lists "Beauty & Personal Care or Baby Products".
# Beauty_and_Personal_Care is the working choice; confirm with Lama.
CATEGORY = "Beauty_and_Personal_Care"

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
REVIEW_URL = f"{BASE_URL}/review_categories/{CATEGORY}.jsonl.gz"
META_URL = f"{BASE_URL}/meta_categories/meta_{CATEGORY}.jsonl.gz"

# ---- Time window ----------------------------------------------------------
WINDOW_START = "2021-01-01"   # ~23 months before ChatGPT
WINDOW_END = "2023-09-30"     # end of the dataset
CHATGPT_DATE = "2022-11-30"   # public release of ChatGPT

# ---- Sampling ---------------------------------------------------------------
SAMPLE_TARGET = 150_000        # approximate total sample size
SEED = 42                      # fixed seed so the sample is reproducible

# ---- Analysis filters ------------------------------------------------------
MIN_WORDS = 30                 # detectors are unreliable on short reviews

# ---- Output files ----------------------------------------------------------
SAMPLE_FILE = DATA / "sample.parquet"
META_FILE = DATA / "meta_min.parquet"
