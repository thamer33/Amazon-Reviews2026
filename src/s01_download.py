"""Step 1 (shared): download the category's review and metadata files.

Downloads the .jsonl.gz files directly from the official McAuley Lab
links (the Hugging Face loading script no longer works with recent
versions of `datasets`). Files are saved to data/raw/ and are never
committed to git.

If a download fails, the exact error is printed and the script stops.

Usage:
    python src/s01_download.py
"""

import shutil
import sys
import traceback
import urllib.request

from config import META_URL, RAW, REVIEW_URL


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already downloaded: {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except Exception:
        print(f"\nDOWNLOAD FAILED for {url}. Exact error:\n", file=sys.stderr)
        traceback.print_exc()
        tmp.unlink(missing_ok=True)
        sys.exit(1)
    tmp.rename(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e9:.2f} GB)")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for url in (REVIEW_URL, META_URL):
        download(url, RAW / url.rsplit("/", 1)[-1])


if __name__ == "__main__":
    main()
