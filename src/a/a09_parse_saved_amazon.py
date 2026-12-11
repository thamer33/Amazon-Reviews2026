"""Read Amazon review pages that YOU saved from your browser and fill the snapshot sheet.

How to use:
  1. Browse amazon.com normally. On a product's review list (or product page), use
     File -> Save Page As -> "Webpage, HTML Only" into the folder amazon_saved_pages/.
  2. Run:  .venv/bin/python a09_parse_saved_amazon.py
  3. Output: amazon_snapshot_filled.xlsx (one row per review, US reviews only, no names).

This script never contacts Amazon. It only reads files already on your computer.
"""
import re, sys, hashlib, datetime as dt
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

FOLDER = Path(sys.argv[1] if len(sys.argv) > 1 else "amazon_saved_pages")
OUT = Path("amazon_snapshot_filled.xlsx")

def txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""

def helpful(s):
    s = s.lower()
    if not s: return 0
    if s.startswith("one person"): return 1
    m = re.search(r"([\d,]+)\s+(people|person)", s)
    return int(m.group(1).replace(",", "")) if m else 0

def parse_date(s):
    # "Reviewed in the United States on March 3, 2026"
    m = re.search(r"Reviewed in (.+?) on (.+)$", s)
    if not m: return "", ""
    country, d = m.group(1).strip(), m.group(2).strip()
    try: d = dt.datetime.strptime(d, "%B %d, %Y").date().isoformat()
    except ValueError: pass
    return country, d

rows, seen = [], set()
files = sorted(list(FOLDER.glob("*.htm*")))
if not files:
    sys.exit(f"No .html files found in {FOLDER}/ . Save some review pages there first.")
for f in files:
    soup = BeautifulSoup(f.read_text(encoding="utf-8", errors="ignore"), "lxml")
    product = txt(soup.select_one("#productTitle")) or txt(soup.select_one('[data-hook="product-link"]')) \
              or txt(soup.select_one("title")).replace("Amazon.com: Customer reviews:", "").strip()
    canon = soup.select_one('link[rel="canonical"]')
    url = canon["href"] if canon and canon.has_attr("href") else ""
    n_file = 0
    for r in soup.select('[data-hook="review"]'):
        country, date = parse_date(txt(r.select_one('[data-hook="review-date"]')))
        if country and "United States" not in country:
            continue                                   # skip "reviews from other countries"
        body = txt(r.select_one('[data-hook="review-body"]'))
        if not body: continue
        rid = r.get("id") or hashlib.md5(body.encode()).hexdigest()[:12]
        if rid in seen: continue                       # same review saved twice
        seen.add(rid)
        star_el = r.select_one('[data-hook="review-star-rating"], [data-hook="cmps-review-star-rating"]')
        m = re.search(r"([\d.]+) out of 5", txt(star_el))
        title_el = r.select_one('[data-hook="review-title"]')
        title = txt(title_el.find_all("span")[-1]) if title_el and title_el.find_all("span") else txt(title_el)
        title = re.sub(r"^[\d.]+ out of 5 stars\s*", "", title)
        verified = bool(r.select_one('[data-hook="avp-badge"], [data-hook="avp-badge-linkless"]')) \
                   or "Verified Purchase" in txt(r)
        rows.append(dict(product_name=product, product_url=url, review_date=date,
            star_rating=int(float(m.group(1))) if m else None,
            verified_purchase="yes" if verified else "no",
            helpful_votes=helpful(txt(r.select_one('[data-hook="helpful-vote-statement"]'))),
            review_title=title, review_text=body, review_id=rid,
            source_file=f.name, copied_on=dt.date.fromtimestamp(f.stat().st_mtime).isoformat()))
        n_file += 1
    print(f"{f.name}: {n_file} US reviews")

df = pd.DataFrame(rows)
if df.empty:
    sys.exit("Found no reviews. Check that the saved pages show the review list.")
df.insert(0, "item_id", [f"AMZ{i+1:03d}" for i in range(len(df))])
df.to_excel(OUT, index=False)
print(f"\nSaved {len(df)} reviews from {df.product_name.nunique()} products to {OUT}")
print(df.review_date.str[:4].value_counts().to_string())
