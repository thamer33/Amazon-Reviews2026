"""Pilot: pull recent English reviews via Steam's official IUserReviewsService API.
Drops reviewer IDs. Usage: python a08_steam_pilot.py"""
import json, time, urllib.parse, subprocess, pandas as pd
GAMES = {1086940:"Baldur's Gate 3", 413150:"Stardew Valley", 1245620:"Elden Ring",
         1091500:"Cyberpunk 2077", 892970:"Valheim"}
PER_GAME = 200
rows = []
for appid, name in GAMES.items():
    cursor, got = "*", 0
    while got < PER_GAME:
        q = urllib.parse.urlencode(dict(appid=appid, filter="recent", language="english",
                                        num_per_page=100, cursor=cursor, purchase_type="all"))
        out = subprocess.run(["curl","-s","--max-time","30",
              "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/?"+q],
              capture_output=True, text=True).stdout
        r = json.loads(out)["response"]
        revs = r.get("reviews", [])
        if not revs: break
        for v in revs:
            a = v.get("author", {})
            rows.append(dict(appid=appid, game=name, review=v["review"],
                timestamp=v["timestamp_created"], voted_up=v["voted_up"],
                votes_up=v.get("votes_up"), votes_funny=v.get("votes_funny"),
                steam_purchase=v.get("steam_purchase"), received_for_free=v.get("received_for_free"),
                playtime_at_review=a.get("playtime_at_review"), author_num_reviews=a.get("num_reviews")))
        got += len(revs); cursor = r.get("cursor", cursor); time.sleep(1.5)
df = pd.DataFrame(rows)
df["date"] = pd.to_datetime(df.timestamp, unit="s")
df["words"] = df.review.str.split().str.len()
df.to_parquet("data/a/steam_pilot.parquet")
print(len(df), df.groupby("game").size().to_dict(), df.date.min(), df.date.max(), (df.words>=30).sum())
