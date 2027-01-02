"""
jobs.py
=======
One-off data jobs that need internet access. They run on GitHub Actions via
.github/workflows/job.yml whenever jobs/request.txt changes; the first line of
that file is the command, e.g.

    backfill_players 2025 2026
    probe_torvik 2026

Output logs go to jobs/out/<command>.log and data files are committed.
"""

from __future__ import annotations

import os
import sys

import live

OUT_DIR = os.path.join(live.ROOT, "jobs", "out")

TORVIK_PROBES = [
    "https://barttorvik.com/getadvstats.php?year={y}&csv=1",
    "https://barttorvik.com/getadvstats.php?year={y}&csv=1&start=20260101&end=20260131",
    "https://barttorvik.com/{y}_team_results.csv",
    "https://barttorvik.com/{y}_team_results.json",
    "https://barttorvik.com/trank.php?year={y}&json=1",
    "https://barttorvik.com/trank.php?year={y}&csv=1",
    "https://barttorvik.com/timemachine/team_results/20260115_team_results.json.gz",
    "https://barttorvik.com/{y}_super_sked.json",
    "https://barttorvik.com/getgamestats.php?year={y}&csv=1",
    "https://barttorvik.com/{y}_fffinal.csv",
]


def probe_torvik(year: int) -> None:
    import gzip
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    for tmpl in TORVIK_PROBES:
        url = tmpl.format(y=year)
        try:
            r = live.SESSION.get(url, timeout=40)
            body = r.content
            if url.endswith(".gz") and body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            text = body.decode("utf-8", "replace")
            lines.append(f"=== {url}\nHTTP {r.status_code}  bytes {len(body)}  "
                         f"type {r.headers.get('content-type')}\n{text[:2500]}\n")
        except Exception as exc:
            lines.append(f"=== {url}\nERROR {exc}\n")
    with open(os.path.join(OUT_DIR, "probe_torvik.log"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(l[:400] for l in lines))


def backfill_players(*seasons: int) -> None:
    import players
    for s in seasons:
        df = players.update_player_games(int(s))
        print(f"season {s}: {len(df)} player rows, {df['game_id'].nunique()} games")


def lineup_backtest(season: int = 2026) -> None:
    import sys as _s
    import lineup_backtest as L
    _s.argv = ["lineup_backtest.py", "--season", str(season)]
    L.main()


def start_times(*seasons: int) -> None:
    """Tip-off time (UTC) for every game, from ESPN's daily scoreboards."""
    from datetime import timedelta
    import pandas as pd
    for season in seasons:
        start, end = live.season_bounds(int(season))
        rows, d = [], start
        while d <= end:
            for e in live.espn_scoreboard(d):
                rows.append({"game_id": e["game_id"], "date": d.isoformat(), "start": e["start"],
                             "home_id": e["home_id"], "away_id": e["away_id"]})
            d += timedelta(days=1)
        out = os.path.join(live.ROOT, "data", "games", f"{season}_starts.csv")
        pd.DataFrame(rows).drop_duplicates("game_id").to_csv(out, index=False)
        print(f"season {season}: {len(rows)} games with start times -> {out}")


def probe_url(*urls) -> None:
    """Fetch URLs and save status + the start of each body (for checking access rules)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    for url in urls:
        try:
            r = live.SESSION.get(url, timeout=40)
            import re as _re
            links = sorted(set(l for l in _re.findall(r'href="([^"]*)"', r.text)
                               if _re.search(r"term|legal|polic|ncaa-basketball/matchup", l)))
            lines.append(f"=== {url}\nHTTP {r.status_code} bytes {len(r.content)}\nLINKS {links[:400]}\n{r.text[:3000]}\n")
        except Exception as exc:
            lines.append(f"=== {url}\nERROR {exc}\n")
    with open(os.path.join(OUT_DIR, "probe_url.log"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(l[:300] for l in lines))


def espn_teams() -> None:
    """ESPN team id, school (location), mascot (name) and display name for every team."""
    import pandas as pd
    d = live._get_json(f"{live.ESPN}/teams", {"limit": "1000"})
    rows = []
    for sp in d.get("sports", []):
        for lg in sp.get("leagues", []):
            for t in lg.get("teams", []):
                t = t.get("team", t)
                rows.append({"team_id": str(t["id"]), "location": t.get("location", ""),
                             "mascot": t.get("name", ""), "display": t.get("displayName", ""),
                             "abbr": t.get("abbreviation", "")})
    out = os.path.join(live.ROOT, "data", "teams.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} teams -> {out}")


def rosters(season: int) -> None:
    """ESPN rosters for every D-I team -> data/rosters/<season>.csv."""
    import pandas as pd
    import preseason as PS
    teams = pd.read_csv(os.path.join(live.ROOT, "data", "teams.csv"), dtype=str)
    g = live.load_games(int(season) - 1)
    d1 = set(g.home_id.astype(str)) | set(g.away_id.astype(str))
    ids = [t for t in teams.team_id if t in d1]
    PS.fetch_rosters(int(season), ids)


def odds_probe() -> None:
    """What The Odds API has for NCAAB right now: events (free) and odds by
    book and date (2 credits). Never prints the key."""
    import collections
    key = os.environ.get("ODDS_API_KEY", "")
    base = "https://api.the-odds-api.com/v4/sports/basketball_ncaab"
    lines = []
    r = live.SESSION.get(f"{base}/events", params={"apiKey": key}, timeout=40)
    ev = r.json() if r.ok else []
    lines.append(f"events: HTTP {r.status_code}, {len(ev)} events, "
                 f"credits left {r.headers.get('x-requests-remaining')}")
    by_day = collections.Counter(e["commence_time"][:10] for e in ev)
    lines.append("events by UTC date: " + ", ".join(f"{d} {n}" for d, n in sorted(by_day.items())))
    for regions in ("us", "us,us2"):
        r = live.SESSION.get(f"{base}/odds", params={"apiKey": key, "regions": regions,
                             "markets": "spreads,totals", "oddsFormat": "american"}, timeout=40)
        od = r.json() if r.ok else []
        books = collections.Counter(b["key"] for e in od for b in e.get("bookmakers", []))
        days = collections.Counter(e["commence_time"][:10] for e in od if e.get("bookmakers"))
        lines.append(f"odds regions={regions}: HTTP {r.status_code}, {len(od)} events, "
                     f"{sum(1 for e in od if e.get('bookmakers'))} with any book, "
                     f"credits left {r.headers.get('x-requests-remaining')}")
        lines.append("  books: " + ", ".join(f"{b} {n}" for b, n in books.most_common()))
        lines.append("  priced events by UTC date: " + ", ".join(f"{d} {n}" for d, n in sorted(days.items())))
        for e in od[:8]:
            lines.append(f"  {e['commence_time']} {e['away_team']} @ {e['home_team']}: "
                         + ", ".join(b["key"] for b in e.get("bookmakers", [])))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "odds_probe.log"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def books_probe() -> None:
    """Which shopped books priced which games, and the raw exchange prices."""
    import collections, json as _json
    key = os.environ.get("ODDS_API_KEY", "")
    books = live.shop_books()
    r = live.SESSION.get(live.ODDS, params={"apiKey": key, "bookmakers": ",".join(books),
                         "markets": "spreads,totals", "oddsFormat": "american"}, timeout=40)
    data = r.json() if r.ok else []
    lines = [f"HTTP {r.status_code}, {len(data)} events, credits used {r.headers.get('x-requests-last')}, "
             f"left {r.headers.get('x-requests-remaining')}"]
    cnt = collections.Counter(b["key"] for e in data for b in e.get("bookmakers", []))
    lines.append("books returning lines: " + ", ".join(f"{k} {cnt.get(k, 0)}" for k in books))
    for e in data:
        for b in e.get("bookmakers", []):
            if b["key"] in live.EXCHANGES:
                lines.append(f"  {e['away_team']} @ {e['home_team']} {b['key']}: "
                             + _json.dumps([(m["key"], [(o["name"], o.get("point"), o["price"]) for o in m["outcomes"]])
                                            for m in b["markets"]])[:400])
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "books_probe.log"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def venues(*dates: str) -> None:
    """ESPN venue + neutral-site flag for every game on the given ET dates (YYYYMMDD)."""
    import csv
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for d in dates:
        url = ("https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/"
               f"scoreboard?dates={d}&groups=50&limit=500")
        j = live.SESSION.get(url, timeout=40).json()
        for ev in j.get("events", []):
            c = ev["competitions"][0]
            t = {x["homeAway"]: x for x in c["competitors"]}
            v = c.get("venue", {}) or {}
            a = v.get("address", {}) or {}
            note = "; ".join(n.get("headline", "") for n in c.get("notes", []) if n.get("headline"))
            rows.append({"game_id": ev["id"], "start": c.get("date"), "neutral": int(bool(c.get("neutralSite"))),
                         "home_id": t["home"]["team"]["id"], "home": t["home"]["team"].get("displayName"),
                         "home_loc": t["home"]["team"].get("location"),
                         "away_id": t["away"]["team"]["id"], "away": t["away"]["team"].get("displayName"),
                         "venue": v.get("fullName"), "city": a.get("city"), "state": a.get("state"),
                         "venue_id": v.get("id"), "note": note,
                         "status": c.get("status", {}).get("type", {}).get("name")})
    path = os.path.join(OUT_DIR, "venues.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["game_id"])
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} games -> {path}")


def fd_links(*away_patterns: str) -> None:
    """One book's prices, ids and betslip links (FanDuel unless the first
    argument is "book=<key>"; saved as jobs/out/<key>_links.json). One bulk call for
    moneylines, spreads and totals (3 credits), then alternate lines for each event whose
    away team starts with a pattern (1 credit each; "name:totals" asks for
    alternate totals instead of spreads; "_" stands for a space)."""
    import json as _json
    key = os.environ.get("ODDS_API_KEY", "")
    base = "https://api.the-odds-api.com/v4/sports/basketball_ncaab"
    book, out = "fanduel", "fd_links.json"
    if away_patterns and str(away_patterns[0]).startswith("book="):
        book = str(away_patterns[0])[5:]
        out, away_patterns = f"{book}_links.json", away_patterns[1:]
    common = {"apiKey": key, "bookmakers": book, "oddsFormat": "american",
              "includeLinks": "true", "includeSids": "true"}
    r = live.SESSION.get(f"{base}/odds", params={**common, "markets": "h2h,spreads,totals"}, timeout=40)
    data = r.json() if r.ok else []
    print(f"bulk: HTTP {r.status_code}, {len(data)} events, credits left {r.headers.get('x-requests-remaining')}")
    alts = []
    for pat in away_patterns:
        name, _, kind = str(pat).partition(":")
        name = name.replace("_", " ").lower()
        hits = [e for e in data if e["away_team"].lower().startswith(name)]
        if len(hits) != 1:
            print(f"NO UNIQUE MATCH {name!r}: {[e['away_team'] for e in hits]}")
            continue
        r = live.SESSION.get(f"{base}/events/{hits[0]['id']}/odds", timeout=40, params={
            **common, "markets": "alternate_totals" if kind == "totals" else "alternate_spreads"})
        print(f"{hits[0]['away_team']} @ {hits[0]['home_team']}: HTTP {r.status_code}, "
              f"credits left {r.headers.get('x-requests-remaining')}")
        if r.ok:
            alts.append(r.json())
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, out), "w") as f:
        _json.dump({"bulk": data, "alternates": alts}, f)


def main(argv):
    if not argv:
        print("usage: jobs.py <command> [args]")
        return
    cmd, args = argv[0], argv[1:]
    fn = {"probe_torvik": probe_torvik, "backfill_players": backfill_players,
          "lineup_backtest": lineup_backtest, "start_times": start_times,
          "probe_url": probe_url, "espn_teams": espn_teams, "rosters": rosters,
          "odds_probe": odds_probe, "books_probe": books_probe, "venues": venues,
          "fd_links": fd_links}.get(cmd)
    if fn is None:
        raise SystemExit(f"unknown command {cmd}")
    fn(*[int(a) if a.isdigit() and cmd != "probe_url" else a for a in args] if cmd != "venues" else args)


if __name__ == "__main__":
    main(sys.argv[1:])
