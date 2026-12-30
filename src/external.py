"""
external.py
===========
Import slots for rating sources that can't be downloaded automatically:

    data/external/torvik/teams.csv        data/external/torvik/players.csv
    data/external/kenpom/teams.csv        data/external/kenpom/players.csv
    data/external/shotquality/teams.csv   data/external/shotquality/players.csv

Save the site's CSV export under these names (any column order). Recognized
columns, case-insensitive:

  teams:   team name (team / teamname / school), offense (adjoe / adjo / adj_o /
           ortg / off_rating / sq_ortg), defense (adjde / adjd / adj_d / drtg /
           def_rating / sq_drtg), tempo (adjt / adj_t / adjtempo / tempo / pace)
  players: player name (player / player_name / name), team, and either
           obpm + dbpm, or bpm (split 60/40 into offense/defense), or o + d

Torvik blocks requests from cloud servers and KenPom's terms forbid scraping,
so these files are meant to be exported by you while logged in. Files older
than MAX_AGE_DAYS (KenPom: 14 days) are ignored so stale ratings don't linger.

When present, team ratings are blended with ours (each source centered on its
own average first), and player ratings are blended into the player model.
"""

from __future__ import annotations

import os
import calendar
import hashlib
import json
import re
import time

import pandas as pd

import live

EXT_DIR = os.path.join(live.ROOT, "data", "external")
SOURCES = ("torvik", "kenpom", "shotquality")
MAX_AGE_DAYS = 3
# KenPom keeps its value far longer than 3 days. Rebuilt on 1,112 games (Nov 22 -
# Dec 29 2026), margin error with a paste from today / 4+ / 7+ / 14+ days ago was
# 11.79 / 11.81 / 11.81 / 11.81, against 12.14 on our ratings alone. So an old
# paste is used for two weeks; the site asks for a new one after REMIND_DAYS.
SOURCE_MAX_AGE_DAYS = {"kenpom": 14}
REMIND_DAYS = 3
TEAM_BLEND = 0.5        # share of the projection given to external team ratings
PLAYER_BLEND = 0.5      # share of each player's rating given to external ratings

ALIASES = {
    "team": ["team", "teamname", "team_name", "school"],
    "adj_o": ["adjoe", "adjo", "adj_o", "ortg", "off_rating", "sq_ortg", "adjoff", "offense"],
    "adj_d": ["adjde", "adjd", "adj_d", "drtg", "def_rating", "sq_drtg", "adjdef", "defense"],
    "tempo": ["adjt", "adj_t", "adjtempo", "tempo", "pace"],
    "player": ["player", "player_name", "playername", "name"],
    "obpm": ["obpm"], "dbpm": ["dbpm"], "bpm": ["bpm", "gbpm"], "o": ["o"], "d": ["d"],
}


def _pick(df: pd.DataFrame, key: str) -> str | None:
    cols = {re.sub(r"[^a-z0-9_]", "", c.lower()): c for c in df.columns}
    for a in ALIASES[key]:
        if a in cols:
            return cols[a]
    return None


# -----------------------------------------------------------------------------
# Freshness stamps and KenPom paste
# -----------------------------------------------------------------------------
# A file's modification time is useless on GitHub Actions (every checkout looks
# new), so each source folder keeps stamp.json = {file: {sha256, as_of}}. The
# stamp only moves when the file's contents change; the daily run refreshes
# stamps and commits them.
def _stamp_path(folder: str) -> str:
    return os.path.join(folder, "stamp.json")


def _load_stamp(folder: str) -> dict:
    try:
        with open(_stamp_path(folder)) as f:
            return json.load(f)
    except Exception:
        return {}


def kenpom_status() -> dict:
    """When the KenPom paste was last updated and whether the models are using it.
    Both models use KenPom only while the paste is under its age limit: the
    Edge Board blends it TEAM_BLEND with its own ratings, Cal's Model 2 runs on it.
    Otherwise the Edge Board uses its own ratings and Model 2 falls back to them."""
    path = os.path.join(EXT_DIR, "kenpom", "teams.csv")
    limits = {"max_age_days": _max_age(path), "remind_days": REMIND_DAYS}
    st = _load_stamp(os.path.dirname(path)).get("teams.csv")
    if not st or not os.path.exists(path):
        return {"as_of": None, "age_days": None, "in_use": False, **limits,
                "edge_blend": TEAM_BLEND}
    t = calendar.timegm(time.strptime(st["as_of"], "%Y-%m-%dT%H:%M:%SZ"))
    age = (time.time() - t) / 86400
    return {"as_of": st["as_of"], "age_days": round(age, 1), "in_use": _fresh(path),
            **limits, "edge_blend": TEAM_BLEND}


KENPOM_PASTE = os.path.join(EXT_DIR, "kenpom", "paste.txt")
_WL = re.compile(r"^\d{1,2}-\d{1,2}$")
_NUM = re.compile(r"^[+-]?\d+(\.\d+)?$")


def parse_kenpom_paste(text: str) -> pd.DataFrame:
    """
    Rows copied straight off kenpom.com's ratings table (select the table,
    copy, paste). Works with tabs or plain spaces; header rows repeated down
    the page are skipped. Each data row reads:
        Rk  Team [seed]  Conf  W-L  NetRtg  ORtg rk  DRtg rk  AdjT rk  ...
    """
    rows = []
    for line in text.splitlines():
        tok = line.replace("\t", " ").split()
        if len(tok) < 8 or not tok[0].isdigit():
            continue
        wl = next((i for i, t in enumerate(tok) if _WL.match(t)), None)
        if wl is None or wl < 3:
            continue
        name = tok[1:wl - 1]                       # token before W-L is the conference
        if len(name) > 1 and name[-1].isdigit():   # tournament seed after the name
            name = name[:-1]
        nums = [t for t in tok[wl + 1:] if _NUM.match(t)]
        if len(nums) < 6:
            continue
        # NetRtg, ORtg, ORtg rank, DRtg, DRtg rank, AdjT, ...
        rows.append({"team": " ".join(name), "adjo": float(nums[1]),
                     "adjd": float(nums[3]), "adjt": float(nums[5])})
    return pd.DataFrame(rows).drop_duplicates("team")


TORVIK_PASTE = os.path.join(EXT_DIR, "torvik", "paste.txt")
_NUMX = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)$")
_GAME = re.compile(r"^\((H|A|N)\)$")
# Torvik's ratings table, after Rec: each stat with its rank under it
_TV_STATS = ["adjoe", "adjde", "barthag", "efg", "efgd", "tor", "tord", "orb", "drb", "ftr",
             "ftrd", "2p", "2pd", "3p", "3pd", "3pr", "3prd", "adjt", "wab"]


def _plausible(o, d, t) -> bool:
    return 80 <= o <= 145 and 75 <= d <= 135 and (t is None or 55 <= t <= 82)


def parse_torvik_paste(text: str) -> pd.DataFrame:
    """
    Torvik (T-Rank) ratings, pasted one of two ways:
      1. the CSV at barttorvik.com/2027_team_results.csv (open it, select all,
         copy): columns rank, team, conf, record, adjoe, oe Rank, adjde, ...
      2. the ratings table on barttorvik.com/trank.php, selected and copied:
         Rk  Team [next game]  Conf  G  Rec  AdjOE rk  AdjDE rk  ...  Adj T. rk  WAB rk
         (a cell's rank can land on its own line, so the paste is read as one
         stream of words rather than line by line).
    """
    import io
    head = text.lstrip()[:400].lower()
    first = head.splitlines()[0] if head else ""
    line1 = (text.strip().splitlines() or [""])[0]
    cells = line1.split("\t" if "\t" in line1 else ",")
    if len(cells) == 45 and cells[0].strip().isdigit() and _WL.match(cells[3].strip()):
        # the CSV copied without its header row: name the columns we use
        names = [f"c{i}" for i in range(45)]
        names[1], names[4], names[6], names[44] = "team", "adjoe", "adjde", "adjt"
        sep = "\t" if "\t" in first else ","
        text = sep.join(names) + "\n" + text.strip()
        first = text.splitlines()[0]
    if "adjoe" in first and ("," in first or "\t" in first):
        if True:
            # the CSV, as text or as it pastes out of a browser (tabs)
            df = pd.read_csv(io.StringIO(text.strip()), sep="\t" if "\t" in first else ",")
            cols = {c.lower().strip(): c for c in df.columns}
            tc, oc, dc = cols.get("team"), cols.get("adjoe"), cols.get("adjde")
            tpc = next((cols[k] for k in ("adjt", "adj t", "adj t.", "adj_t", "adj tempo", "tempo") if k in cols), None)
            if not (tc and oc and dc):
                return pd.DataFrame(columns=["team", "adjo", "adjd", "adjt"])
            out = pd.DataFrame({"team": df[tc].astype(str).str.strip(),
                                "adjo": pd.to_numeric(df[oc], errors="coerce"),
                                "adjd": pd.to_numeric(df[dc], errors="coerce"),
                                "adjt": pd.to_numeric(df[tpc], errors="coerce") if tpc else None})
            out = out.dropna(subset=["adjo", "adjd"])
            ok = [_plausible(r.adjo, r.adjd, None if pd.isna(r.adjt) else r.adjt) for r in out.itertuples()]
            return out[ok].round({"adjo": 2, "adjd": 2, "adjt": 2}).drop_duplicates("team").reset_index(drop=True)
    tok = text.replace("\t", " ").split()
    recs = [i for i, t in enumerate(tok) if _WL.match(t)]
    if not recs:
        return pd.DataFrame(columns=["team", "adjo", "adjd", "adjt"])
    # with ranks under each stat there are 2 numbers per stat
    run = 0
    for t in tok[recs[0] + 1:]:
        if not _NUMX.match(t):
            break
        run += 1
    per = 2 if run >= 2 * len(_TV_STATS) else 1
    n_num = per * len(_TV_STATS)
    io_, id_, it_ = (per * _TV_STATS.index(k) for k in ("adjoe", "adjde", "adjt"))
    rows, pos = [], 0
    for i in recs:
        if i < pos or i < 3:
            continue
        # team words sit between the rank and the conference; the next game
        # ("(H) 112 Penn St.") can follow the name. Team names have no bare
        # numbers, so the rank is the last whole number before the name.
        g = next((k for k in range(pos, i - 2) if _GAME.match(tok[k])), i - 2)
        start = next((j for j in range(g - 1, pos - 1, -1) if tok[j].isdigit()), None)
        if start is None:
            continue
        name = tok[start + 1:g]
        if len(name) > 1 and name[-1].isdigit():            # tournament seed
            name = name[:-1]
        nums = []
        k = i + 1
        while k < len(tok) and len(nums) < n_num and _NUMX.match(tok[k]):
            nums.append(float(tok[k]))
            k += 1
        pos = k
        if len(nums) < n_num or not name:
            continue
        o, d, t = nums[io_], nums[id_], nums[it_]
        if _plausible(o, d, t):
            rows.append({"team": " ".join(name), "adjo": o, "adjd": d, "adjt": t})
    return pd.DataFrame(rows, columns=["team", "adjo", "adjd", "adjt"]).drop_duplicates("team")


def _convert_paste(src: str, path: str, parser, what: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if not text.strip():
        return
    df = parser(text)
    if len(df) >= 200:
        df.to_csv(os.path.join(EXT_DIR, src, "teams.csv"), index=False)
        print(f"[external] {src} paste: {len(df)} teams")
    else:
        print(f"[external] {src} paste: only {len(df)} rows parsed; {what}")


def _reroute_kenpom() -> None:
    """A KenPom table saved in the Torvik file (it happened Dec 20-22 2026 and
    left the board without KenPom) is moved to the KenPom file."""
    if not os.path.exists(TORVIK_PASTE):
        return
    with open(TORVIK_PASTE, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if len(parse_torvik_paste(text)) >= 200:
        return
    # KenPom's own layout only: a signed NetRtg (+38.39) right after W-L, and
    # believable ratings (the loose KenPom reader also accepts other tables)
    signed = len(re.findall(r"\s\d{1,2}-\d{1,2}\s+[+-]\d+\.\d+\s", text))
    k = parse_kenpom_paste(text)
    if signed < 200 or len(k) < 200 or not all(_plausible(r.adjo, r.adjd, r.adjt) for r in k.itertuples()):
        return
    with open(KENPOM_PASTE, "w", encoding="utf-8") as f:
        f.write(text)
    open(TORVIK_PASTE, "w").close()
    print("[external] KenPom table found in the Torvik file; moved it to the KenPom file")


def refresh_stamps() -> None:
    """Convert the KenPom and Torvik pastes to teams.csv and update freshness stamps."""
    _reroute_kenpom()
    _convert_paste("kenpom", KENPOM_PASTE, parse_kenpom_paste, "copy the whole ratings table")
    _convert_paste("torvik", TORVIK_PASTE, parse_torvik_paste,
                   "copy all of barttorvik.com/2027_team_results.csv or the whole T-Rank table")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for src in SOURCES:
        folder = os.path.join(EXT_DIR, src)
        if not os.path.isdir(folder):
            continue
        stamp, changed = _load_stamp(folder), False
        for name in ("teams.csv", "players.csv"):
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                continue
            with open(path, "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            if stamp.get(name, {}).get("sha256") != h:
                stamp[name] = {"sha256": h, "as_of": now}
                changed = True
        if changed:
            with open(_stamp_path(folder), "w") as f:
                json.dump(stamp, f, indent=1)


def _max_age(path: str) -> int:
    """Age limit in days for a source's files (by folder name)."""
    return SOURCE_MAX_AGE_DAYS.get(os.path.basename(os.path.dirname(path)), MAX_AGE_DAYS)


def _fresh(path: str) -> bool:
    if not os.path.exists(path):
        return False
    st = _load_stamp(os.path.dirname(path)).get(os.path.basename(path))
    if st:
        t = calendar.timegm(time.strptime(st["as_of"], "%Y-%m-%dT%H:%M:%SZ"))
        return (time.time() - t) < _max_age(path) * 86400
    return (time.time() - os.path.getmtime(path)) < _max_age(path) * 86400


def load_team_sources(espn_names: dict) -> list[pd.DataFrame]:
    """Each available source as DataFrame[team_id, off, deff, tempo] centered on its own mean."""
    out = []
    for src in SOURCES:
        path = os.path.join(EXT_DIR, src, "teams.csv")
        if not _fresh(path):
            continue
        df = pd.read_csv(path)
        tc, oc, dc, tpc = (_pick(df, k) for k in ("team", "adj_o", "adj_d", "tempo"))
        if not (tc and oc and dc):
            print(f"[external] {src}/teams.csv: need team, offense and defense columns; skipped")
            continue
        m = match_schools(list(df[tc].astype(str)))
        d = pd.DataFrame({"team_id": df[tc].astype(str).map(m),
                          "adj_o": pd.to_numeric(df[oc], errors="coerce"),
                          "adj_d": pd.to_numeric(df[dc], errors="coerce"),
                          "tempo": pd.to_numeric(df[tpc], errors="coerce") if tpc else None})
        d = d.dropna(subset=["team_id", "adj_o", "adj_d"]).drop_duplicates("team_id")
        if len(d) < 200:
            print(f"[external] {src}/teams.csv: only {len(d)} teams matched; export all of "
                  "Division I so ratings can be centered. Skipped.")
            continue
        d["off"] = d["adj_o"] - d["adj_o"].mean()
        d["deff"] = d["adj_d"] - d["adj_d"].mean()
        # tempo relative to the source's own average: sources count possessions
        # on slightly different scales (KenPom averages ~70.7, ours ~68)
        d["tempo_c"] = d["tempo"] - d["tempo"].mean()
        d["source"] = src
        print(f"[external] {src} teams: {len(d)} matched of {len(df)}")
        out.append(d.set_index("team_id"))
    return out


def blend_team_ratings(r, sources: list[pd.DataFrame], weight: float = TEAM_BLEND, center_tempo: bool = False):
    """Return a copy of AdjustedRatings with offense/defense/tempo blended with external sources.

    center_tempo=True puts each source's tempo on our possession scale (its
    difference from its own average, added to our league average). The margin
    components use it. The 50/50 blend behind the totals keeps the raw tempo:
    its extra possessions happen to offset our ratings' low scoring level, a
    centered version with a fitted level tested no better (Nov 14 2026), and
    the totals were working, so they were left alone."""
    if not sources:
        return r
    import copy
    b = copy.deepcopy(r)
    for t in list(b.off):
        vals = [s.loc[t] for s in sources if t in s.index]
        if not vals:
            continue
        eo = sum(v["off"] for v in vals) / len(vals)
        ed = sum(v["deff"] for v in vals) / len(vals)
        b.off[t] = (1 - weight) * r.off[t] + weight * eo
        b.deff[t] = (1 - weight) * r.deff[t] + weight * ed
        col = "tempo_c" if center_tempo else "tempo"
        tps = [v[col] for v in vals if pd.notna(v.get(col))]
        if tps and t in b.tempo:
            ext = sum(tps) / len(tps) + (r.league_tempo if center_tempo else 0.0)
            b.tempo[t] = (1 - weight) * r.tempo[t] + weight * ext
    return b


def _norm_name(s: str) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(s).lower())
    return re.sub(r"[^a-z]", "", s)


def load_player_sources(espn_names: dict, roster: pd.DataFrame) -> pd.DataFrame:
    """
    External player ratings matched to ESPN player ids: DataFrame[player_id, o, d].
    roster: our current player table (index player_id, columns name, team_id).
    """
    rows = []
    key = {(_norm_name(n), t): pid for pid, n, t in zip(roster.index, roster["name"], roster["team_id"])}
    for src in SOURCES:
        path = os.path.join(EXT_DIR, src, "players.csv")
        if not _fresh(path):
            continue
        df = pd.read_csv(path)
        pc, tc = _pick(df, "player"), _pick(df, "team")
        ob, db, bp, oc, dc = (_pick(df, k) for k in ("obpm", "dbpm", "bpm", "o", "d"))
        if not (pc and tc and ((ob and db) or bp or (oc and dc))):
            print(f"[external] {src}/players.csv: need player, team and obpm/dbpm, bpm or o/d; skipped")
            continue
        tm = live.match_teams(list(df[tc].astype(str)), espn_names)
        if ob and db:
            o, d = pd.to_numeric(df[ob], errors="coerce"), pd.to_numeric(df[db], errors="coerce")
        elif oc and dc:
            o, d = pd.to_numeric(df[oc], errors="coerce"), pd.to_numeric(df[dc], errors="coerce")
        else:
            b = pd.to_numeric(df[bp], errors="coerce")
            o, d = 0.6 * b, 0.4 * b
        hit = 0
        for name, team, ov, dv in zip(df[pc], df[tc].astype(str), o, d):
            pid = key.get((_norm_name(name), tm.get(team)))
            if pid and pd.notna(ov) and pd.notna(dv):
                rows.append({"player_id": pid, "o": ov, "d": dv, "source": src})
                hit += 1
        print(f"[external] {src} players: {hit} matched of {len(df)}")
    if not rows:
        return pd.DataFrame(columns=["player_id", "o", "d"])
    return pd.DataFrame(rows).groupby("player_id")[["o", "d"]].mean().reset_index()


# -----------------------------------------------------------------------------
# School-name matching (KenPom / Torvik style names -> ESPN ids)
# -----------------------------------------------------------------------------
# Sportsbook names carry mascots ("North Carolina Tar Heels"); rating sites use
# the school only, with their own abbreviations. Normalize both sides against
# ESPN's school names (data/teams.csv) and fix the known quirks here.
SCHOOL_ALIASES = {
    "connecticut": "uconn", "nc state": "nc state", "north carolina state": "nc state",
    "miami fl": "miami", "miami oh": "miami oh", "mississippi": "ole miss",
    "louisiana monroe": "ul monroe", "texas aandm corpus chris": "texas aandm corpus christi",
    "liu": "long island university", "liu brooklyn": "long island university",
    "loyola md": "loyola maryland", "usc upstate": "south carolina upstate",
    "tennessee martin": "ut martin", "nebraska omaha": "omaha", "iu indy": "iu indianapolis",
    "iupui": "iu indianapolis", "texas aandm commerce": "east texas aandm",
    "illinois chicago": "uic", "arkansas pine bluff": "arkansas pine bluff", "penn": "pennsylvania",
    "pitt": "pittsburgh", "grambling state": "grambling", "mcneese state": "mcneese",
    "nicholls state": "nicholls", "southeastern louisiana": "se louisiana",
    "cal baptist": "california baptist", "sam houston state": "sam houston", "seattle": "seattle u",
    "fiu": "florida international", "albany": "ualbany", "appalachian state": "app state",
    "american": "american university", "umkc": "kansas city", "arkansas little rock": "little rock",
    "new orleans": "lsu new orleans", "csun": "cal state northridge", "fgcu": "florida gulf coast",
    "louisiana lafayette": "louisiana", "college of charleston": "charleston",
    "detroit": "detroit mercy", "fort wayne": "purdue fort wayne", "southern mississippi": "southern miss",
    "texas rio grande valley": "ut rio grande valley", "utrgv": "ut rio grande valley",
    "wisconsin milwaukee": "milwaukee", "wisconsin green bay": "green bay", "boston u": "boston university",
    "saint thomas": "st thomas", "st thomas mn": "st thomas", "md eastern shore": "maryland eastern shore",
    "massachusetts lowell": "umass lowell", "southeast missouri": "southeast missouri state", "siue": "siu edwardsville", "uconn": "uconn",
}


def _school_norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", "and").replace("'", "").replace("’", "")
    s = re.sub(r"[().,\-]", " ", s)
    tok = s.split()
    for i, t in enumerate(tok):          # "Kansas St." / "Cal St. Fullerton" -> state
        if t == "st" and i > 0 and tok[i - 1] != "mount":
            tok[i] = "state"
    return " ".join(tok)


def match_schools(names: list[str]) -> dict:
    """Rating-site school name -> ESPN team id. Unmatched names are logged."""
    import difflib
    teams = pd.read_csv(os.path.join(live.ROOT, "data", "teams.csv"), dtype=str)
    by = {}
    for r in teams.itertuples(index=False):
        for v in (r.location, r.display, r.abbr):
            if isinstance(v, str) and v:
                by.setdefault(_school_norm(v), r.team_id)
    by.update({_school_norm(r.location): r.team_id for r in teams.itertuples(index=False)})
    keys, out, missing = list(by), {}, []
    for n in set(names):
        k = _school_norm(n)
        k = SCHOOL_ALIASES.get(k, k)
        if k in by:
            out[n] = by[k]
            continue
        close = difflib.get_close_matches(k, keys, n=1, cutoff=0.9)
        if close:
            out[n] = by[close[0]]
        else:
            missing.append(n)
    if missing:
        print(f"[external] {len(missing)} school names unmatched: {', '.join(sorted(missing)[:15])}")
    return out
