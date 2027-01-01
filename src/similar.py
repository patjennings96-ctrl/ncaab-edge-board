"""
similar.py
==========
"How have plays like this one done?" for every posted play, both models.

A play is described by a few traits that mattered in the backtests:

  Edge Board spread  phase, gap bucket, underdog or favorite, spread size
  Edge Board total   phase, gap bucket, over or under
  Cal spread         phase, weaker model's gap bucket, underdog or favorite, spread size
  Cal total          phase, weaker model's gap bucket, over or under

gap     how far the model is from the market
size    under 5, 5-15, 15+ points
phase   Nov-Dec, Jan 1 - Mar 8, later (backtest backup only, see below)

The record and win % come only from real graded plays, from the 2026-27 season
on (Pat, Jan 1 2027). Later seasons keep drawing on 2026-27 as their backtest,
and the simulated 2025-26 backtest is dropped once 2026-27 is over: its spread
plays came from a different model, without KenPom.
Spread plays from before the Nov 14 spread reset and spreads over the size cap
are left out, as in the record. Matching starts with all the traits; if fewer
than MIN_N graded plays match, it drops the least important trait (side, then
size, then gap) until there are enough. `n` is how many decided plays matched.

`score` is the win % shrunk by SHRINK plays, so a 12-3 bucket does not outrank
a 300-250 one. It is what the "best by similar plays" list sorts by. It is
shrunk toward 50%, except for totals with fewer than FEW plays: those shrink
toward how the same kind of total did in the 2025-26 backtest at the same
time of year. The backtest never changes the record or win % shown.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import live

HIST = os.path.join(live.ROOT, "data", "history")
MIN_N = 40
SHRINK = 50
FEW = 100
LIVE_SINCE = "2026-10-01"   # first season of real graded plays; later seasons build on it
SWITCHED = "2027-01-02"   # first slate day on this-season records; earlier days used lookup_mixed

EDGE_GAPS = {"SPREAD": [2, 3, 4, 5, 99], "TOTAL": [3, 4, 5, 7, 99]}
CAL_GAPS = {"ATS": [5, 7, 10, 99], "TOTAL": [7, 9, 12, 99]}
PHASE_LABEL = {"early": "Nov-Dec", "conf": "Jan-Mar 8", "late": "after Mar 8"}


def phase(ts) -> str:
    d = pd.to_datetime(ts, utc=True, errors="coerce")
    if pd.isna(d):
        return "early"
    d = d.tz_convert("America/New_York")
    if d.month in (10, 11, 12):
        return "early"
    if d.month in (1, 2) or (d.month == 3 and d.day <= 8):
        return "conf"
    return "late"


def _bucket(gap: float, edges: list[float]) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= gap < hi:
            return f"{lo}-{hi}" if hi < 99 else f"{lo}+"
    return f"<{edges[0]}"


def _size(line: float) -> str:
    a = abs(line)
    return "under 5" if a < 5 else ("5-15" if a < 15 else "15+")


# -----------------------------------------------------------------------------
# The pool of past plays
# -----------------------------------------------------------------------------
def _edge_backtest() -> pd.DataFrame:
    import model_compare
    try:
        d = model_compare.load(2026)
    except Exception as exc:                       # backtest files missing
        print(f"[similar] edge backtest unavailable: {exc}")
        return pd.DataFrame()
    out = []
    dm = d.edge_tempo_lineup_m - d.close_m
    s = d[dm.abs() >= EDGE_GAPS["SPREAD"][0]]
    dm = dm[s.index]
    out.append(pd.DataFrame({
        "model": "edge", "mkt": "SPREAD", "start": s.date.astype(str),
        "gap": dm.abs(), "side": np.where(np.sign(dm) != np.sign(s.close_m), "dog", "fav"),
        "size": s.close_m.abs().map(_size),
        "hit": np.sign(s.margin - s.close_m) * np.sign(dm)}))
    dt = d.edge_tempo_lineup_t - d.close_t
    t = d[dt.abs() >= EDGE_GAPS["TOTAL"][0]]
    dt = dt[t.index]
    out.append(pd.DataFrame({
        "model": "edge", "mkt": "TOTAL", "start": t.date.astype(str),
        "gap": dt.abs(), "side": np.where(dt > 0, "over", "under"), "size": "",
        "hit": np.sign(t.total - t.close_t) * np.sign(dt)}))
    return pd.concat(out, ignore_index=True)


def _cal_backtest() -> pd.DataFrame:
    p = os.path.join(HIST, "cal_backtest_rows_2026.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    d = pd.read_csv(p).dropna(subset=["home_score", "away_score"])
    margin = d.home_score - d.away_score
    out = []
    a = d[d.ats_play.isin(["HOME", "AWAY"])]
    home = a.ats_play == "HOME"
    pick_line = np.where(home, a.line, -a.line)
    x = np.where(home, margin[a.index], -margin[a.index]) + pick_line
    out.append(pd.DataFrame({
        "model": "cal", "mkt": "ATS", "start": a.start.astype(str),
        "gap": np.minimum(a.m1_ats.abs(), a.m2_ats.abs()),
        "side": np.where(pick_line > 0, "dog", "fav"), "size": a.line.abs().map(_size),
        "hit": np.sign(x)}))
    t = d[d.ou_play.isin(["OVER", "UNDER"])]
    tot = (t.home_score + t.away_score) - t.total_line
    out.append(pd.DataFrame({
        "model": "cal", "mkt": "TOTAL", "start": t.start.astype(str),
        "gap": np.minimum(t.m1_tot.abs(), t.m2_tot_adj.abs()),
        "side": np.where(t.ou_play == "OVER", "over", "under"), "size": "",
        "hit": np.sign(tot) * np.where(t.ou_play == "OVER", 1, -1)}))
    return pd.concat(out, ignore_index=True)


def _edge_live() -> pd.DataFrame:
    p = os.path.join(HIST, "card_log.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    import publish
    d = publish.drop_void(pd.read_csv(p, dtype={"game_id": str}), "edge")
    d = d[d.result.isin(["W", "L", "P"])].copy()
    d["gap"] = pd.to_numeric(d.gap, errors="coerce")
    d = d.dropna(subset=["gap"])
    sp = d.mkt == "SPREAD"
    return pd.DataFrame({
        "model": "edge", "mkt": d.mkt, "start": d.start.astype(str), "gap": d.gap,
        "side": np.where(sp, np.where(d.line > 0, "dog", "fav"),
                         np.where(d.side_code == "OVER", "over", "under")),
        "size": np.where(sp, d.line.abs().map(_size), ""),
        "hit": d.result.map({"W": 1, "L": -1, "P": 0})})


def _cal_live() -> pd.DataFrame:
    p = os.path.join(HIST, "cal_log.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    import publish
    d = publish.drop_void(pd.read_csv(p, dtype={"game_id": str, "units": str}), "cal")
    d["u"] = pd.to_numeric(d.units, errors="coerce")
    d["gap"] = pd.to_numeric(d.gap, errors="coerce")
    d = d.dropna(subset=["u", "gap"])
    ats = d.market == "ATS"
    pick_line = np.where(d.play == "HOME", d.line, -d.line)
    return pd.DataFrame({
        "model": "cal", "mkt": d.market, "start": d.start.astype(str), "gap": d.gap.abs(),
        "side": np.where(ats, np.where(pick_line > 0, "dog", "fav"),
                         np.where(d.play == "OVER", "over", "under")),
        "size": np.where(ats, d.line.abs().map(_size), ""),
        "hit": np.sign(d.u)})


def _edge_counted() -> pd.DataFrame:
    """This season's Edge plays without old-model spreads and oversized spreads."""
    import publish
    e = _edge_live()
    if e.empty:
        return e
    row = pd.read_csv(os.path.join(HIST, "card_log.csv"), dtype={"game_id": str}).loc[e.index]
    return e[~publish.is_big_spread(row) & ~publish.before_spread_reset(row)]


def pool() -> pd.DataFrame:
    """Past plays; `live` marks real graded plays, the rest are simulated backtest plays."""
    import publish
    first = publish._season_start() <= LIVE_SINCE
    parts = [f().assign(live=False) for f in (_edge_backtest, _cal_backtest)] if first else []
    for x in (_edge_counted(), _cal_live()):
        if not x.empty:
            parts.append(x[x.start >= LIVE_SINCE].assign(live=True))
    return prepare(parts)


def prepare(parts: list[pd.DataFrame]) -> pd.DataFrame:
    p = pd.concat([x for x in parts if not x.empty], ignore_index=True)
    p["phase"] = p.start.map(phase)
    gaps = {("edge", m): e for m, e in EDGE_GAPS.items()} | {("cal", m): e for m, e in CAL_GAPS.items()}
    p["gbin"] = [_bucket(g, gaps[(mo, mk)]) for g, mo, mk in zip(p.gap, p.model, p.mkt)]
    return p


# -----------------------------------------------------------------------------
# Lookup
# -----------------------------------------------------------------------------
def _key(model, mkt, start, gap, side, size) -> dict:
    gaps = (EDGE_GAPS if model == "edge" else CAL_GAPS)[mkt]
    return {"phase": phase(start), "gbin": _bucket(abs(gap), gaps), "side": side, "size": size}


def _match(d: pd.DataFrame, key: dict, traits: list[str]) -> pd.DataFrame:
    for k in traits:
        d = d[d[k] == key[k]]
    return d


def _span() -> str:
    import publish
    return "this season" if publish._season_start() <= LIVE_SINCE else "since Nov 2026"


def _wl(d: pd.DataFrame) -> tuple[int, int]:
    return int((d.hit > 0).sum()), int((d.hit < 0).sum())


def lookup(P: pd.DataFrame, model: str, mkt: str, start, gap: float, side: str, size: str = "") -> dict | None:
    """The live record on similar plays, or None before any have been graded."""
    key = _key(model, mkt, start, gap, side, size)
    base = P[(P.model == model) & (P.mkt == mkt)]
    graded = base[base.live.astype(bool)]
    order = ["gbin", "size", "side"] if size else ["gbin", "side"]
    while True:
        w, l = _wl(_match(graded, key, order))
        if w + l >= MIN_N or not order:
            break
        order = order[:-1]
    n = w + l
    if not n:
        return None
    prior = 0.5
    if mkt == "TOTAL" and n < FEW:
        bw, bl = _wl(_match(base[~base.live.astype(bool)], key, ["phase"] + order))
        prior = (bw + SHRINK * 0.5) / (bw + bl + SHRINK)
    words = {"gbin": f"{key['gbin']} pt gap",
             "side": {"dog": "underdogs", "fav": "favorites", "over": "overs", "under": "unders"}[side],
             "size": f"{size} spreads"}
    what = ", ".join(words[k] for k in order) or ("all totals" if mkt == "TOTAL" else "all spreads")
    return {"w": w, "l": l, "n": n, "pct": round(w / n, 3), "units": round(w - 1.1 * l, 1),
            "score": round((w + SHRINK * prior) / (n + SHRINK), 4), "match": f"{_span()}, {what}"}


def lookup_mixed(P: pd.DataFrame, model: str, mkt: str, start, gap: float, side: str, size: str = "") -> float:
    """Win % the board showed before SWITCHED: backtest and season pooled, same
    time of year. Kept so trends.py can score those days as they were shown."""
    key = _key(model, mkt, start, gap, side, size)
    base = P[(P.model == model) & (P.mkt == mkt)]
    order = ["phase", "gbin", "size", "side"] if size else ["phase", "gbin", "side"]
    while True:
        m = _match(base, key, order)
        if len(m) >= MIN_N or len(order) <= 2:
            break
        order = order[:-1]
    w, l = _wl(m)
    return round(w / max(w + l, 1), 3)


def attach(edge_plays: list[dict], cal_games: list[dict], P: pd.DataFrame | None = None) -> None:
    """Add `similar` to each Edge play and `ats_similar` / `ou_similar` to Cal's games, in place."""
    P = pool() if P is None else P
    for r in edge_plays:
        if r.get("gap") is None:
            continue
        if r["mkt"] == "SPREAD":
            r["similar"] = lookup(P, "edge", "SPREAD", r["start"], r["gap"],
                                  "dog" if r["line"] > 0 else "fav", _size(r["line"]))
        else:
            r["similar"] = lookup(P, "edge", "TOTAL", r["start"], r["gap"],
                                  "over" if r["side_code"] == "OVER" else "under")
    for g in cal_games:
        m1, m2 = g.get("m1", {}), g.get("m2", {})
        if g.get("ats_play") in ("HOME", "AWAY"):
            pl = g["line"] if g["ats_play"] == "HOME" else -g["line"]
            g["ats_similar"] = lookup(P, "cal", "ATS", g["start"], min(abs(m1["ats"]), abs(m2["ats"])),
                                      "dog" if pl > 0 else "fav", _size(g["line"]))
        if g.get("ou_play") in ("OVER", "UNDER"):
            t2 = m2.get("tot_adj", m2.get("tot"))
            g["ou_similar"] = lookup(P, "cal", "TOTAL", g["start"], min(abs(m1["tot"]), abs(t2)),
                                     "over" if g["ou_play"] == "OVER" else "under")
