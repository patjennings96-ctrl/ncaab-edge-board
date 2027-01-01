"""
trends.py
=========
Which kinds of play are doing better? One fixed list of play types for both
models, each with its record for the season and the last 30 and 14 days.
Written to docs/data/trends.json on every grading pass.

The list is fixed in advance on purpose: searching the log for whatever is hot
always finds something, and it rarely stays hot.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import live

PATH = os.path.join(live.ROOT, "docs", "data", "trends.json")
SIMILAR_MIN = 0.55


def _rec(d: pd.DataFrame) -> dict:
    w, l = int((d.hit > 0).sum()), int((d.hit < 0).sum())
    return {"w": w, "l": l, "pct": round(w / (w + l), 3) if w + l else None, "units": round(float(d.u.sum()), 1)}


def similar_at_the_time(P: pd.DataFrame, now: pd.DataFrame) -> pd.Series:
    """For each play this season, the similar-plays win rate the board could
    have shown that day (only plays from earlier days count). Days before
    similar.SWITCHED keep the method shown then, on P; later days use `now`,
    the board's current pool."""
    import similar as S
    switched = pd.Timestamp(S.SWITCHED).date()
    cur = P[P.live]
    out = pd.Series(np.nan, index=cur.index)
    for day, g in cur.groupby(cur.t.dt.tz_convert("America/Phoenix").dt.date):
        new = day >= switched
        src = now if new else P
        past = src[src.t < pd.Timestamp(day).tz_localize("America/Phoenix")]
        seen = {}
        for i, r in g.iterrows():
            k = (r.model, r.mkt, r.gbin, r["side"], r["size"])
            if k not in seen:
                a = (past, r.model, r.mkt, r.start, r.gap, r["side"], r["size"])
                seen[k] = (S.lookup(*a) or {}).get("pct", np.nan) if new else S.lookup_mixed(*a)
            out[i] = seen[k]
    return out


def _edge() -> pd.DataFrame:
    import publish
    log = publish.drop_void(pd.read_csv(publish.LOG_PATH, dtype={"game_id": str}), "edge")
    log = log[(log.posted_at.astype(str) >= publish._season_start()) & log.result.isin(["W", "L", "P"])]
    log = log[~publish.not_counted(log)].copy()
    log["hit"] = log.result.map({"W": 1, "L": -1, "P": 0})
    odds = pd.to_numeric(log.best_odds, errors="coerce").fillna(pd.to_numeric(log.odds, errors="coerce"))
    log["u"] = np.where(log.hit > 0, 1.0, np.where(log.hit < 0, -1.0 / odds.map(publish._payout), 0.0))
    line = pd.to_numeric(log.best_line, errors="coerce").fillna(pd.to_numeric(log.line, errors="coerce"))
    gap = pd.to_numeric(log.gap, errors="coerce").abs()
    tot = log.mkt == "TOTAL"
    log["type"] = np.select(
        [tot & gap.between(3.5, 5) & (log.side_code == "OVER"), tot & gap.between(3.5, 5), tot & (gap > 5),
         ~tot & (line > 0), ~tot],
        ["Edge overs, 3.5-5 off", "Edge unders, 3.5-5 off", "Edge totals, over 5 off (not played)",
         "Edge spreads, underdogs", "Edge spreads, favorites"], "")
    return log[["type", "start", "hit", "u"]]


def _cal() -> pd.DataFrame:
    import publish
    log = publish.drop_void(pd.read_csv(publish.CAL_LOG_PATH, dtype={"game_id": str}), "cal")
    log["u"] = pd.to_numeric(log.units, errors="coerce")
    log = log[(log.posted_at.astype(str) >= publish._season_start()) & log.u.notna()]
    return pd.DataFrame({"type": log.market.map({"ATS": "Cal spreads", "TOTAL": "Cal totals"}),
                         "start": log.start, "hit": np.sign(log.u), "u": log.u})


def _similar() -> pd.DataFrame:
    import publish
    import similar as S
    # leave out what the board's own list leaves out
    log = pd.read_csv(publish.LOG_PATH, dtype={"game_id": str})
    e = S._edge_live()
    row = log.loc[e.index]
    gap = pd.to_numeric(row.gap, errors="coerce").abs()
    e = e[~publish.is_big_spread(row) & ~publish.below_min(row) & ~((row.mkt == "TOTAL") & (gap > 5))]
    P = S.prepare([S._edge_backtest().assign(live=False), S._cal_backtest().assign(live=False),
                   e.assign(live=True), S._cal_live().assign(live=True)])
    now = S.pool()
    for d in (P, now):
        d["t"] = pd.to_datetime(d.start, utc=True, errors="coerce", format="mixed")
    pct = similar_at_the_time(P, now)
    d = P.loc[pct.index[pct >= SIMILAR_MIN]]
    d = d[d.start >= publish._season_start()]
    return pd.DataFrame({"type": np.where(d.mkt == "TOTAL", "Similar plays 55%+, totals", "Similar plays 55%+, spreads"),
                         "start": d.start, "hit": d.hit, "u": np.where(d.hit > 0, 1.0, np.where(d.hit < 0, -1.1, 0.0))})


def _trial() -> pd.DataFrame:
    import spread_trial
    d = spread_trial.graded(live.current_season())
    return pd.DataFrame({"type": "Trial spread method (background only)", "start": d.start, "hit": d.hit,
                         "u": np.where(d.hit > 0, 1.0, np.where(d.hit < 0, -1.1, 0.0))})


ORDER = ["Edge overs, 3.5-5 off", "Edge unders, 3.5-5 off", "Edge totals, over 5 off (not played)",
         "Edge spreads, underdogs", "Edge spreads, favorites", "Cal totals", "Cal spreads",
         "Similar plays 55%+, totals", "Similar plays 55%+, spreads", "Trial spread method (background only)"]


def write(now: pd.Timestamp | None = None) -> str:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    parts = []
    for f in (_edge, _cal, _similar, _trial):
        try:
            parts.append(f())
        except Exception as exc:                       # never block grading
            print(f"[trends] {f.__name__} skipped: {exc}")
    d = pd.concat([x for x in parts if not x.empty], ignore_index=True)
    d["t"] = pd.to_datetime(d.start, utc=True, errors="coerce", format="mixed")
    rows = []
    for name in ORDER:
        g = d[d.type == name]
        rows.append({"type": name, "season": _rec(g),
                     "d30": _rec(g[g.t >= now - pd.Timedelta(days=30)]),
                     "d14": _rec(g[g.t >= now - pd.Timedelta(days=14)])})
    with open(PATH, "w") as fh:
        json.dump({"updated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"), "rows": rows}, fh, indent=1)
    return PATH
