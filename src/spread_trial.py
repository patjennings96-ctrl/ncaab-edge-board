"""
spread_trial.py
===============
A second way to pick spreads, on trial: tracked in the background, never bet
and not shown as plays.

The Edge Board predicts the margin and bets where it disagrees with the line.
In Nov-Dec, both last season and this one, the line was right when they
disagreed. This starts from the line instead and predicts how far the result
will land from it, using things the line may underweight: who is missing
(lineup adjustment), rebounding, turnovers and free throws, rest, recent form,
and whether a team's last game was away.

The weights in data/spread_trial.json were fit on last season only and are
frozen, so every game this season is a fair test. Check before the trial went
live, against DraftKings closing lines: this season through Dec 29 it was
379-298 (56.0%), but predicting each month from the others across both seasons
gave 53.0%, close to the 52.4% needed to break even. Hence a trial.

Log: data/history/spread_trial_<season>.csv, the last pre-tip row per game.
`value` = predicted home cover margin; a pick needs |value| >= min_value.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import live

WEIGHTS = os.path.join(live.ROOT, "data", "spread_trial.json")
LOG = os.path.join(live.ROOT, "data", "history", "spread_trial_{season}.csv")
STATS = ["tov", "otov", "ftr", "oftr", "orb", "oorb"]


def team_games(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per team per finished game, oldest first."""
    q = raw.dropna(subset=["home_score", "away_score"]).copy()
    q["date"] = pd.to_datetime(q["date"])
    poss = (q.h_fga - q.h_oreb + q.h_tov + .475 * q.h_fta + q.a_fga - q.a_oreb + q.a_tov + .475 * q.a_fta) / 2
    parts = []
    for s, o, tid, sc, oc in (("h", "a", "home_id", "home_score", "away_score"),
                              ("a", "h", "away_id", "away_score", "home_score")):
        parts.append(pd.DataFrame({
            "game_id": q.game_id.astype(str), "date": q.date, "team": q[tid].astype(str), "home": int(s == "h"),
            "tov": q[s + "_tov"] / poss, "otov": q[o + "_tov"] / poss,
            "ftr": q[s + "_fta"] / q[s + "_fga"], "oftr": q[o + "_fta"] / q[o + "_fga"],
            "orb": q[s + "_oreb"] / q[s + "_fga"], "oorb": q[o + "_oreb"] / q[o + "_fga"],
            "mar": q[sc] - q[oc]}))
    return pd.concat(parts).sort_values(["team", "date", "game_id"])


def team_state(tg: pd.DataFrame) -> dict:
    """team -> its traits going into the next game."""
    out = {}
    for t, g in tg.groupby("team"):
        n = len(g)
        s = {"last": g.date.iloc[-1], "away_prev": int(g.home.iloc[-1] == 0)}
        for c in STATS:
            s[c] = float(g[c].mean()) if g[c].notna().sum() >= 3 else np.nan
        s["form"] = float(g.mar.iloc[-3:].mean() - g.mar.mean()) if n >= 3 else np.nan
        out[t] = s
    return out


def features(games: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """games: home, away, start, neutral, spread_home, margin (Edge, with
    lineups), lineup, m1, m2 (Cal's margins)."""
    st = team_state(team_games(raw))
    empty = {"last": pd.NaT, "away_prev": 0, "form": np.nan, **{c: np.nan for c in STATS}}
    rows = []
    for r in games.itertuples(index=False):
        h, a = st.get(str(r.home), empty), st.get(str(r.away), empty)
        day = pd.to_datetime(r.start, utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
        rest = lambda s: 8.0 if pd.isna(s["last"]) else float(min((day - s["last"]).days, 8))
        line = float(r.spread_home)
        rows.append({"edge": r.margin + line, "lu": r.lineup, "c1": r.m1 + line, "c2": r.m2 + line,
                     "homeg": 0.0 if bool(r.neutral) else 1.0, "line_": line,
                     "big": np.sign(line) * max(abs(line) - 15, 0.0),
                     "x_rest": rest(h) - rest(a), "x_form": h["form"] - a["form"],
                     "x_away_prev": h["away_prev"] - a["away_prev"],
                     **{f"x_s_{c}": h[c] - a[c] for c in STATS}})
    return pd.DataFrame(rows, index=games.index)


def value(f: pd.DataFrame) -> pd.Series:
    with open(WEIGHTS) as fh:
        w = json.load(fh)["features"]
    return sum(p["weight"] * (f[c].astype(float).fillna(0.0) - p["mean"]) / p["sd"] for c, p in w.items())


def log_run(preds: pd.DataFrame, priced: pd.DataFrame, slate: pd.DataFrame, raw: pd.DataFrame, season: int) -> int:
    """Price every untipped game both models rated and keep the last pre-tip row."""
    if preds is None or preds.empty or priced is None or priced.empty:
        return 0
    p = preds.dropna(subset=["spread_home"]).copy()
    p["game_id"] = p["game_id"].astype(str)
    c = priced.assign(game_id=priced["game_id"].astype(str)).drop_duplicates("game_id").set_index("game_id")
    neutral = slate.assign(game_id=slate["game_id"].astype(str)).drop_duplicates("game_id").set_index("game_id")["neutral"]
    p = p[p.game_id.isin(c.index)].reset_index(drop=True)
    if p.empty:
        return 0
    g = pd.DataFrame({"game_id": p.game_id, "start": p.start.astype(str), "home": p.home.astype(str),
                      "away": p.away.astype(str), "neutral": p.game_id.map(neutral).fillna(False).astype(bool),
                      "spread_home": p.spread_home.astype(float), "margin": p.pred_margin.astype(float),
                      "lineup": (p["lineup_margin_adj"] if "lineup_margin_adj" in p else 0.0),
                      "m1": p.game_id.map(c.m1_home - c.m1_away), "m2": p.game_id.map(c.m2_home - c.m2_away)})
    g["value"] = value(features(g, raw)).round(3)
    now = pd.Timestamp.now(tz="UTC")
    g["logged_at"] = now.strftime("%Y-%m-%dT%H:%MZ")
    new = g[["game_id", "start", "home", "away", "spread_home", "value", "logged_at"]]
    path = LOG.format(season=season)
    if os.path.exists(path):
        old = pd.read_csv(path, dtype={"game_id": str, "home": str, "away": str})
        started = pd.to_datetime(old["start"], utc=True, errors="coerce") <= now
        old = old[started | ~old["game_id"].isin(new["game_id"])]
        new = pd.concat([old, new[~new["game_id"].isin(old["game_id"])]], ignore_index=True)
    new.to_csv(path, index=False)
    return len(g)


def graded(season: int) -> pd.DataFrame:
    """Finished picks: start, hit (1 win, -1 loss, 0 push) at the logged line."""
    path = LOG.format(season=season)
    cols = ["start", "hit"]
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    with open(WEIGHTS) as fh:
        need = json.load(fh)["min_value"]
    d = pd.read_csv(path, dtype={"game_id": str, "home": str})
    d = d[d["value"].abs() >= need]
    g = live.load_games(season).drop_duplicates("game_id")
    d = d.merge(g[["game_id", "home_id", "home_score", "away_score"]], on="game_id").dropna(subset=["home_score"])
    m = np.where(d.home == d.home_id, 1, -1) * (d.home_score - d.away_score)
    d["hit"] = np.sign((m + d.spread_home) * np.sign(d["value"])).astype(int)
    return d[cols]
