"""Rooms sold per night, forecast 3 to 56 days ahead with only what was known on that day."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as Trees

from .data import by_night, load, snapshots

COLS = ["h", "books", "rate", "week_ago", "online", "direct", "group", "offline", "dow", "sin", "cos", "city", "year_ago", "recent", "pickup", "room_left", "holiday_gap"]
START, STOP = pd.Timestamp("2016-09-01"), pd.Timestamp("2017-08-31")


def features(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["dow"], doy = s.night.dt.dayofweek, s.night.dt.dayofyear
    s["sin"], s["cos"], s["city"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365), (s.hotel == "city").astype(int)
    years = [pd.Timestamp(f"{y}-12-28") for y in range(2014, 2019)]
    s["holiday_gap"] = [min(abs((x - y).days) for y in years) for x in s.night]
    f = s.drop_duplicates(["hotel", "night"]).set_index(["hotel", "night"]).final
    look = lambda back: f.reindex(pd.MultiIndex.from_arrays([s.hotel, s.night - pd.to_timedelta(back, "D")])).to_numpy()
    s["year_ago"] = look(364)
    # the last four finished nights with the same weekday, and how many rooms they still gained from h days before
    gain = s.assign(gain=s.final - s.books).set_index(["hotel", "h", "night"]).gain
    rec, pick = [], []
    for w in range(4):
        back = (np.ceil((s.h + 1) / 7) + w) * 7
        rec.append(look(back))
        pick.append(gain.reindex(pd.MultiIndex.from_arrays([s.hotel, s.h, s.night - pd.to_timedelta(back, "D")])).to_numpy())
    s["recent"], s["pickup"] = np.nanmean(rec, 0), np.nanmean(pick, 0)
    # the hotel's size is not in the data: the most rooms ever used before the day of the forecast
    top = f.groupby(level=0).cummax()
    s["size"] = top.reindex(pd.MultiIndex.from_arrays([s.hotel, s.day - pd.Timedelta(days=1)])).to_numpy()
    s["room_left"] = s["size"] - s.books
    return s


def fit(train: pd.DataFrame, **kw) -> Trees:
    return Trees(max_iter=300, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=30, l2_regularization=1.0, random_state=0, **kw).fit(train[COLS], train.final - train.books)


def walk(s: pd.DataFrame, start=START, stop=STOP) -> pd.DataFrame:
    """Refit on the first of every month, on nights that were already over."""
    out: list[pd.DataFrame] = []
    for m in pd.date_range(start - pd.DateOffset(months=5), stop, freq="MS"):
        train = s[(s.night < m) & s["size"].notna()]
        test = s[(s.day >= m) & (s.day < m + pd.offsets.MonthBegin()) & (s.night <= stop) & s["size"].notna()].copy()
        if test.empty:
            continue
        cap = test["size"].to_numpy()
        clip = lambda x: np.clip(x, 0, np.maximum(cap, 1))
        test["trees"] = clip(test.books + fit(train, loss="absolute_error").predict(test[COLS]))
        for q in (0.1, 0.9):
            test[f"raw{int(q * 100)}"] = clip(test.books + fit(train, loss="quantile", quantile=q).predict(test[COLS]))
        # widen the range by how far earlier ranges missed (conformal), using only nights that are over
        past = pd.concat(out) if out else test.iloc[:0]
        past = past[past.night < m]
        miss = np.maximum(past.raw10 - past.final, past.final - past.raw90)
        add = test.h.map({h: max(0.0, float(np.quantile(miss[past.h == h].tail(180), 0.8))) if (past.h == h).sum() > 30 else 0.0 for h in s.h.unique()})
        test["q10"], test["q90"] = clip(test.raw10 - add), clip(test.raw90 + add)
        test["same day last year"] = test.year_ago
        test["average of the last four weeks"] = test.recent
        test["classic pickup"] = clip(test.books + test.pickup)
        out.append(test)
    w = pd.concat(out, ignore_index=True)
    return w[w.night.between(start, stop)].reset_index(drop=True)


METHODS = ["same day last year", "average of the last four weeks", "classic pickup", "trees"]


def main() -> None:
    w = walk(features(snapshots(by_night(load()))))
    err = {m: (w[m] - w.final).abs() for m in METHODS}
    res = {"nights": int(w.night.nunique()), "forecasts": len(w), "error_rooms": {}, "error_share": {}, "by_hotel": {}}
    for m in METHODS:
        res["error_rooms"][m] = {int(h): round(float(err[m][w.h == h].mean()), 1) for h in sorted(w.h.unique())}
        res["error_share"][m] = {int(h): round(float(err[m][w.h == h].sum() / w.final[w.h == h].sum()), 4) for h in sorted(w.h.unique())}
        res["by_hotel"][m] = {k: round(float(err[m][w.hotel == k].sum() / w.final[w.hotel == k].sum()), 4) for k in ("city", "resort")}
    inside = lambda a, b: {int(h): round(float(((w.final >= w[a].round()) & (w.final <= w[b].round()))[w.h == h].mean()), 3) for h in sorted(w.h.unique())}
    res["inside_80_percent_range"], res["before_calibration"] = inside("q10", "q90"), inside("raw10", "raw90")
    Path("results").mkdir(exist_ok=True)
    Path("results/forecast.json").write_text(json.dumps(res, indent=1))
    w[["hotel", "night", "h", "day", "books", "rate", "week_ago", "year_ago", "final", "trees", "q10", "q90", "classic pickup", "size"]].round(2).to_csv("data/walk.csv", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
