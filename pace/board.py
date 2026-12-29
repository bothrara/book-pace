"""The board a revenue manager sees on one morning: the next 56 nights of both hotels. Built only from what was known that day."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import by_night, load, snapshots
from .forecast import COLS, features, fit

DAYS = ["2016-10-10", "2016-12-05", "2017-02-13", "2017-04-03", "2017-05-22", "2017-06-26"]


def build(days=DAYS) -> pd.DataFrame:
    s = features(snapshots(by_night(load()), horizons=range(1, 57)))
    books = s.set_index(["hotel", "h", "night"]).books
    out = []
    for d in map(pd.Timestamp, days):
        t = s[(s.day == d)].copy()
        m = fit(s[(s.night < d) & s["size"].notna()], loss="absolute_error")
        t["forecast"] = np.clip(t.books + m.predict(t[COLS]), 0, t["size"]).round().astype(int)
        t["last_year"] = books.reindex(pd.MultiIndex.from_arrays([t.hotel, t.h, t.night - pd.Timedelta(days=364)])).to_numpy()
        t["gained"] = t.books - t.week_ago
        out.append(t)
    b = pd.concat(out)[["day", "hotel", "night", "books", "gained", "last_year", "rate", "forecast", "size"]]
    b["rate"] = b.rate.round(2)
    return b.astype({"books": int, "gained": int, "last_year": int, "size": int}).sort_values(["day", "hotel", "night"])


if __name__ == "__main__":
    b = build()
    b.to_csv("results/board.csv", index=False)
    print(b.groupby("day").size(), b.sample(8, random_state=1).to_string())
