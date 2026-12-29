"""Bookings as they were known on any past day."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv"
FILE = Path(__file__).parent.parent / "data" / "hotels.csv"
NEVER = pd.Timestamp("2100-01-01")
SEGMENT = {"Online TA": "online", "Direct": "direct", "Groups": "group", "Offline TA/TO": "offline"}


def load(path: Path = FILE) -> pd.DataFrame:
    """One row per booking, with only the fields that are known when it is made, plus the day it was cancelled."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    d = pd.read_csv(path)
    arrive = pd.to_datetime(d.arrival_date_year.astype(str) + "-" + d.arrival_date_month + "-" + d.arrival_date_day_of_month.astype(str), format="%Y-%B-%d")
    b = pd.DataFrame({
        "hotel": d.hotel.str.replace(" Hotel", "").str.lower(),
        "arrive": arrive,
        "nights": d.stays_in_weekend_nights + d.stays_in_week_nights,
        "booked": arrive - pd.to_timedelta(d.lead_time, "D"),
        "gone": pd.to_datetime(d.reservation_status_date).where(d.is_canceled == 1, NEVER),
        "kept": d.is_canceled == 0,
        "rate": d.adr,
        "segment": d.market_segment.map(SEGMENT).fillna("other"),
        "room": d.reserved_room_type,
    })
    return b[(b.nights > 0) & (b.rate >= 0) & (b.rate < 1000)].reset_index(drop=True)


def by_night(b: pd.DataFrame) -> pd.DataFrame:
    """One row per booking and night of the stay. Nights that the data does not cover from the start are dropped."""
    r = b.loc[b.index.repeat(b.nights)]
    r = r.assign(night=r.arrive + pd.to_timedelta(r.groupby(level=0).cumcount(), "D")).reset_index(drop=True)
    return r[(r.night >= b.arrive.min() + pd.Timedelta(days=14)) & (r.night <= b.arrive.max())]


def on_books(n: pd.DataFrame, day) -> pd.DataFrame:
    """Rows that were booked and not yet cancelled at the end of `day` (one date, or one per row)."""
    return n[(n.booked <= day) & (n.gone > day)]


def final(n: pd.DataFrame) -> pd.Series:
    """Rooms really used, by hotel and night."""
    return n[n.kept].groupby(["hotel", "night"]).size()


def snapshots(n: pd.DataFrame, horizons=(3, 7, 14, 28, 56)) -> pd.DataFrame:
    """What was on the books h days before each night, and what became of it."""
    end = final(n)
    idx = pd.MultiIndex.from_product([sorted(n.hotel.unique()), pd.date_range(n.night.min(), n.night.max())], names=["hotel", "night"])
    end = end.reindex(idx, fill_value=0)
    out = []
    for h in horizons:
        day = n.night - pd.Timedelta(days=h)
        k = on_books(n, day)
        week = on_books(n, day - pd.Timedelta(days=7))
        g = k.groupby(["hotel", "night"])
        s = pd.DataFrame({"books": g.size(), "rate": g.rate.mean()}).reindex(idx)
        s["books"] = s.books.fillna(0)
        s["week_ago"] = week.groupby(["hotel", "night"]).size().reindex(idx, fill_value=0)
        for seg in ("online", "direct", "group", "offline"):
            s[seg] = k[k.segment == seg].groupby(["hotel", "night"]).size().reindex(idx, fill_value=0)
        s["h"] = h
        s["final"] = end
        out.append(s.reset_index())
    s = pd.concat(out, ignore_index=True)
    s["day"] = s.night - pd.to_timedelta(s.h, "D")
    first = n.booked.min()
    return s[s.day >= first].reset_index(drop=True)
