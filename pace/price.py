"""What does one percent more on the rate do to bookings? A test of four ways to answer, on demand with a known answer,
and then the three that need no experiment on the real bookings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load

TRUTH = -1.5
WEEKS = 9


def simulate(rng: np.random.Generator, nights: int = 365, swing: float = 0.0, truth: float = TRUTH) -> pd.DataFrame:
    """New bookings per arrival night and week before arrival. The hotel sees part of the demand and prices with it, as real hotels do.
    `swing` adds a random step up or down to the rate, drawn for each night and week: the experiment."""
    i, k = np.meshgrid(np.arange(nights), np.arange(WEEKS), indexing="ij")
    season = 0.5 * np.sin(2 * np.pi * i / 365) + 0.25 * np.isin(i % 7, (4, 5))
    event = rng.normal(0, 0.4, nights)[i]          # a fair, a concert: the hotel knows, the analyst does not
    wave = rng.normal(0, 0.25, (nights, WEEKS))    # weeks when more people search for that night
    lead = np.log(np.array([9, 7, 5.5, 4.5, 3.5, 3, 2.5, 2, 1.8]))[k]
    log_rate = 0.5 * season + 0.5 * event + 0.4 * wave + rng.normal(0, 0.05, (nights, WEEKS))
    step = rng.choice([-swing, swing], (nights, WEEKS)) if swing else np.zeros((nights, WEEKS))
    log_rate = log_rate + np.log1p(step)
    q = rng.poisson(np.exp(lead + season + event + wave + truth * log_rate))
    return pd.DataFrame({"night": i.ravel(), "week": k.ravel(), "month": (i.ravel() // 30.5).astype(int), "dow": i.ravel() % 7,
                         "log_rate": log_rate.ravel(), "step": np.log1p(step).ravel(), "q": q.ravel()})


def poisson(y: np.ndarray, x: np.ndarray, groups: np.ndarray, offset: np.ndarray | None = None) -> tuple[float, float]:
    """Poisson regression. Returns the first coefficient and its standard error, with errors that may be related within a night."""
    off = np.zeros(len(y)) if offset is None else offset
    b = np.linalg.lstsq(x, np.log(y + 0.5) - off, rcond=None)[0]
    for _ in range(50):
        mu = np.exp(np.clip(x @ b + off, -20, 20))
        h = x.T @ (x * mu[:, None]) + 1e-8 * np.eye(x.shape[1])
        d = np.linalg.solve(h, x.T @ (y - mu))
        b = b + d
        if np.abs(d).max() < 1e-7:
            break
    score = x * (y - np.exp(np.clip(x @ b + off, -20, 20)))[:, None]
    s = np.zeros((groups.max() + 1, x.shape[1]))
    np.add.at(s, groups, score)
    v = np.linalg.solve(h, np.linalg.solve(h, s.T @ s).T)
    return float(b[0]), float(np.sqrt(v[0, 0]))


def dummies(*cols) -> np.ndarray:
    return np.column_stack([np.ones(len(cols[0]))] + [pd.get_dummies(c, drop_first=True).to_numpy(float) for c in cols])


def within_night(d: pd.DataFrame) -> tuple[float, float]:
    """Compare weeks of the same night only. The night effects are solved for exactly in each step, so no huge matrix is needed."""
    g = pd.factorize(d.night)[0]
    x = np.column_stack([d.log_rate] + [pd.get_dummies(d.week, drop_first=True).to_numpy(float)])
    y, n = d.q.to_numpy(float), g.max() + 1
    total = np.bincount(g, y, n)
    b = np.zeros(x.shape[1])
    for _ in range(60):
        e = np.exp(x @ b)
        mu = e * (total / np.bincount(g, e, n))[g]
        mean = np.stack([np.bincount(g, mu * c, n) for c in x.T], 1) / np.maximum(np.bincount(g, mu, n), 1e-12)[:, None]
        z = x - mean[g]
        h = z.T @ (z * mu[:, None])
        step = np.linalg.solve(h, z.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    s = np.zeros((n, x.shape[1]))
    np.add.at(s, g, z * (y - mu)[:, None])
    v = np.linalg.solve(h, np.linalg.solve(h, s.T @ s).T)
    return float(b[0]), float(np.sqrt(v[0, 0]))


def estimates(d: pd.DataFrame) -> dict[str, tuple[float, float]]:
    g, y, p = pd.factorize(d.night)[0], d.q.to_numpy(float), d.log_rate.to_numpy()[:, None]
    out = {"bookings against rate": poisson(y, np.hstack([p, np.ones_like(p)]), g),
           "with month, weekday and lead time": poisson(y, np.hstack([p, dummies(d.month, d.dow, d.week)]), g),
           "weeks of the same night": within_night(d)}
    if d.get("step") is not None and d.step.abs().max() > 0:
        out["experiment"] = poisson(y, np.hstack([d.step.to_numpy()[:, None], dummies(d.month, d.dow, d.week)]), g)
    return out


def real(b: pd.DataFrame, hotel: str) -> pd.DataFrame:
    """Online bookings of the standard room. The rate of a week is the average of what was booked, which is a limit: a week without a booking has no rate."""
    x = b[(b.hotel == hotel) & (b.segment == "online") & (b.room == "A") & b.rate.between(20, 400)].copy()
    x["week"] = (x.arrive - x.booked).dt.days // 7
    x = x[x.week < WEEKS]
    g = x.groupby(["arrive", "week"]).agg(q=("rate", "size"), rate=("rate", "mean")).reset_index()
    return pd.DataFrame({"night": pd.factorize(g.arrive)[0], "week": g.week, "month": g.arrive.dt.year * 12 + g.arrive.dt.month, "dow": g.arrive.dt.dayofweek, "log_rate": np.log(g.rate / 100), "q": g.q})


def main(runs: int = 200) -> None:
    rng = np.random.default_rng(7)
    got: dict[str, list] = {}
    for _ in range(runs):
        for m, e in estimates(simulate(rng, swing=0.08)).items():
            got.setdefault(m, []).append(e)
    res: dict = {"truth": TRUTH, "runs": runs, "planted": {}}
    for m, e in got.items():
        a = np.array(e)
        res["planted"][m] = {"mean": round(a[:, 0].mean(), 2), "lowest": round(a[:, 0].min(), 2), "highest": round(a[:, 0].max(), 2),
                             "truth_inside_95": round(float((np.abs(a[:, 0] - TRUTH) < 1.96 * a[:, 1]).mean()), 3),
                             "says_a_10_percent_higher_rate_changes_revenue_by": round(float(1.1 ** (1 + a[:, 0].mean()) - 1), 3)}
    res["truth_for_revenue"] = round(1.1 ** (1 + TRUTH) - 1, 3)
    res["experiment_error_by_size"] = {}
    for nights in (30, 90, 180, 365):
        for swing in (0.05, 0.10):
            a = np.array([estimates(simulate(rng, nights, swing))["experiment"] for _ in range(60)])
            res["experiment_error_by_size"][f"{nights} nights, {int(swing * 100)}% steps"] = round(float(1.96 * a[:, 1].mean()), 2)
    b = load()
    res["real"] = {h: {m: [round(v, 2), round(1.96 * s, 2)] for m, (v, s) in estimates(real(b, h)).items()} for h in ("city", "resort")}
    Path("results").mkdir(exist_ok=True)
    Path("results/price.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
