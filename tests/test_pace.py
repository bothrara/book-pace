import json

import numpy as np
import pandas as pd
import pytest

from pace import desk as dk
from pace.data import NEVER, by_night, on_books, snapshots
from pace.price import estimates, simulate

D = pd.Timestamp


def bookings() -> pd.DataFrame:
    rows = [("city", D("2017-03-01"), 2, D("2017-02-01"), NEVER, True, 100.0, "online", "A"),
            ("city", D("2017-03-01"), 1, D("2017-02-10"), D("2017-02-20"), False, 90.0, "direct", "A"),
            ("city", D("2017-03-02"), 1, D("2017-02-27"), NEVER, True, 120.0, "group", "A"),
            ("city", D("2017-01-01"), 1, D("2016-12-01"), NEVER, True, 80.0, "online", "A"),
            ("city", D("2017-03-10"), 1, D("2017-03-01"), NEVER, True, 80.0, "online", "A")]
    return pd.DataFrame(rows, columns=["hotel", "arrive", "nights", "booked", "gone", "kept", "rate", "segment", "room"])


def test_a_stay_counts_on_every_night():
    n = by_night(bookings())
    assert (n.night == D("2017-03-02")).sum() == 2


@pytest.mark.parametrize("day,rooms", [("2017-02-05", 1), ("2017-02-15", 2), ("2017-02-20", 1), ("2017-02-28", 1)])
def test_books_are_what_was_known_that_day(day, rooms):
    n = by_night(bookings())
    assert (on_books(n, D(day)).night == D("2017-03-01")).sum() == rooms


def test_later_bookings_do_not_change_an_earlier_snapshot():
    b = bookings()
    late = b.iloc[[0]].assign(booked=D("2017-02-27"))
    key = lambda x: snapshots(by_night(x), (7,)).set_index("night").books[D("2017-03-01")]
    assert key(b) == key(pd.concat([b, late], ignore_index=True)) == 1


def test_experiment_finds_the_planted_effect_and_plain_regression_does_not():
    e = estimates(simulate(np.random.default_rng(1), swing=0.10))
    assert abs(e["experiment"][0] + 1.5) < 0.3
    assert e["bookings against rate"][0] > 0


def test_without_hidden_demand_the_same_night_comparison_is_right():
    rng = np.random.default_rng(3)
    d = simulate(rng, swing=0.10)
    d["log_rate"] = rng.normal(0, 0.1, len(d))
    d["q"] = rng.poisson(np.exp(1.5 + 0.02 * (d.night % 7) - 1.5 * d.log_rate))
    assert abs(estimates(d)["weeks of the same night"][0] + 1.5) < 0.2


def board() -> pd.DataFrame:
    n = pd.date_range("2017-03-02", periods=4)
    return pd.DataFrame({"day": D("2017-03-01"), "hotel": "city", "night": n, "books": [200, 100, 80, 150], "gained": [5, -2, 0, 3],
                         "last_year": [180, 120, 60, 150], "rate": [110.5, 90, 80, 95], "forecast": [98, 60, 60, 80], "size": 100})


@pytest.mark.parametrize("night,percent,change", [("2017-03-02", 20, 10), ("2017-03-02", 4, 4), ("2017-03-02", -5, 0), ("2017-03-03", -15, -10), ("2017-03-04", -5, 0), ("2017-03-05", 5, 0)])
def test_rate_rules(night, percent, change):
    b = board()
    q = dk.check({"kind": "rate_change", "hotel": "city", "from": night, "to": night, "percent": percent}, b)
    assert dk.answer(q, b) == change


@pytest.mark.parametrize("q", [{"kind": "guess"}, {"kind": "books", "hotel": "airport", "from": "2017-03-02"}, {"kind": "books", "hotel": "city", "from": "2018-01-01"},
                               {"kind": "books", "hotel": "city", "from": "2017-03-02", "to": "2017-03-04"}, {"kind": "rate_change", "hotel": "city", "from": "2017-03-02"}, {"kind": "books", "hotel": "city"}])
def test_requests_that_make_no_sense_are_refused(q):
    with pytest.raises(dk.Bad):
        dk.check(q, board())


def test_larger_model_is_used_only_after_a_failed_check(monkeypatch):
    used = []

    def fake(system, prompt, model):
        used.append(model)
        return json.dumps({"kind": "books", "hotel": "city", "from": "2017-03-02" if model == dk.LARGE else "2019-01-01", "to": None})
    monkeypatch.setattr(dk, "ask", fake)
    r = dk.desk("how full is thursday", board())
    assert used == [dk.SMALL, dk.LARGE] and r["answer"] == 200


def test_it_says_so_when_no_model_understands(monkeypatch):
    monkeypatch.setattr(dk, "ask", lambda *a: "no idea")
    assert dk.desk("?", board())["answer"] == "not understood"
