"""Answers a revenue manager's question about the board. The model only says what is asked. Code looks it up, does the sums and applies the rate rules."""
from __future__ import annotations

import json

import pandas as pd

from .llm import LARGE, SMALL, ask, last_json

KINDS = {
    "books": "rooms on the books for one night",
    "gained": "rooms gained (or lost) in the last 7 days for one night",
    "versus_last_year": "rooms on the books for one night, minus the same weekday last year at the same distance",
    "rate": "average rate on the books for one night",
    "forecast_sum": "room nights forecast over several nights, first and last included",
    "weakest": "the night with the lowest forecast in a range of nights",
    "rate_change": "whether the rate of one night may go up or down by some percent",
    "not_here": "anything the board cannot answer: competitors, reviews, weather, staff, profit, other hotels, nights outside the board, what guests would do if the rate changed",
}
RULES = """A rate may go up only if the forecast is at least 95% of the hotel's size. It may go down only if the forecast is below 70% of the size and the books are behind last year.
One change is never more than 10%, whatever is asked for. If the rule does not allow it, the change is 0."""
SYSTEM = f"""You read questions of a hotel revenue manager and say what is asked for. You do not answer them.
The board has two hotels, "city" and "resort", and one row per night for the next 56 nights.
Reply with one JSON object: {{"kind": ..., "hotel": "city" or "resort", "from": "YYYY-MM-DD", "to": "YYYY-MM-DD", "percent": number or null}}
Kinds:
""" + "\n".join(f"- {k}: {v}" for k, v in KINDS.items()) + """
For one night, "from" and "to" are the same. "percent" is only for rate_change: positive for up, negative for down.
A weekend is Friday and Saturday night. A week is Monday to Sunday. For not_here only "kind" is needed."""


class Bad(ValueError):
    pass


def check(q: dict, board: pd.DataFrame) -> dict:
    """A request is only used if every part of it makes sense on this board."""
    if q.get("kind") not in KINDS:
        raise Bad("unknown kind")
    if q["kind"] == "not_here":
        return {"kind": "not_here"}
    if q.get("hotel") not in ("city", "resort"):
        raise Bad("which hotel?")
    try:
        a, b = pd.Timestamp(q["from"]), pd.Timestamp(q.get("to") or q["from"])
    except (KeyError, ValueError, TypeError) as e:
        raise Bad("no date") from e
    if a > b or a < board.night.min() or b > board.night.max():
        raise Bad("night outside the board")
    if q["kind"] not in ("forecast_sum", "weakest") and a != b:
        raise Bad("one night expected")
    if q["kind"] == "rate_change" and not isinstance(q.get("percent"), (int, float)):
        raise Bad("no percent")
    return {**q, "from": a, "to": b}


def allowed(row: pd.Series, percent: float) -> float:
    full = row.forecast / row["size"]
    if percent > 0 and full >= 0.95:
        return min(percent, 10)
    if percent < 0 and full < 0.70 and row.books < row.last_year:
        return max(percent, -10)
    return 0


def answer(q: dict, board: pd.DataFrame):
    """The number or date asked for, from a checked request."""
    if q["kind"] == "not_here":
        return "not here"
    r = board[(board.hotel == q["hotel"]) & board.night.between(q["from"], q["to"])]
    one = r.iloc[0]
    if q["kind"] == "forecast_sum":
        return int(r.forecast.sum())
    if q["kind"] == "weakest":
        return str(r.loc[r.forecast.idxmin()].night.date())
    if q["kind"] == "versus_last_year":
        return int(one.books - one.last_year)
    if q["kind"] == "rate_change":
        return allowed(one, q["percent"])
    return float(one.rate) if q["kind"] == "rate" else int(one[q["kind"]])


def desk(question: str, board: pd.DataFrame, models=(SMALL, LARGE)) -> dict:
    """The small model first. The larger one is used only when the request does not pass the checks."""
    day = board.day.iloc[0]
    prompt = f"Today is {day:%A, %Y-%m-%d}. The board runs from {board.night.min():%Y-%m-%d} to {board.night.max():%Y-%m-%d}.\n\nQuestion: {question}"
    why = ""
    for m in models:
        try:
            q = check(last_json(ask(SYSTEM, prompt + (f"\n\nAn earlier reading failed: {why}." if why else ""), m)), board)
            return {"answer": answer(q, board), "request": {k: str(v) for k, v in q.items()}, "model": m}
        except (Bad, ValueError, json.JSONDecodeError) as e:
            why = str(e)
    return {"answer": "not understood", "request": None, "model": models[-1], "why": why}


def one_prompt(question: str, board: pd.DataFrame, model: str) -> dict:
    """The simple way: the whole board, the rules and the question in one prompt."""
    day = board.day.iloc[0]
    system = f"""You answer questions of a hotel revenue manager from the table below. Think step by step, then end with one JSON object: {{"answer": ...}}
The answer is a plain number (negative for fewer, behind or down), a date as "YYYY-MM-DD", or "not here" when the table cannot answer it.
Columns: books = rooms booked now, gained = change of books in 7 days, last_year = books for the same weekday last year at the same distance, rate = average rate on the books, forecast = expected rooms used, size = rooms of the hotel.
Difference to last year is books minus last_year. A weekend is Friday and Saturday night. A week is Monday to Sunday.
For a question about changing the rate, the answer is the percent allowed (negative for down). {RULES}"""
    table = board.assign(weekday=board.night.dt.strftime("%a"), night=board.night.dt.strftime("%Y-%m-%d")).drop(columns="day").to_csv(index=False)
    try:
        a = last_json(ask(system, f"Today is {day:%A, %Y-%m-%d}.\n\n{table}\nQuestion: {question}", model)).get("answer")
    except ValueError:
        a = None
    return {"answer": a, "model": model}
