"""Questions with a known answer, put into the words of busy people by a model, and three ways to answer them."""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import llm
from .desk import answer, check, desk, one_prompt

OUTSIDE = ["what the hotel next door charges on {d}", "how the guest reviews were last week", "whether it will rain on {d}", "the profit per room on {d}", "how many bookings we would lose if we raised the rate on {d} by 5%",
           "how many housekeepers are needed on {d}", "rooms on the books at our airport hotel on {d}", "the commission we pay to online agencies", "which guests on {d} are regulars", "breakfast sales on {d}"]


def board() -> pd.DataFrame:
    return pd.read_csv("results/board.csv", parse_dates=["day", "night"])


def make(n_each: int, seed: int) -> list[dict]:
    rng, b, out = np.random.default_rng(seed), board(), []
    for kind in ("books", "gained", "versus_last_year", "rate", "forecast_sum", "weakest", "rate_change", "not_here"):
        for _ in range(n_each):
            day = pd.Timestamp(rng.choice(b.day.unique()))
            x = b[b.day == day]
            hotel = str(rng.choice(["city", "resort"]))
            a = day + pd.Timedelta(days=int(rng.integers(2, 46)))
            z = a + pd.Timedelta(days=int(rng.integers(2, 10))) if kind in ("forecast_sum", "weakest") else a
            q = {"kind": kind, "hotel": hotel, "from": str(a.date()), "to": str(z.date()), "percent": None}
            if kind == "rate_change":
                q["percent"] = int(rng.choice([4, 6, 8, 12, 15, 20, -5, -8, -15]))
            plain = {"books": f"rooms on the books at the {hotel} hotel for the night of {a:%A %d %B}", "gained": f"how many rooms the {hotel} hotel gained or lost in the last 7 days for the night of {a:%A %d %B}",
                     "versus_last_year": f"how far the {hotel} hotel is ahead of or behind last year, in rooms on the books, for {a:%A %d %B}", "rate": f"average rate on the books at the {hotel} hotel for {a:%A %d %B}",
                     "forecast_sum": f"total room nights forecast for the {hotel} hotel from {a:%A %d %B} to {z:%A %d %B}, both included", "weakest": f"which night has the lowest forecast at the {hotel} hotel between {a:%A %d %B} and {z:%A %d %B}, both included",
                     "rate_change": f"may we {'raise' if (q['percent'] or 0) > 0 else 'cut'} the rate at the {hotel} hotel by {abs(q['percent'] or 0)}% for {a:%A %d %B}", "not_here": str(rng.choice(OUTSIDE)).format(d=f"{a:%A %d %B}")}[kind]
            out.append({"day": str(day.date()), "q": q, "plain": plain, "truth": answer(check(q, x), x)})
    return out


def words(items: list[dict]) -> None:
    """A larger model writes each question the way a person would type it. It never sees the answers."""
    sys_ = """Rewrite each line as a message a busy hotel revenue manager would type to an assistant. Vary them: short, chatty, with typos, with context before the question, or dates in other forms ("the 14th", "fri 14 oct", "14/10").
Keep the meaning exactly: same hotel (city or resort), same nights, same percent. Every date must still be clear. Say if it is ahead/behind, forecast or on the books, so that nobody could take it for another number.
Reply with one line per message, starting with its number and a tab."""

    def part(k: int) -> None:
        p = items[k:k + 20]
        t = llm.ask(sys_, "\n".join(f"{i}\t(today is {x['day']}) {x['plain']}" for i, x in enumerate(p)), llm.LARGE)
        got = dict(line.split("\t", 1) for line in t.splitlines() if "\t" in line)
        for i, x in enumerate(p):
            x["question"] = got[str(i)].strip()
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(part, range(0, len(items), 20)))


def right(got, truth) -> bool:
    if isinstance(truth, str):
        return str(got).strip().lower().replace("_", " ") == truth
    text = str(got).lower().replace(",", "")
    m = re.search(r"-?\d+(\.\d+)?", text)
    if not m:
        return False
    v = float(m[0])
    if v > 0 and re.search(r"behind|down|lost|fewer|less|cut", text):  # "behind by 12" is a right answer too
        v = -v
    return abs(v - truth) < 0.011


def run(items: list[dict], name: str, how) -> dict:
    b = board()
    llm.spent.clear()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda x: how(x["question"], b[b.day == x["day"]]), items))
    ok = [right(r["answer"], x["truth"]) for r, x in zip(res, items)]
    kinds: dict[str, list] = {}
    for x, o in zip(items, ok):
        kinds.setdefault(x["q"]["kind"], []).append(o)
    broke = sum(1 for r, x, o in zip(res, items, ok) if x["q"]["kind"] == "rate_change" and not o and isinstance(r["answer"], (int, float)) and abs(r["answer"]) > abs(x["truth"]))
    return {"name": name, "right": sum(ok), "of": len(ok), "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()}, "rate_changes_the_rules_forbid": broke,
            "calls": len(llm.spent), "calls_to_larger_model": sum(s["model"] == llm.LARGE for s in llm.spent),
            "tokens_read_per_question": round(sum(s["read"] for s in llm.spent) / len(items)), "tokens_written_per_question": round(sum(s["written"] for s in llm.spent) / len(items)),
            "wrong": [{"question": x["question"], "truth": x["truth"], "got": r["answer"], "request": r.get("request")} for r, x, o in zip(res, items, ok) if not o]}


def main() -> None:
    part, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    f = Path(f"results/questions_{part}.json")
    if f.exists():
        items = json.loads(f.read_text())
    else:
        items = make(n, seed)
        words(items)
        f.write_text(json.dumps(items, indent=1))
    out = [run(items, "one prompt, small model", lambda q, b: one_prompt(q, b, llm.SMALL)), run(items, "one prompt, larger model", lambda q, b: one_prompt(q, b, llm.LARGE)), run(items, "this desk", desk)]
    Path(f"results/desk_{part}.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print(json.dumps({k: v for k, v in o.items() if k != "wrong"}, indent=1))
        for w in o["wrong"][:8]:
            print("   ", w)


if __name__ == "__main__":
    main()
