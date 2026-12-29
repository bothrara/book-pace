# book-pace

A hotel revenue manager asks three things every morning. How full will we be? What happens if I change the rate? And where should I look first? This project answers the first
with real bookings, shows why the second cannot be answered from old bookings, and gives the third to an assistant that never does its own arithmetic.

Data: 119,390 real bookings of a city hotel and a resort hotel in Portugal, July 2015 to August 2017
([Antonio, Almeida and Nunes, 2019](https://doi.org/10.1016/j.dib.2018.11.126), CC BY 4.0). Every booking has the day it was made and the day it was cancelled, so
the books can be rebuilt as they stood on any past day.

## 1. How full will we be?

365 nights in two hotels, September 2016 to August 2017. The model is trained again every month and sees only what was known on the day of the forecast.

| Rooms missed, as a share of rooms used | 3 days ahead | 7 | 14 | 28 | 56 |
|---|---|---|---|---|---|
| Same weekday last year | 15.4% | 15.4% | 15.4% | 15.4% | 15.4% |
| Average of the last four weeks | 10.1% | 11.4% | 12.1% | 14.3% | 19.9% |
| Classic pickup: books now, plus what nights like it usually gain | 2.4% | 3.7% | 5.4% | 8.5% | 12.7% |
| **Trees on the booking pace** | **2.2%** | **3.0%** | **3.8%** | **5.2%** | **8.4%** |

Each forecast comes with a range that should hold 8 times out of 10. The model's own ranges held only 67% to 75% of the time. Widened by how far earlier ranges missed, they hold 82% to 84%.

**What was really known that day?** The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) says the values of a booking are those of the day before arrival, not of the day it was made. `deposit_type` is worked out from
payments up to arrival or cancellation, so a model that uses it early looks better than it could be. I do not use it. My model does use the rate and the sales channel, which may have changed after booking.
Without them the error 28 days ahead is 5.3% instead of 5.2%, so the result does not depend on them. The length of stay could also have changed, and that I cannot check.

## 2. What does a higher rate do?

Hotels charge more when they expect to be full, so in old bookings high rates and high demand go together. To see how much that misleads, I simulated a hotel where I know the answer:
1% more on the rate loses 1.5% of bookings. The hotel sees events that the analyst does not. Then I asked four methods, 200 times each.

| | Effect found (truth: -1.5) | So a 10% higher rate changes revenue by (truth: -4.7%) |
|---|---|---|
| Bookings against rate | +0.36 | +13.9% |
| With month, weekday and lead time held fixed | +0.28 | +13.0% |
| Comparing weeks of the same night | -0.17 | +8.2% |
| **Experiment: random steps of 8% up or down for each night and week** | **-1.50** | **-4.6%** |

The first three all recommend raising the rate, and all lose money. The size of the mistake depends on how I built the simulation. The direction does not: it is there whenever the hotel knows something the table does not.

**On the real bookings** the three methods say -0.14 to -0.46 for the city hotel and -0.22 to -0.31 for the resort. I would not set a rate with these numbers. They are what the biased methods give, and the data has a second problem:
it shows the rate only when somebody booked.

**What an experiment would cost in time**, on demand like the simulated one: 90 nights with 10% steps pin the effect down to ±0.33, 30 nights only to ±0.58. With 5% steps, a whole year gives ±0.35.

## 3. Where should I look?

An assistant for questions such as "are we ahead or behind last year for mon 20/02?" or "can we push the 14th up 20%?".

The model only says **what is asked**. Code checks that request, looks it up, adds it up and applies the rate rules (never more than 10%, up only when nearly full, down only when empty and behind last year). If the
request does not pass the checks, a larger model gets one try. If that fails too, the assistant says it did not understand.

160 questions, written by a different model in the words of busy people. They were made after the last change to the assistant.

| | Right | Text read per question |
|---|---|---|
| The whole board and the rules in one prompt, small model | 145 | 4,671 tokens |
| The same, larger model | 159 | 5,425 tokens |
| **This desk, small model** | **160** | **1,897 tokens** |

So the larger model does not need this design to be right. The design makes the small model enough, and makes it impossible for a rate change to break the rules. The one "mistake" of the larger model was a tie, where it named both nights.
The larger model was never needed as a second try in this test, so that path is only covered by unit tests.

One of the questions it must refuse is "how many bookings would we lose if we raised the rate by 5%". Part 2 is the reason.

## Run it

```bash
pip install -e ".[dev]" && pytest -q
python -m pace.forecast            # downloads the data once, about a minute
python -m pace.price               # ten seconds
python -m pace.board               # what each of six mornings looked like
python -m pace.evaluate test 20 2  # needs the Claude Code command line, signed in
```

## Limits

* Two hotels, two years. One year of history makes the first autumn hard: on 10 October 2016 the model expected two weekend nights at the resort 30 rooms too low.
* The size of each hotel is not in the data. I use the most rooms ever used so far.
* Rooms sold is not demand. On a full night nobody knows how many more would have come.
* I wrote the question types, so real questions will go further. Anything outside them is refused, not guessed.

Built with Claude Code.
