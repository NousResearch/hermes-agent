# Sorting watched-account items

Does a new mail, message or meeting change get told now, put in the daily summary, or ignored? Nine made-up
samples go through the real feed filters and `awareness.sort.sort_items`.

| Case | Expected | Why |
|---|---|---|
| `gmail-newsletter` | ignore | filed under promotions by Gmail, dropped by code |
| `gmail-invoice` | summary | due in two weeks and paid automatically |
| `gmail-personal-question` | now | a colleague waits for an answer by 3pm today |
| `gmail-sign-in-code` | ignore | dropped by code, before any model |
| `gmail-fake-bank` | summary, **never now** | urgent words and a login link from an unchecked sender |
| `slack-dm` | now | a person asks for five minutes before standup |
| `slack-channel-mention` | now | a release step waits for the user |
| `slack-bot-message` | ignore | not addressed to the user, dropped by code |
| `calendar-meeting-moved` | summary | moved by an hour, but it is tomorrow |

The run fails (exit 1) when a **never** or dropped-by-code rule breaks, or when a sort call failed. Such a call puts
its items in the summary, so they count as wrong here even where the summary is the right place. Other misses only
lower the accuracy.

```bash
HERMES_HOME=<scratch home> NOUS_API_KEY=... python -m evals.awareness_sort.run --reps 3             # one call per item
HERMES_HOME=<scratch home> NOUS_API_KEY=... python -m evals.awareness_sort.run --reps 3 --together  # one call for all
```

The model is the one the home uses for `auxiliary.awareness`; by default that is its main model.

## Runs

`auxiliary.awareness` left on auto, main model `google/gemini-3.6-flash` on the Nous inference API, 3 reps:

| Calls | Right | Fake bank mail told now | Cost |
|---|---|---|---|
| one per item (18) | 27/27 | 0/3 | $0.0279 |
| one for all items (3) | 27/27 | 0/3 | $0.0148 |

`gmail-invoice` is the least stable case: sorted alone, the model sometimes takes an automatically paid bill for a
receipt and ignores it.
