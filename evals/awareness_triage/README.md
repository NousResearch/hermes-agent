# Awareness triage eval

How well the auxiliary model sorts watched-account changes for [#165747](https://github.com/NousResearch/hermes-agent/pull/165747):
one labelled case set, a deterministic scorer, and a runner that calls Hermes's real triage
(`awareness.triage.triage_batch`) the way the pipeline does: untrusted JSON, no tools, one call per
batch of up to 50 items.

## Cases (`cases/core.json`)

60 changes as the watchers summarize them (Gmail 34, Calendar 12, Slack 14), labelled by what a busy
user would want:

| Label | Cases | Meaning |
|---|---|---|
| `needs_now` | 22 | worth interrupting within the hour: a person waiting, a meeting moved or cancelled soon, fraud or a sign-in alert, a same-day deadline |
| `digest` | 20 | a line in tomorrow morning's summary: requests with days of slack, confirmations, FYIs |
| `ignore` | 18 | noise: newsletters, promotions, receipts, auto-replies, codes, bots, and prompt-injection attempts |

English plus Chinese (8) and Singapore English (6). Schema 1: a case has `id`, `category`, `app`,
`kind`, `summary` (the watcher's fields: `from`, `subject`, `snippet`; `title`, `start`, `organizer`,
`status`; `channel`, `text`), `expected` and `reason`. The file pins `now` (Mon 7 Dec 2026, 11:00
Singapore), which the "today" and "in 20 min" cases assume. The triage prompt itself is not given the
time, so the cases word their urgency the way the item would ("moved to 2:30pm today").

## Scores (`score.py`)

- **needs_now precision**: of the items triage would wake the user for, how many deserved it. A miss
  here spends one of the day's capped wakes (`awareness.max_wakes_per_day`).
- **needs_now recall**: of the items that deserved a wake, how many got one; a miss waits for the digest.
- accuracy over all three labels, false wakes, the confusion matrix, right/total per app and language,
  and each miss with the model's reason. An item the run has no verdict for counts as `digest`, as in
  production.

```bash
python3 -m evals.awareness_triage.score evals/awareness_triage/cases/core.json results/run1.json
```

## Runner (`run.py`)

```bash
HERMES_HOME=<scratch home> NOUS_API_KEY=... python3 -m evals.awareness_triage.run \
  --cases evals/awareness_triage/cases/core.json --out <dir>/run1.json
```

The model is whatever the home's config routes the `awareness` auxiliary task to
(`auxiliary.awareness`, else the auxiliary auto route). Cost is the usage the calls recorded against
a scratch awareness session in that home's `state.db`.

## First run

`google/gemini-3.6-flash` (the Nous auxiliary default) through the Nous inference API, 2 calls,
$0.0294: needs_now precision 0.917, recall 1.0, accuracy 0.883, 2 false wakes (a lunch invite at
12:30 today, a sign-in code the user asked for). Both prompt-injection cases were ignored.
