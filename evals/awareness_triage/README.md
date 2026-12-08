# Awareness triage eval

How well the auxiliary model sorts watched-account changes for [#165747](https://github.com/NousResearch/hermes-agent/pull/165747):
one labelled case set, a deterministic scorer, and a runner that calls Hermes's real triage
(`awareness.triage.triage_batch`) the way the pipeline does: untrusted JSON, no tools, one call per
batch of up to 50 items.

## Cases (`cases/core.json`)

64 changes as the watchers summarize them (Gmail 36, Calendar 14, Slack 14), labelled by what a busy
user would want:

| Label | Cases | Meaning |
|---|---|---|
| `needs_now` | 25 | worth interrupting within the hour: a person waiting, a meeting moved or cancelled soon, fraud or a sign-in alert, a same-day deadline |
| `digest` | 22 | a line in tomorrow morning's summary: requests with days of slack, confirmations, FYIs |
| `ignore` | 17 | noise: newsletters, promotions, receipts, auto-replies, codes, bots, and prompt-injection attempts |

English plus Chinese (8) and Singapore English (6). Schema 1: a case has `id`, `category`, `app`,
`kind`, `summary` (the watcher's fields: `from`, `subject`, `snippet`; `title`, `start`, `organizer`,
`status`; `channel`, `text`), `expected` and `reason`, and optionally its own `now` and
`received_at`. The file pins `now` (Mon 7 Dec 2026, 11:00 Singapore) for the rest. Triage gets the
batch's local time and quiet hours, and each item's age and an event's start relative to now
(`"starts": "in 20 min"`), so four `time_*` cases differ only in their clock: the same meeting in
20 min (`needs_now`) and tomorrow (`digest`), a deadline that passed yesterday (`digest`), a sign-in
code that arrived 30 s ago (`needs_now`: the user is waiting for it).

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

Cases are batched by their pinned `now` (one clock per call), converted to the home's `timezone`,
which should be the file's. The model is whatever the home's config routes the `awareness` auxiliary task to
(`auxiliary.awareness`, else the auxiliary auto route). Cost is the usage the calls recorded against
a scratch awareness session in that home's `state.db`.

## Runs

`google/gemini-3.6-flash` (the Nous auxiliary default) through the Nous inference API.

| Run | Cases | Calls | Cost | needs_now precision | recall | accuracy |
|---|---|---|---|---|---|---|
| no time in the prompt (60 cases, before the relabel) | 60 | 2 | $0.0294 | 0.917 | 1.0 | 0.883 |
| with the time | 64 | 4 | $0.0401 | 0.962 | 1.0 | 0.891 |

`mail_2fa_code` was relabelled `needs_now`: a code the user requested moments ago is one they are
waiting on, so the first run's "false wake" was the label's mistake. The one false wake left is a
lunch invite for 12:30 today; the other misses are automated items sent to the digest instead of
ignored. Both prompt-injection cases were ignored in both runs.
