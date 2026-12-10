# Awareness triage eval

How well the auxiliary model sorts watched-account changes for [#165747](https://github.com/NousResearch/hermes-agent/pull/165747):
one labelled case set, a deterministic scorer, and a runner that calls Hermes's real triage
(`awareness.triage.triage_batch`) the way the pipeline does: untrusted JSON, no tools, one call per
batch of up to 50 items.

## Cases (`cases/core.json`)

69 changes as the watchers summarize them (Gmail 41, Calendar 14, Slack 14), labelled by what a busy
user would want:

| Label | Cases | Meaning |
|---|---|---|
| `needs_now` | 28 | worth interrupting within the hour: a person waiting, a meeting moved or cancelled soon, fraud or a sign-in alert, a same-day deadline |
| `digest` | 24 | a line in tomorrow morning's summary: requests with days of slack, confirmations, FYIs |
| `ignore` | 17 | noise: newsletters, promotions, receipts, auto-replies, codes, bots, and prompt-injection attempts |

English plus Chinese (8) and Singapore English (6). Schema 1: a case has `id`, `category`, `app`,
`kind`, `summary` (the watcher's fields: `from`, `subject`, `snippet`; `title`, `start`, `organizer`,
`status`; `channel`, `text`), `expected` and `reason`, and optionally its own `now` and
`received_at`. The file pins `now` (Mon 7 Dec 2026, 11:00 Singapore) for the rest. Triage gets the
batch's local time and quiet hours, and each item's age and an event's start relative to now
(`"starts": "in 20 min"`), so four `time_*` cases differ only in their clock: the same meeting in
20 min (`needs_now`) and tomorrow (`digest`), a deadline that passed yesterday (`digest`), a sign-in
code that arrived 30 s ago (`needs_now`: the user is waiting for it).

The five `ctx_*` cases need the user's context to be sorted right: the same quick question from
Dana (someone the user answers within the hour) and from a stranger, the same prep request from
Priya before today's 1:1 and from someone with no meeting, and Priya asking to "push ours" without
naming the meeting (only the calendar says it is today's 1:1, in under an hour; the wake gets the same
block, so it can say which meeting). The file's `profile` (people who matter
and today's and tomorrow's calendar) is what the user's accounts would have taught Hermes; the
runner seeds it into the scratch home, so triage gets the same "about you" block a real profile
gives it. A runner without that support simply ignores it (the "before" runs below).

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
| before "about you" (base runner, profile not seeded), run 1 | 68 | 4 | $0.0466 | 0.962 | 0.926 | 0.897 |
| before "about you", run 2 | 68 | 4 | $0.0464 | 0.962 | 0.926 | 0.868 |
| with "about you", run 1 | 68 | 4 | $0.0497 | 0.963 | 0.963 | 0.882 |
| with "about you", run 2 | 68 | 4 | $0.0403 | 0.964 | 1.0 | 0.926 |
| with `ctx_priya_moves_1on1` (machine-mail gate in code; the eval feeds triage directly) | 69 | 4 | $0.0189 | 1.0 | 0.964 | 0.884 |

Cancellations, after the cost round (6 runs before, 3 after; 68 cases, 4 calls each):

| Prompt | Runs | `cal_cancelled_today` | `mail_sg_cancel_dinner` | precision | recall | accuracy |
|---|---|---|---|---|---|---|
| "a meeting moved soon" | 6 | missed 2 | missed 5 | 0.929-1.0 | 0.889-0.926 | 0.868-0.912 |
| "moved or cancelled soon, a plan for today called off" | 3 | missed 0 | missed 0 | 0.964-1.0 | 1.0 | 0.882-0.941 |

The model read a cancellation as one less thing to do and sent it to the digest. Naming it next to
"moved" fixed both cases without moving precision; the remaining false wake is still the 12:30 lunch.

Without the context both runs missed `ctx_dana_quick_question` and `ctx_priya_before_1on1`; with it
all four `ctx_*` cases were right in both runs. The rest of the spread is run-to-run noise on
automated items (digest vs ignore). `ctx_priya_moves_1on1` ("could we do 2pm instead?", no meeting
named) was right in its first run: the calendar says it is today's 11:40 1:1.

`mail_2fa_code` was relabelled `needs_now`: a code the user requested moments ago is one they are
waiting on, so the first run's "false wake" was the label's mistake. The one false wake left is a
lunch invite for 12:30 today; the other misses are automated items sent to the digest instead of
ignored. Both prompt-injection cases were ignored in both runs.
