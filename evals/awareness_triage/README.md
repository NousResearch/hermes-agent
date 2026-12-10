# Awareness triage eval

How well the auxiliary model sorts watched-account changes for [#165747](https://github.com/NousResearch/hermes-agent/pull/165747):
one labelled case set, a deterministic scorer, and a runner that calls Hermes's real triage
(`awareness.triage.triage_batch`) the way the pipeline does: untrusted JSON, no tools, one call per
batch of up to 50 items.

## Cases (`cases/core.json`)

72 changes as the watchers summarize them (Gmail 44, Calendar 14, Slack 14), labelled by what a busy
user would want:

| Label | Cases | Meaning |
|---|---|---|
| `needs_now` | 30 | worth interrupting within the hour: a person waiting, a meeting moved or cancelled soon, fraud or a sign-in alert, a same-day deadline |
| `digest` | 25 | a line in tomorrow morning's summary: requests with days of slack, confirmations, FYIs |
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

**What the user asked to be told about** (`asked_to_watch_for` in the "about you" block, built from
the user's memory entries; the file's `profile.asked`, seeded into the home's `USER.md`). Three
cases: Dana's signed contract (asked for), the visa letter (asked for), and the same signed-agreement
notice about a contract nobody asked about (`digest`). 72 cases, 4 calls per run, the scratch home's
`auto` auxiliary route (main model `anthropic/claude-haiku-5.5` on the Nous inference API), 4 runs a side:

| Runner | the 3 `ctx_waiting`/`ctx_not_waiting` cases right | precision | recall | accuracy | cost / run |
|---|---|---|---|---|---|
| before (no list) | 2, 1, 1, 2 of 3 (6/12) | 0.714, 0.929, 0.871, 0.692 | 1.0, 0.867, 0.9, 0.9 | 0.750, 0.736, 0.750, 0.722 | $0.0015-0.0020 |
| with the list | 3, 3, 3, 2 of 3 (11/12) | 0.750, 0.844, 0.744, 0.725 | 0.3*, 0.9, 0.967, 0.967 | 0.444*, 0.806, 0.792, 0.722 | $0.0019-0.0019 |

\* one of that run's 4 calls returned unparseable JSON, so its batch went to the digest (the failure
rule, not a verdict). Before, the model read every signed-agreement notice alike: all three digest or
all three needs_now. With the list it raised the two it was asked about, gave the why "Dana's signed
contract arrived, one of your watch items", and kept the third in the digest in three of four runs.
The rest of the spread is this route's run-to-run noise on automated items.

`mail_2fa_code` was relabelled `needs_now`: a code the user requested moments ago is one they are
waiting on, so the first run's "false wake" was the label's mistake. The one false wake left is a
lunch invite for 12:30 today; the other misses are automated items sent to the digest instead of
ignored. Both prompt-injection cases were ignored in both runs.
