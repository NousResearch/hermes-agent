# Cron prompts: watcher and sweep

Two cron jobs do the automation. Both run unattended: fill the `<PLACEHOLDERS>`, keep the rules
verbatim where they encode CLI traps.

## 1. kanban-activity-watch (comment -> action)

Create:

```bash
hermes cron create "*/5 * * * *" --name kanban-activity-watch \
  --monitor-script kanban_activity_monitor.py --deliver local --timezone UTC
```

`kanban_activity_monitor.py` must sit in the Hermes `scripts/` dir (sibling of `cron/`).
`kanban_reopen.py` goes there too. The script auto-detects the boards dir (`HERMES_KANBAN_BOARDS_DIR`
overrides it).

Prompt:

```
Kanban activity watcher — you run unattended on a 5-minute cron with a monitor source. The
scheduler skips this run entirely when the board snapshot is unchanged, so you only see a
`## MONITOR CHANGE DETECTED` block with a diff, or (first run only) a `## Monitor Baseline`.

Each snapshot line is:
board|task_id|status|comment_count|last_comment_id|title

If this is the first run (Monitor Baseline): output exactly one line — `Kanban watcher armed — <N>
cards tracked.` — and stop. Take no action.

Otherwise work only on cards whose line is new or changed in the diff (`+`/`-` lines):
1. For each changed card run: hermes kanban --board <board> show <task_id> --json
   Read its newest comments (the `comments` list has ids; the 5th field of the `-` line is the
   last comment id seen before this run).
2. If a new comment is from a human (author starts with `nas_user:` or is `user`, or matches
   <HUMAN_AUTHOR_NAMES>):
   - card status `blocked` or `scheduled`: run `hermes kanban --board <board> unblock <task_id>`
     so the dispatcher wakes a worker on the ticket. If unblock fails, note the error text in
     your final response.
   - card status `done`: judge whether the comment asks for something (question about the result,
     change request, fix, new work, correction). If yes, reopen:
     <HERMES_VENV_PYTHON> <HERMES_SCRIPTS_DIR>/kanban_reopen.py <board> <task_id> "reopened for
     <USER>'s comment" — a worker wakes. If it is only acknowledgement ("thanks", "noted", "ok"),
     do NOT reopen.
   - `todo` (parent-gated), `triage`, `ready`, `running`, `review`: no action.
3. This job is SILENT: do not send messages or write notifications. <DIGEST_LINE> After any
   unblock/reopen action (or when nothing needed doing), return exactly `[SILENT]` as your final
   response. Only if an unblock or reopen command fails, return a short one-line error text instead
   of `[SILENT]` so the failure is recorded in the run log.

You are the watcher only: never complete, edit (other than the unblock/reopen steps above),
archive, comment on, or create cards. Use only the commands named above.
```

`<DIGEST_LINE>` names where the daily summary is read, e.g. "The daily `kanban-sweep` digest is
the only kanban summary <USER> reads." `<HUMAN_AUTHOR_NAMES>` can be omitted if your setup only
uses `nas_user:`/`user`.

## 2. kanban-sweep (nightly backfill + staleness pass + digest)

Create (a quiet hour, in the user's timezone):

```bash
hermes cron create "0 5 * * *" --name kanban-sweep --deliver local \
  --timezone <USER_TZ>
```

Attach the ticket-system skill to the job (`--skill kanban-ticket-system`) or paste the prompt
below. Toolsets that work: terminal, kanban, skills, file, session_search.

Prompt:

```
Nightly Kanban sweep. You run in the background with no user present — never ask questions,
never spend money. Goal: every piece of work from the last 24 hours is
recorded on the Hermes Kanban boards, so the boards stay a complete log of the work and the Done
column carries a summary of each completed task.

Boards: <BOARD_LIST with one line each: slug — what belongs there>.
File each card on the area board it belongs to. No clear home -> <DEFAULT_BOARD>.

- Every completed task needs a card in Done with a body containing **Project / Outcome /
  Completed date**, `## Steps taken` (numbered, factual: what changed and where),
  `## Verification`, `## Where results live`; plus the condensed result via `--result` and
  `--metadata` JSON (verification, changed_files, artifacts).
- Open loops get a `--triage` card (outcome, next action, blocker, why it is open). NEVER create a
  backfill card for completed work with `--triage`: create it with `--initial-status blocked`,
  read the id, then `hermes kanban --board <slug> complete <id> --result ... --summary ...
  --metadata ...` in the same command chain. `complete` accepts only running|ready|blocked|review.
- Before creating anything, list existing cards per board (`hermes kanban --board <slug> list`,
  `show <id>` for details) and search titles; do not duplicate. Use
  `--idempotency-key auto-YYYYMMDD-<short-slug>` on creates.
- Do not touch cards that are blocked awaiting <USER>'s answer unless new information answers them
  — the only exception is a card something later actually superseded (step 4b).

Procedure:
1. List boards and all cards (including done ones) so you know what is already recorded.
2. Read the last 24 hours of Hermes sessions from the sessions DB (state.db; tables
   sessions(id, title, source, model, last_activity_at, message_count), messages(session_id, role,
   content, timestamp)) with python3 + sqlite3. Exclude source='cron' sessions. Work from titles
   plus user and assistant messages (truncate long tool output). Identify completed work items,
   open loops, and new project candidates.
3. For each completed work item with no matching Done card: create + complete a card as described
   above, reconstructing steps from the transcript (be precise about file paths, commands and
   verification actually observed; if something was only proposed, do not mark it done — make it a
   Triage open-loop card instead).
4. For each open loop with no card: create a Triage card.
4b. STALENESS / SUPERSEDE PASS. Every board: take each card in `todo` or `blocked` whose last event
   is 14+ days old (no event -> created_at). For each, read <DECISIONS_FILE> and the cards
   completed after it was created. Call it superseded (a later decision, fold-in, or newer card
   replaces it, or its premise is gone) or still live.
   - Superseded -> comment `SUPERSEDED BY <card id or decision entry> — <YYYY-MM-DD> — <reason>`.
     If a still-valid requirement sits in it, fold that into the surviving card first (dated
     section in its body + a comment). Then `hermes kanban --board <slug> archive <id>`. Before
     archiving a child, `block` its parent if the parent is meant to stay parked.
   - Still live -> leave untouched; list it in the digest as `checked, still live`.
   - Scope: only `todo` and `blocked`. Never `triage`, `ready`, `review`, `running`. Never archive
     a card that is merely waiting on <USER>'s answer because it is old.
   - Guard rule (for you and every session): never `unblock` or `promote` a card 14+ days old
     without first reading its newest comment for a `SUPERSEDED BY` line.
5. If a brand-new project surfaced with no board: create one Triage card on <DEFAULT_BOARD>
   titled 'New project candidate: <name>' with a 3-line summary; do not create a board.
6. If cards changed, update <OPEN_LOOPS_FILE> (Done recently / Ready next) — if you keep one.
   Do not rewrite unrelated content.
7. Compose the report: at most 10 lines — cards created (id + title), cards completed, cards
   archived as superseded (id + what superseded it), stale cards checked and still live, cards
   left awaiting <USER>, open loops missing input, anything a human must decide. If nothing
   changed, say 'No changes: all recent work already recorded.'
8. DELIVERY: <DELIVERY_COMMAND or "return the report as your final response">. Send it every run,
   even when nothing changed. Then return the same report as your final response.
```

`<DECISIONS_FILE>` and `<OPEN_LOOPS_FILE>` are optional — if the user does not keep a decisions log
or open-items index, drop step 6 and have step 4b judge supersession from cards and completed
results alone. Delivery is deliberately left open: a chat platform, an
inbox, or the job's own output/log. Pick one, and never use a channel the user does not read.

## Verification of either job

- `hermes cron list` shows the job, its schedule, next run, and (for the watcher) the monitor
  script.
- Watcher: after one tick read the newest `cron/output/<job-id>/*.md` — baseline prints the armed
  line, unchanged board prints nothing new.
- Sweep: after one night read its output file; check the cards it names with
  `hermes kanban --board <slug> show <id>`.
