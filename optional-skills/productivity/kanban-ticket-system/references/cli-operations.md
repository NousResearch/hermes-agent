# Hermes Kanban CLI operations

Commands and traps for running boards from the terminal or from `execute_code`. `hermes kanban
--help` lists subcommands; the flags below are the ones that matter in practice. Everything here
was observed against a live Hermes gateway dispatcher.

## Board scoping

`--board` is a global flag and goes BEFORE the subcommand:

```bash
hermes kanban boards list          # slug, name, counts; dot marks the active board
hermes kanban --board <slug> list
hermes kanban --board <slug> create "Title" --body-file body.md --assignee default --priority 3 --created-by hermes
```

`hermes kanban board ...` is not a command (it is `boards`). Creating a board does not switch the
active board, so keep passing `--board` (or `boards switch <slug>`). An empty list on the wrong
board is silent, not an error. The `kanban_*` tools default to the ACTIVE board when `board=` is
omitted: a task id from another board returns "task not found" on reads and "unknown task" on
writes; `kanban_create(parents=[...])` with a parent on another board fails "unknown parent
task(s)". Pass `board=<slug>` explicitly once more than one board exists.

Boards are per Hermes kanban home (`~/.hermes/kanban/boards/<slug>/kanban.db`, override
`HERMES_KANBAN_HOME`) and shared across profiles by design — every profile/agent sees the same
boards; `--assignee` picks which profile executes a card.

## create: what to pass

- The **title is the positional argument** (there is no `--title`). Flags: `--body`,
  `--body-file <path|->`, `--assignee <profile>`, `--initial-status {blocked,running}`, `--triage`,
  `--parent <id>` (see the parent-edge warning below), `--priority <int>` (higher first),
  `--idempotency-key`, `--created-by`, `--model`/`--provider`, `--max-runtime`, `--json`.
- `--body-file -` (stdin) or a scratch `.md` file avoids shell quoting problems with newlines and
  backticks. From Python, build argv as a list (`subprocess.run([...])`) and pass text via `input=`.
- `--idempotency-key <board>-<card-id>`: a retried create returns the existing task, not a duplicate.
- `--json` prints the created task. **A card with no parents is created `ready` — which is live**:
  the dispatcher claims it within about a minute and spawns a worker. For notes-for-later or ideas
  use `--triage` or `--initial-status blocked`. Triage is queued for the specifier and the
  auto-decomposer can rewrite a triage card into a parent in `todo` with subtask cards that are
  dispatched within the same minute — check a triage card a few minutes after capturing it (with
  `kanban.auto_decompose` off it stays parked until `promote`/`decompose`).
- A card with `--parent` waits in `todo` until the parent is done.

## Done cards and backfills

`hermes kanban complete <id>` accepts only `running|ready|blocked|review` — `triage` and `todo` are
refused. To backfill completed work: create with `--initial-status blocked` and complete
immediately (never `--triage`, never in `ready`); put `--idempotency-key` on the create. If the
card was already claimed, `complete <id> --force` closes the live worker's run.

Pass `--result`/`--summary` (condensed outcome + steps) and `--metadata` JSON (`verification`,
`changed_files`, `artifacts`); `hermes kanban edit <id> --result ...` fixes text on a done card.

Card body template for completed work: see SKILL.md ("Card bodies"). Keep the past tense so a later
worker reading the card as a brief does not redo it.

## Editing an existing card body

`hermes kanban edit <id> --body "..."` REPLACES the whole body. Fetch first
(`hermes kanban --board <slug> show <id> --json`, key `task.body`), append/replace in code, write
back — never retype a body from memory or an earlier transcript view. `--body-file` applies only to
`create`; for long text on `edit`/`comment` pass a single argv element via subprocess.

## Cancelling, archiving, folding a card into another

When the user says to close, cancel or set aside an item:

1. **Pick the surviving home first.** If a related open card can carry the requirement, fold it
   there: dated section in its body (`## Folded in <date> — <requirement>` plus a "do not reopen
   <old approach> unless <condition>" line) and a comment.
2. **Comment the reason and pointer on every card being closed** — comments survive archive; an
   uncommented archive looks unexplained later.
3. **Archive, don't complete or promote.** `hermes kanban --board <slug> archive <id>` works on
   `todo`/`blocked`. `complete` refuses those; `promote` moves to `ready`, which dispatches.
4. **Park the parent before archiving its children.** Archiving the last open child of a parent
   promotes the parent from `todo` to `ready` — also live. `hermes kanban --board <slug> block
   <parent_id> "<reason>" --kind needs_input` first (reason is positional; there is no `--reason`),
   then archive, then re-verify with `list`.
5. **Verify:** `list --status archived --json` contains every id and the active `list` contains none.

## Superseded cards (nightly sweep, step 4b)

Old `todo`/`blocked` cards never dispatch and never clean themselves up. The sweep checks every
`todo`/`blocked` card 14+ days old (last event older than 14 days; no event -> `created_at`) against
later decisions and completed cards:

- superseded -> comment `SUPERSEDED BY <card id or decision/record> — <YYYY-MM-DD> — <reason>`,
  fold any still-valid requirement into the surviving card, then `archive` (block the parent first
  if archiving its last open child);
- still live -> untouched, named in the digest;
- NEVER archive a card merely because it is old while it waits on a human answer;
- guard rule for every session: before `unblock` or `promote` on a card 14+ days old, read its
  newest comment for a `SUPERSEDED BY` line.

## Parent edge direction (auto-decomposed cards)

The CLI's parent edge is the PREREQUISITE direction. After a card is decomposed, the root sits in
`todo` with its subtask cards listed as `parents:`. To add a new scope item under the root: create
the new card plain (no `--parent`), then link it as a prerequisite of the root —
`hermes kanban --board <slug> link <new-id> <root-id>` (tool:
`kanban_link(parent_id=<new-id>, child_id=<root-id>)`). `create --parent <root-id>` is the reverse
edge and deadlocks the pair.

If follow-up work must wait behind an in-flight rollout, gate it the same way (link parent =
active card, child = new card).

## Comments, unblocking, waking work

- `hermes kanban --board <slug> comment <id> "..."` only appends to the thread: it does not change
  status, does not unblock, does not wake a worker. The dispatcher spawns only for `ready` cards.
- To wake work from a card: `hermes kanban --board <slug> unblock <id>` (blocked/scheduled ->
  `ready`, or `todo` while parents are open); the dispatcher spawns a worker within about a minute
  and that worker reads the full comment thread.
- `promote` moves `todo`/`blocked` -> `ready`; `unblock` handles `blocked`/`scheduled`.
- Human vs agent authors: Webapp comments are `nas_user:<uuid>`; CLI comments default to `user`
  (or `$HERMES_PROFILE`); agent comments are `default`, `hermes`, `auto-decomposer`, … Simulate a
  human comment in a test with `--author "nas_user:test"`.
- Done cards: reopen only when the comment asks for something; there is no CLI reopen verb — use
  `scripts/kanban_reopen.py` (below).
- A blocked card answered out-of-band in chat: comment the answer verbatim on the card, complete it
  (completion accepts `blocked`), and remove any one-off nudge cron the worker scheduled for it.

## Reopen helper (no CLI verb)

`hermes kanban` has no reopen/unarchive for `done` cards (`unblock` handles `blocked`/`scheduled`,
`promote` handles `todo`/`blocked`, `complete` handles `running|ready|blocked|review`). Then the
dashboard's direct status write (`_set_status_direct` in the Kanban dashboard plugin) is the model:

```
<hermes-venv>/python scripts/kanban_reopen.py <board> <task_id> "<reason>"
```

It sets status -> `ready` (or `todo` when a parent is unfinished), records a `status` event,
demotes/re-gates dependent children (`invalidate_descendants_for_parent_reopen`) and calls
`recompute_ready` so the dispatcher wakes a worker. Run it with the Hermes venv interpreter (system
`python3` usually cannot import `hermes_cli`).

## Push notifications (what Hermes sends on its own)

- Desktop/Webapp Kanban plugin: toast/OS notification for terminal events only (`completed`,
  `blocked`, `gave_up`, `crashed`, `timed_out`, `block_loop_detected`) while the app/page is open.
- Gateway subscriptions (`hermes kanban notify-subscribe <id> --platform … --chat-id …
  --delivery-mode notify|notify+wake|wake`): kinds include `completed`, `blocked`, `status`,
  `archived`, `unblocked`, `review_requested` — **`commented` is not in that set and no config adds
  it**. Subscriptions never fire for comments; that is why the watcher cron exists.
- Cards created from a gateway chat (`/kanban create` on Telegram/Discord/…) or from a
  Desktop/Webapp chat (via the `kanban_*` tools) are auto-subscribed and wake that same chat on a
  terminal event — a synthetic `[kanban] Task …` turn injected into the session.

## Monitor-script watcher pattern

- `hermes cron create "<schedule>" --name <job> --monitor-script <file.py> --deliver local
  --timezone UTC` (`--monitor-script` cannot be combined with `--no-agent`; the script lives under
  the Hermes `scripts/` dir, sibling of `cron/`).
- The script prints a deterministic snapshot (sorted lines, no timestamps). Unchanged output hash ->
  the agent is skipped entirely (free idle). Any status edit, new comment or new card changes a
  line -> the scheduler injects `## MONITOR CHANGE DETECTED` plus a diff into the job prompt and
  runs the agent, whose reply becomes the job output.
- The first run always fires as `## Monitor Baseline (first run)` — the prompt must handle both.
- Prompt contract that works: baseline -> exactly one "watcher armed — <N> cards tracked." line;
  diff -> handle only changed lines; human comment on `blocked`/`scheduled` -> `unblock`; human
  comment on `done` -> reopen only if it asks for something; otherwise return `[SILENT]`; never
  complete, edit, archive, comment on or create cards; only a failed action gets an error line.
- Verify after enabling: wait for a tick, read the newest `cron/output/<job-id>/*.md`; an
  end-to-end test card can be created `--initial-status blocked` (never enters `ready`, no worker),
  commented with `--author nas_user:test`, then watched for unblock -> completion; archive it after.

## Inspecting boards directly (no sqlite3 CLI needed)

Read a board read-only through Python's `sqlite3` module at
`<kanban home>/boards/<slug>/kanban.db` (tables `tasks`, `task_comments`, `task_events`,
`task_runs`, `task_attachments`). Handy before creating cards: `select id,title,status,assignee,
priority,created_by from tasks order by rowid desc limit 20` shows local conventions.
Common liveness query for a blocked card:

```sql
select kind from task_events where task_id=? and kind in ('blocked','unblocked') order by id desc limit 1
```

## Moving cards between boards (no CLI verb — copy the rows)

Each board is its own SQLite DB. To split a board: create the new board, back up the source DB, pick
a card set **closed under dependency edges** (every `task_links` row has both ends in the set), copy
rows into the target DB preserving ids exactly (`tasks`, `task_comments`, `task_events`, `task_runs`,
`task_attachments`, `kanban_notify_subs`, plus internal `task_links`), raise `sqlite_sequence` after
explicit-id inserts, move `boards/<old>/{workspaces,attachments}/<task_id>/` and rewrite
`workspace_path`/`stored_path`, then delete the source rows after verifying. Moved `blocked` cards
can be quietly promoted by `recompute_ready` (it skips only a *sticky* block) — after a move,
re-check each moved `blocked` card and re-block it if it flipped. Delete records only after the
target verifies. Record the split wherever decisions are recorded.

## Worker model and cost

- A worker runs the assignee profile's default model unless the card pins `--model` + `--provider`;
  delegation model tiers do not route kanban workers.
- Each worker is a long tool loop (tens of API calls; peaks into the hundreds). Every tool result
  re-enters context: cache-read tokens are cheap, uncached input and output dominate. Per-session
  cost is cents; a busy day is a few dollars — workload, not a loop.
- There is no per-card API/$ budget; `max_in_progress` is only a concurrency cap. `--max-runtime`
  per card is the blunt time cap for risky cards. Hard stops come from loop guardrails
  (same-failure / no-progress limits), not from budgets.
- Escalation: a stuck worker should ask (prepared question + what it tried + its lean) rather than
  grind. If the answer belongs to the user or crosses the worker boundary, block the card with
  `kanban_block(kind="needs_input")` and the exact question — never an empty question.

## Verification before reporting

`hermes kanban --board <slug> list` for every board touched: confirm expected count and titles,
and that untouched boards are unchanged. For cancellation/fold-in also check `--status archived
--json` and `show <surviving-id> --json`. Tell a user watching the Webapp to refresh — the view does
not live-push CLI edits.
