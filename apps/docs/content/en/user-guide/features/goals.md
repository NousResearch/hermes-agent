---
sidebar_position: 16
title: "Persistent Goals"
description: "Set a standing goal and let Hermes keep working across turns until it's done. Our take on the Ralph loop."
---

# Persistent Goals (`/goal`)

`/goal` gives Hermes a standing objective that survives across turns. After every turn a lightweight judge model checks whether the goal is satisfied by the assistant's last response. If not, Hermes automatically feeds a continuation prompt back into the same session and keeps working — until the goal is achieved, you pause or clear it, or the turn budget runs out.

It's our take on the **Ralph loop**, directly inspired by [Codex CLI 0.128.0's `/goal`](https://github.com/openai/codex) by Eric Traut (OpenAI). The core idea — keep a goal alive across turns and don't stop until it's achieved — is theirs. The implementation here is independent and adapted to Hermes' architecture.

## When to use it

Use `/goal` for tasks where you want Hermes to iterate on its own without you re-prompting every turn:

- "Fix every lint error in `src/` and verify `ruff check` passes"
- "Port feature X from repo Y, including tests, and get CI green"
- "Investigate why session IDs sometimes drift on mid-run compression and write up a report"
- "Build a small CLI to rename files by their EXIF dates, then test it against the photos/ folder"

Tasks where the agent does one turn and stops don't need `/goal`. Tasks where *you'd otherwise have to say "keep going" three times* are where this shines.

## Goals vs Kanban: which one do I want?

`/goal` and [Kanban](./kanban) both keep Hermes working without you re-prompting, so it's tempting to assume one flows into the other. It doesn't — the boundary is sharp:

- **`/goal` is single-session.** The loop feeds continuation prompts back into *this* conversation until the judge says done. Setting a goal never creates a kanban card, never assigns work to another agent, and never fans out. There is no handoff to the board, implicit or otherwise.
- **Kanban is a board of many tasks.** Each card is dispatched to its own worker process with its own session. Cards, dependencies, assignees, and handoffs live on the board — not in `/goal`.
- **The overlap is deliberate, and small.** A kanban card created with `--goal` runs the same Ralph-style continuation engine as `/goal` — but *inside that one card's worker session*. It borrows the engine, not the board. See [Goal-mode cards](./kanban#goal-mode-cards---goal).

| You want | Reach for |
|---|---|
| Keep iterating on one task in this chat until it's done | `/goal <text>` |
| Many independent tasks, with dependencies, handoffs, or multiple agents | [Kanban](./kanban) — `hermes kanban create …` |
| One card on the board that should keep iterating until its acceptance criteria are met | A kanban card with `--goal` |

:::note
If you want work on the board, put it there yourself (`hermes kanban create …`) — `/goal` won't do it for you. The reverse is also true: pausing, resuming, or clearing a goal in this chat never creates, claims, or moves a kanban card.
:::

## Keeping goals without running them: `hermes goals`

`/goal` starts work the moment you set it. When you only want to *keep* an objective (something you are working toward over weeks, an idea you have not committed to, the milestones of a bigger plan), use `hermes goals`. It is a list kept per agent: nothing in it calls a model, schedules a job or starts a `/goal` loop.

```bash
hermes goals add "Run a spring marathon" --intent "Finish under 4h"   # track only
hermes goals add "Run a 10k" --parent g-12fa505c                      # a milestone
hermes goals list                                                     # goals, milestones, roll-up counts
hermes goals show g-12fa505c                                          # intent, milestones, linked chats, history
```

| Command | What it does |
|---|---|
| `add <title> [--intent] [--parent <id>]` | Track a goal (or a milestone of one). Each record gets a stable id such as `g-12fa505c`; a unique prefix is enough wherever an id is asked for. |
| `edit <id> [--title] [--intent] [--expect-revision N]` | Change the title or intent. With `--expect-revision`, refuses when someone else changed it first. |
| `pause` / `activate` / `done <id>` | Set one record's own status. Milestones and sibling goals keep theirs. |
| `retire <id> [--reason]` / `restore <id>` | Archive a goal you are no longer pursuing, with the reason and date, and bring it back later with the status it had. History and chat links are kept. |
| `nest <id> --under <id>` / `--top` | Move a goal under another goal, or back to the top level. Moving a goal under its own milestone is refused. |
| `move <id> --to N \| --up \| --down \| --first \| --last [--expect-order a,b,c]` | Rank a goal among its siblings. With `--expect-order` (the order you last saw), a reorder someone else made first is refused (exit 3) and the current order is printed; title and status edits never conflict with a reorder. |
| `rank [--parent <id>]` | Reorder with the keyboard: ↑/↓ select, Space picks a goal up and drops it, q leaves. Each move shows at once and is saved with the order on screen as its version; if another terminal changed the order meanwhile, the move is not saved and the screen reloads the stored order (with any new titles). |
| `link <id> <ref> [--owned]` / `unlink <id> <ref>` | Link work toward this goal: a chat id, `report:<path>`, `card:<task id>` (a kanban card on the current board, or `card:<board>/<task id>`) or `job:<id>` (a scheduled job). `--owned` says the item was created for this goal. Linking, pausing, retiring or restoring never starts, resumes or pauses a chat's `/goal` loop. Start one with `/goal` in the chat. |
| `show <id> [--history]` | Intent, milestones, progress, every linked item with its current state, and recent updates. |
| `progress <id> [--add <outcome> --key K --date YYYY-MM-DD] [--retract K \| --reinstate K]` | Record a confirmed outcome, or correct one that did not hold up. |
| `brief <id> [report:<path>]` | Print a linked report: the one you name, else the next readable one. |
| `retire <id> --pause-owned` / `resolve <id> <ref> --pause \| --detach \| --delete` | Deal with the work a retired goal leaves behind (see below). |
| `propose <title> --origin <who> [--evidence]` | Save a tentative idea with where it came from (you, or an installed plugin). Ideas are listed apart (`list --ideas`) and never mix into your goals. |
| `promote <id>` | Make an idea one of your goals, keeping its id, origin and evidence. Running it again changes nothing. |
| `list [--all] [--ideas] [--json]` | Goals in your order with milestones nested and counted by status; `--all` includes retired ones. |

The list lives in `goals/portfolio.db` under the agent's home, so every chat, terminal and process of that agent sees the same goals, and other agents (profiles) keep their own.

### Linked work, progress and briefings

A goal stores **references** to work, never copies of it. When you link something, Hermes checks that it belongs to this agent: the chat is in its sessions, the card is on the board you name (or the current one; the link keeps that board, so switching boards later does not change which card it shows), the job is in its schedule, the report is a file you can read. Each time you `show` the goal, every item is read again from where it lives. A report whose permissions you have since revoked shows as `unavailable: no access`, never as remembered text, and a card shows its board's current status. **Recent updates** merge the goal's own history with the latest real change of each linked item: a card's newest event, a job's creation, pause or last run, a report's modification time, a chat's last `/goal` turn.

`show` keeps **progress** separate from **activity**. Progress counts milestones marked done and outcomes you recorded with `progress --add`. Activity is the number of `/goal` turns spent in linked chats. Ten turns that went nowhere leave progress at zero. An outcome recorded twice under the same `--key` (by you, or by a script re-running) counts once. `--retract` takes back an outcome that did not hold up without deleting it, and `show --history` lists every underlying event. A `--date` that is not a real day (`2026-02-30`) is refused before anything is recorded.

Linked reports double as **briefings**. `hermes goals brief <id>` prints the report you name, or else the first one you have not opened yet (newest link first). If that report has been deleted, the next readable one opens instead. If a report exists but cannot be read (permission denied), it stops with an error and marks nothing as read. A report counts as opened only after it was actually read.

### Retiring a goal and the work it leaves behind

`show` lists each linked item as **owned** (linked with `--owned`: created for this goal) or **linked** (merely related), and names any other goal that links the same item. Retiring changes nothing in that work unless you ask:

```bash
hermes goals retire g-12fa505c --reason "moved flat" --pause-owned
```

`--pause-owned` pauses only scheduled jobs owned by this goal that no other live goal links. Shared jobs, merely linked items, reports and chats are left as they are, and each one is listed with the reason. Use `resolve` for one item at a time: `--detach` anything (the item stays), `--pause` a job or `--delete` a job or report. Pausing and deleting apply only to work created for this goal, and are refused while another live goal links the same item (a report reached by another path, such as `notes/../plan.md` or a symlink, counts as the same file). The check and the write happen in one step: a `link` or `restore` from another terminal that would share the item waits until the pause or delete is recorded, and then sees it. If a write fails (the job was already removed, or the job store or file could not be saved), the other items are still handled, the command exits non-zero and `show` keeps listing the failure on that link until a later action succeeds.

## Quick start

```
/goal Fix every failing test in tests/hermes_cli/ and make sure scripts/run_tests.sh passes for that directory
```

What you'll see:

1. **Goal accepted** — `⊙ Goal set (250-turn budget): <your goal>`
2. **Turn 1 runs** — Hermes starts working as if you'd sent the goal as a normal message.
3. **Judge runs** — after the turn, the judge model decides `done`, `continue`, `needs_user`, or `blocked`.
4. **Loop fires if needed** — if `continue`, you'll see `↻ Continuing toward goal (1/250): <judge's reason>` and Hermes takes the next step automatically.
5. **Terminates** — eventually you see either `✓ Goal achieved: <reason>` or `⏸ Goal paused — N/250 turns used`.

## Commands

| Command | What it does |
|---|---|
| `/goal <text>` | Set (or replace) the standing goal. Kicks off the first turn immediately so you don't need to send a separate message. On a messaging platform, a `/goal` sent as the caption of a photo or file keeps that attachment on the kickoff turn. |
| `/goal -- <text>` | Set goal text that starts with a control word (`/goal -- pause the nightly cron`). Without `--`, `resume`/`continue`/`unpause`/`pause`/`status`/`show`/`unwait` followed by words run the control command and ignore the rest. |
| `/goal draft <text>` | Draft a structured completion contract from a plain-language objective, then set it. See [Completion contracts](#completion-contracts). |
| `/goal show` | Print the active goal's completion contract. |
| `/goal` or `/goal status` | Show the current goal, its status, and turns used. |
| `/goal pause` | Stop the auto-continuation loop without clearing the goal. |
| `/goal resume [N]` or `/goal continue [N]` | Resume a paused goal with a fresh turn counter. Omit `N` to reuse its budget, or give a positive integer for the new round. |
| `/goal clear` | Drop the goal entirely. |
| `/goal wait <pid> [reason]` | Park the loop on a background process — it stops re-poking the agent every turn while the process runs, and auto-resumes when it exits. |
| `/goal unwait` | Drop the wait barrier and resume the loop immediately. |
| `/goal gate add <command>` | Add a **quality gate**: a shell command that must pass before the goal can be judged done. See [Quality gates](#quality-gates). |
| `/goal gate add --freeze <path> <command>` | Add a gate and freeze the files it checks, so the agent cannot pass it by editing them. See [Freezing what a gate checks](#freezing-what-a-gate-checks). |
| `/goal gate` or `/goal gate list` | List the goal's gates and their pass/fail state. |
| `/goal gate remove <N>` | Remove the Nth gate (1-based). |
| `/goal gate clear` | Remove all gates. |

The classic CLI, TUI, Desktop, dashboard chat, and messaging gateway use one shared `/goal` command handler. This includes draft/show, inline contracts, wait/unwait, quality gates, and the clear/stop/done aliases. Desktop goal controls use the same handler, too. ACP does not currently advertise or implement `/goal`.

On Desktop, a finished goal's card gets a **✕ Dismiss goal** button right away. So does a goal that has had no turn for 6 hours while nothing is running and it is not waiting on a timer, process, or session; its card also shows how long it has been idle (`Goal paused · Turn 3/250 · idle 2d`). Dismissing is the same as `/goal clear`, without the "this cannot be undone" confirmation a live goal asks for.

`/goal draft <text>` both creates the goal and starts its first turn, including when drafting is unavailable and Hermes falls back to a free-form goal. `draft` is a whole-word subcommand: `/goal drafting docs` keeps `drafting docs` as the literal objective without calling the draft model.

Messaging platforms retain their access rules: `/goal gate add` requires an explicitly configured gateway admin; listing, removing, and clearing gates remain available for recovery. Rendering and turn scheduling are surface-specific, but command parsing and persisted goal changes are shared.

## Completion contracts

A bare `/goal <text>` works fine, but a *vague* goal makes for vague judging — the judge can only check what you told it to want. Codex's `/goal` guidance makes the same point: a durable objective works best when it names **what done means, how to prove it, what not to break, what's in scope, and when to stop**. Hermes adapts this as an optional **completion contract** layered on top of the existing goal loop.

A contract has five fields, all optional:

| Field | Meaning |
|---|---|
| `outcome` | The single end state that must be true when done. |
| `verification` | The specific test / command / artifact that *proves* the outcome. |
| `constraints` | What must not change or regress. |
| `boundaries` | Which files, dirs, tools, or systems are in scope. |
| `stop_when` | The condition under which Hermes should stop and ask for input. |

When a contract is set, both prompts change: the **continuation prompt** tells the agent to target the verification surface and respect the constraints, and the **judge prompt** decides `done` *only when the verification criterion is met with concrete evidence* (a command result, file excerpt, test output) — not a loose "looks done" claim. This directly tightens the most common `/goal` failure mode (premature completion or endless over-continuation on an underspecified objective).

### Two ways to set a contract

**1. Let Hermes draft it** (recommended — adapted from Codex's "let the agent draft the goal" tip):

```
/goal draft Migrate the auth service from session cookies to JWT
```

Hermes expands your one-liner into a full contract via the `goal_judge` auxiliary model, sets it, and shows you the result so you can review or tighten any field. If the aux model is unavailable, it falls back to a plain free-form goal — drafting never blocks setting a goal.

**2. Write it inline** with `field: value` lines:

```
/goal Migrate auth to JWT
verify: pytest tests/auth passes
constraints: keep the /login response shape unchanged
boundaries: only touch services/auth and its tests
stop when: a DB schema migration is required
```

The first non-field line(s) are the goal headline; recognized field prefixes (`verify:`, `verified by:`, `constraints:`, `preserve:`, `boundaries:`, `scope:`, `stop when:`, `blocked:`, …) populate the contract. A plain goal with an incidental colon (`Fix bug: the parser drops commas`) is **not** mangled — only known field prefixes are pulled out.

Use `/goal show` to review the active contract. Contracts persist in the session store's `state_meta` alongside the goal, so they survive `/resume`. Old goals from before this feature load unchanged (no contract). Contracts and `/goal add` criteria compose: subgoals fold into the contract as extra criteria the judge must also satisfy.

## Adding criteria mid-goal: `/goal add`

While a goal is active you can append extra acceptance criteria with `/goal add <text>` without resetting the loop. Each call adds one numbered item to the goal's subgoal list; the **continuation prompt** the agent sees on the next turn includes the original goal plus an "Additional criteria the user added mid-loop" block, and the **judge prompt** is rewritten so the verdict must consider every subgoal — the goal isn't marked done until the original objective **and** every subgoal are met.

| Command | What it does |
|---|---|
| `/goal add <text>` | Append a new criterion to the active goal. Requires an active `/goal`. |
| `/goal subgoals` | Show the current numbered subgoal list. |
| `/goal remove <N>` | Remove the Nth subgoal (1-based). |
| `/goal remove all` | Drop every subgoal but keep the original goal intact. |

Subgoals are persisted alongside the goal in the session store's `state_meta`, so they survive `/resume`. Setting a new `/goal <text>` replaces the goal and clears the subgoal list; `/goal clear` does the same.

Use this when you start a loop ("fix the failing tests") and notice partway through that you also want it to "and add a regression test for the bug you just patched" — `/goal add a regression test` tightens the success criteria without breaking the running loop.

## Quality gates

A completion contract makes the judge stricter, but the judge is still an LLM reading prose. A **quality gate** is stronger: a deterministic shell command that must exit 0 before the goal can complete at all. Inspired by Prime-Agent's bounded autonomous mode (`--autonomous-gate`).

```
/goal Fix the flaky session tests
/goal gate add scripts/run_tests.sh tests/hermes_cli/test_goals.py
```

How it works, each turn:

1. **Gates run before the judge.** If any gate fails, the judge is *not called* — a red gate is deterministic evidence the goal isn't done. The gate's exit code and output tail (last ~3 KB) become the continuation prompt, so the agent iterates against the actual failure instead of a vibe.
2. **All gates pass → normal judging.** The LLM judge then decides done/blocked/needs_user/continue/wait exactly as before.
3. **Every boundary re-runs a failed gate.** The command executes against the current inputs each time; a stale result is never replayed, so a gate whose input you just repaired passes on the next boundary. The retry cap bounds a genuinely stuck red suite.
4. **Retries are bounded.** Each gate defaults to 3 retries and a 5-minute timeout. When a gate exhausts its retries the goal auto-pauses (like the turn budget) with a message telling you to fix it manually, remove the gate, or `/goal resume`.

Gates persist with the goal in the session store's `state_meta` (they survive `/resume` and context compression), and gate management (`/goal gate …`) is safe mid-run on the gateway — gates only run at turn boundary.

Gates and contracts compose: use a contract to shape *what the agent aims for*, and gates to make *"done" mechanically checkable*. When both are set, gates run first.

### Freezing what a gate checks

A gate proves the goal is done only if the agent can't change the check itself. Without a freeze, an agent stuck on a failing test can edit the test until it passes (an assert weakened, the expectation rewritten to match the bug, a `conftest.py` that skips the file), and the gate goes green.

`--freeze <path>` hashes the named files or directories when you add the gate:

```
/goal gate add --freeze tests/test_auth.py --freeze tests/fixtures scripts/run_tests.sh tests/test_auth.py
/goal gate add --freeze tests,conftest.py pytest tests
```

At each turn boundary the gate first re-hashes its frozen paths. If any byte changed, or a file was added, removed or renamed under a frozen directory, the gate fails *without running*. The agent is told which paths changed and asked to restore them, and the attempt counts toward the gate's retries like any other failure. Once the files match again, the gate runs normally.

- Paths are relative to the directory the gate runs in; quote one that contains spaces (`--freeze "my tests"`). When you add the gate, these are refused: a missing path, a directory with more than 10,000 entries, a directory containing a symlink (its target could change without the snapshot noticing; freeze the target instead), and a directory containing a repository (`.git` hooks and config run code but change on every commit; freeze the test files, not the repo root).
- Only the cache directories a check regenerates on each run (`__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`) are left out of the snapshot, so a passing run never counts as tampering. Everything else is included, a stray `.pyc` too. A frozen gate runs with a fresh private Python bytecode cache (`PYTHONPYCACHEPREFIX`), so bytecode the agent leaves in those directories is never loaded in place of the frozen source.
- The frozen paths are checked again after the command finishes, and a pass is discarded if one is still changed. A process that swaps a file in and restores it before the command exits is not caught. The freeze stops an agent from taking the shortcut of editing its check; it is not a sandbox against an agent racing the gate on purpose.
- Freeze every input the check reads that must not change: configuration such as a root `conftest.py`, `pytest.ini` or a runner script counts too.
- Freezing is opt-in per gate. A goal that legitimately adds tests should freeze only the files that must not change.
- To change a frozen file on purpose, `/goal gate remove` the gate and add it again. This takes a new snapshot.
- `/goal gate list` shows each gate's frozen paths. Freezes persist with the gate across `/resume` and context compression.

## Parking on a background process: automatic, with a manual override

Some goals are gated on something that takes minutes and runs on its own — CI on a pushed PR, a long build, a test matrix, a deploy, a rate-limit cooldown. Without help, the goal loop would re-poke the agent every turn into "is it done yet?" busy-work while it waits.

**This is handled automatically.** Every turn, the judge is shown the agent's own live background processes (the `terminal(background=true)` registry entries this session spawned — pid, session id, command, uptime, recent output, and any `watch_patterns` / `notify_on_complete` trigger; processes started by delegated subagents are not shown, so a fan-out parent is never parked on a worker's poller) alongside the goal and the agent's response. When the agent's progress is genuinely gated on one of them, the judge returns a **`wait`** verdict instead of `continue`, and the loop **parks**: the next turns are skipped (no judge call, no continuation, no turn consumed) until the wait is satisfied — then it resumes normally with the result in hand. A pid/session wait is capped at 30 minutes; a process that never exits (a watcher, a forgotten poller) cannot park the goal indefinitely. The judge can also park on a **time** basis (`wait_for_seconds`) for backoff/cooldown waits. `/goal status` shows `⏳ Goal (parked …)` while parked.

The judge picks the right kind of wait from the process's own signal:

- **`wait_on_session <id>`** — releases when the process's *own trigger* fires: it exits, **or** (if it was started with `watch_patterns`) its pattern matches. This is the one for a long-lived watcher / server / poller that signals **mid-run** (e.g. a build process that prints `BUILD SUCCESSFUL` and keeps running, or a `notify_on_complete` watcher) and may never exit on its own.
- **`wait_on_pid <pid>`** — releases on process exit only.
- **`wait_for_seconds <n>`** — releases after a fixed delay.

You don't type anything for this — it's the judge's decision, made from the process context the loop hands it. The manual commands exist as an override:

| Command | What it does |
|---|---|
| `/goal wait <pid> [reason]` | Manually park the loop until the process with that PID exits. The PID must be a live process on the Hermes host; a remote or already-exited PID is rejected (and a judge `wait_on_pid` naming one continues instead of parking). |
| `/goal unwait` | Clear any wait barrier (judge- or manually-set) and resume immediately. |

The barrier (pid- or time-based) is persisted with the goal in the session store's `state_meta`, so it survives `/resume`. `/goal pause`, `/goal resume`, and `/goal clear` all drop it. If the PID is already dead when the barrier is set (or dies while parked), or the time deadline passes, the barrier clears on the next check — a stale barrier can never wedge the loop.

Typical flow: the agent pushes a PR, starts a CI watcher with `terminal(background=true, notify_on_complete=true)`, and reports "watching CI." The judge sees the watcher process still running, returns `wait` on its pid, and the loop goes quiet — then picks back up the instant CI finishes and judges the goal against the actual result.

## Behavior details

### The judge

After every turn, Hermes calls an auxiliary model with:

- The standing goal text
- The agent's most recent final response (last ~4 KB of text)
- A system prompt telling the judge to reply with strict one-line JSON: `{"verdict": "done" | "blocked" | "needs_user" | "continue" | "wait", "reason": "<one-sentence rationale>"}` (wait verdicts add `wait_on_session` / `wait_on_pid` / `wait_for_seconds`; the legacy `{"done": <bool>, "reason": "..."}` shape is still accepted)

The judge is deliberately conservative: it marks a goal `done` only when the response **explicitly** confirms the goal is complete, when the final deliverable is clearly produced. When the agent can't go on, the judge says why, and the goal **pauses** instead of burning budget or being waved through as complete:

- **`needs_user`** — the agent is waiting on something only you can do or answer (sign in over VNC, paste a key, pick an option). The goal pauses with `⏸ Goal waiting on you`, and the status line reads `⏸ Goal (waiting on you — resumes when you reply that it is done, or /goal resume, N/M turns — <blocker>)`. Each reply you send afterwards gets one judge call asking whether the blocker is cleared. In the classic CLI the goal also checks on its own about 2, 5 and 10 minutes later: each check is one short goal turn (`⟳ Checking whether the blocker is cleared (1/3)…`) in which the agent tests the blocker with its tools (say, tries the sign-in) and takes no other action, and the judge reads its report. Those turns count against the goal's turn budget, and one that fails or is interrupted counts as a check that didn't find the blocker cleared. When a check finds the blocker cleared you see `▶ Blocker cleared, resuming the goal.` and the goal carries on with its turn budget where it left off. After three automatic checks that don't find it cleared, it stops checking and holds until `/goal resume` (the status line switches to `/goal resume to continue`). In the classic CLI only those timed check turns count toward the three; in the TUI, Desktop and messaging platforms, which have no timed checks, each reply's check counts instead.
- **`blocked`** — the goal is **unachievable** as stated (impossible, out of scope). It pauses with `🚫 Goal judged unachievable — paused` and stays paused until you `/goal resume` or replace it with `/goal <text>`: replying never restarts it.

Pausing with `/goal pause` (or Ctrl+C) also holds until `/goal resume`.

### Fail-open semantics

If the judge errors (network blip, malformed response, unavailable aux client), Hermes treats the verdict as `continue` — a broken judge never wedges progress. The **turn budget** is the real backstop.

### Turn budget

Default is 250 continuation turns (`goals.max_turns` in `config.yaml`). When the budget is hit, Hermes auto-pauses and tells you exactly how to proceed:

```
⏸ Goal paused — 250/250 turns used. Use /goal resume to keep going, or /goal clear to stop.
```

`/goal resume` resets the counter to zero, so you can keep going in measured chunks.

### User messages always preempt

Any real message you send while a goal is active takes priority over the continuation loop. On the CLI your message lands in `_pending_input` ahead of the queued continuation; on the gateway it goes through the adapter FIFO the same way. The judge runs again after your turn — so if your message happens to complete the goal, the judge will catch it and stop.

### Mid-run safety (gateway)

While an agent is already running, `/goal status`, `/goal pause`, `/goal clear`, `/goal wait`, and `/goal unwait` are safe to run — they only touch control-plane state and don't interrupt the current turn. Setting a **new** goal mid-run (`/goal <new text>`) is rejected with a message telling you to `/stop` first, so the old continuation can't race the new one.

### Continuation replies do not quote the goal message (gateway)

A continuation prompt is not a reply to the message that set the goal, so on platforms that quote a reply target (Telegram) its progress bubbles and final reply are posted to the chat/topic without quoting that original message. Only your own messages are answered as replies.

### Persistence

Goal state lives in the session store's `state_meta` keyed by `goal:<session_id>`. That means `/resume` picks up right where you left off — set a goal, close your laptop, come back tomorrow, `/resume`, and the goal is still standing exactly as you left it (active, paused, or done).

### Prompt cache

The continuation prompt is a plain user-role message appended to history. It does **not** mutate the system prompt, swap toolsets, or touch the conversation in any way that invalidates Hermes' prompt cache. Running a 20-turn goal costs the same cache-wise as 20 turns of normal conversation.

## Configuration

Add to `~/.hermes/config.yaml`:

```yaml
goals:
  # Max continuation turns before Hermes auto-pauses and asks you to
  # /goal resume. Default 250. Lower this if you want tighter loops;
  # raise it for long-running refactors.
  max_turns: 250
```

### Choosing the judge model

The judge uses the `goal_judge` auxiliary task. By default it resolves to your main model (see [Auxiliary Models](../configuration.mdx#auxiliary-models)). If you want to route the judge to a cheap fast model to keep costs down, add an override:

```yaml
auxiliary:
  goal_judge:
    provider: openrouter
    model: google/gemini-3-flash-preview
```

The judge call is small (~200 output tokens) and runs once per turn, so a cheap fast model is usually the right call.

## Example walkthrough

```
You: /goal Create four files ~/.hermes/cache/scratch/note_{1..4}.txt, one per turn, each containing its number as text

  ⊙ Goal set (250-turn budget): Create four files ~/.hermes/cache/scratch/note_{1..4}.txt, one per turn, each containing its number as text

Hermes: Creating ~/.hermes/cache/scratch/note_1.txt now.
  💻 echo "1" > ~/.hermes/cache/scratch/note_1.txt   (0.1s)
  I've created ~/.hermes/cache/scratch/note_1.txt with the content "1". I'll continue with the remaining files on the next turn as you specified.

  ↻ Continuing toward goal (1/250): Only 1 of 4 files has been created; 3 files remain.

Hermes: [Continuing toward your standing goal]
  💻 echo "2" > ~/.hermes/cache/scratch/note_2.txt   (0.1s)
  Created ~/.hermes/cache/scratch/note_2.txt. Two more to go.

  ↻ Continuing toward goal (2/250): 2 of 4 files created; 2 remain.

Hermes: [Continuing toward your standing goal]
  💻 echo "3" > ~/.hermes/cache/scratch/note_3.txt   (0.1s)
  Created ~/.hermes/cache/scratch/note_3.txt.

  ↻ Continuing toward goal (3/250): 3 of 4 files created; 1 remains.

Hermes: [Continuing toward your standing goal]
  💻 echo "4" > ~/.hermes/cache/scratch/note_4.txt   (0.1s)
  All four files have been created: ~/.hermes/cache/scratch/note_1.txt through ~/.hermes/cache/scratch/note_4.txt, each containing its number.

  ✓ Goal achieved: All four files were created with the specified content, completing the goal.

You: _
```

Four turns, one `/goal` invocation, zero "keep going" prompts from you.

## When the judge gets it wrong

No judge is perfect. Two failure modes to watch for:

**False negative — judge says continue when the goal is actually done.** The turn budget catches this. You'll see `⏸ Goal paused` and can `/goal clear` or just send a new message.

**False positive — judge says done when work remains.** You'll see `✓ Goal achieved` but you know better. Send a follow-up message to continue, or re-set the goal more precisely: `/goal <more specific text>`. The judge's system prompt is deliberately conservative to make false positives rarer than false negatives.

If you find a judge verdict unconvincing, the reason text in the `↻ Continuing toward goal` or `✓ Goal achieved` line tells you exactly what the judge saw. That's usually enough to diagnose whether the goal text was ambiguous or the model's response was.

## Attribution

`/goal` is Hermes' take on the **Ralph loop** pattern. The user-facing design — keep a goal alive across turns, don't stop until it's achieved, with create/pause/resume/clear controls — was popularised and shipped in [Codex CLI 0.128.0](https://github.com/openai/codex) by Eric Traut on OpenAI's Codex team. Our implementation is independent (central `CommandDef` registry, session-store `state_meta` persistence, auxiliary-client judge, adapter-FIFO continuation on the gateway side) but the idea is theirs. Credit where credit's due.
