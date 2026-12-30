---
title: Session hygiene for mission-spawned sessions
sidebar_label: Session hygiene
---

# Session hygiene for mission-spawned sessions

A persistent mission's supervisor (`hermes_cli/mission/supervisor.py`) spawns
three kinds of sessions: the executor (one `--oneshot` session per mission,
resumed every cycle), the evaluator (one `--oneshot` session per directive
attempt), and subagent children delegated by either of them. This page is the
convention that makes those sessions attributable and keeps them out of the
owner's interactive list: the title-prefix scheme, the attribution fields, the
archive completion semantics, and the list-visibility rules.

## Title-prefix convention

Scheme: `mission <slug> — <role> …` (em dash, one space either side).

- Executor: `mission <slug> — executor cycle N` — `executor_title(slug, cycle)`
  in `hermes_cli/mission/supervisor.py` (line 54 at base `18a3135834`), passed
  as `--title` on the bootstrap spawn only and refreshed at every cycle start
  through the session store API (`_refresh_executor_title`, same file).
- Evaluator: `mission <slug> — evaluator dNNNN` — `evaluator_title(slug, no)`
  (line 59), passed as `--title` on the first attempt of a fresh evaluator
  session only (a retry attempt stays untitled).
- Subagent children: `mission <slug> — <brief first line>` — the supervisor
  exports `HERMES_CHILD_TITLE_PREFIX="mission <slug> — "` on **every** child it
  spawns (`child_title_prefix`, `_spawn_and_wait`), and
  `agent/subagents/child_run.py` (`_child_title_prefix`,
  `_title_child_transcript`) prepends it to the brief-derived title at row
  reservation. With the variable unset or blank the child title is exactly the
  brief-derived one (PR B behavior, byte-identical).

`<slug>` is the mission directory name minus its `YYYY-MM-DD_HHMM_` prefix
(`mission_slug`, `hermes_cli/mission/supervisor.py:48`).

Provenance and precedence: manual (user/LLM) titles always win over derived
ones. Child titles are written with `set_auto_title(..., source=TitleSource.DERIVED)`,
so a user or LLM title already on the row is kept (a held title is not retried).
The executor and evaluator titles go through the `--title` creation flag and
`set_title`, which carry user provenance.

Charset and length: titles are capped at `MAX_TITLE_LENGTH = 100`
(`persistence/conversation/sessions.py`) and pass `sanitize_title`. The prefix
and the brief share the same head-cut rule: the prefixed string is truncated
to the limit (rstrip) as one unit; on a uniqueness collision (`ValueError`) the
deriver retries with ` (<first 6 chars of the child session id>)` appended,
cutting the head so the total stays within the limit. `display_name` is
messaging identity and is never written by any of this.

## Attribution

The visible signal is the title prefix. The machine-readable signals:

- the profile: mission children run under `mission-executor` (executor +
  children) and the evaluator profile (`mission-evaluator` or `pmm-evaluator`),
  never under the owner's default profile;
- `run/state.json`: `executor_session` (the executor's session id) and
  `evaluator_sessions[]` (every evaluator session id, appended from the CLI's
  machine-readable `session_id:` exit line by `_capture_evaluator_session_id`);
- `parent_session_id` on every subagent row: children point at the session that
  spawned them (the executor or an evaluator), and the supervisor enumerates
  children by that column — not through the compression lineage.

## Archive completion semantics

Archiving is a soft hide: `set_archived(session_id, True)` flips the `archived`
flag (and clears `auto_archived`); messages, transcripts and search indexes are
kept intact. Restore is `set_archived(session_id, False)`; archived rows are
listed by the archived view (`loadArchivedSessions`) rather than the recents
list. Helpers live in `hermes_cli/mission/archive.py`.

- Cycle end (`_archive_cycle_children`): every **completed** subagent child of
  the executor session (`ended_at` set) is archived. In-flight children are
  never archived.
- `GOAL_MET` (`handle_verdict`): the supervisor sets `SLEEP` and archives the
  mission set — the executor session and its subagent children (executor
  profile) plus every recorded evaluator session (evaluator profile).
- `BLOCKED`: the same mission-set archive, after escalating.
- `ESCALATE`: escalates (`run/PAUSE` + `run/ESCALATION.md`) and archives
  **nothing** — the mission is waiting for an answer, its threads stay live.
  The `PAUSE` wait loop archives nothing either.
- Every failure is logged (`archive-error`) and never fails the cycle; an
  already-archived row is skipped (idempotent).

## List visibility (desktop vs mobile)

The desktop sidebar recents send `exclude_sources` = `sidebarExcludedSources()`
= `acp, cron, kanban, oneshot, subagent, tool` plus the messaging sources
(`apps/desktop/src/app/session/hooks/use-session-list-actions.ts:95-97`, sent
as `recents_exclude` by `apps/desktop/src/api/sessions.ts` to
`/api/profiles/sessions/sidebar`). Mission executor/evaluator sessions
(`oneshot`) and subagent children are therefore absent from the desktop
recents.

`GET /api/sessions` (`gateway/platforms/api_server.py:2463`; the `SessionQuery`
is built at `:2481`) has no `exclude_sources` default and does not apply
`INTERNAL_LISTING_SOURCES = ("kanban", "tool", "oneshot")`
(`persistence/conversation/sessions.py:134`) — the deny list the tui_gateway
stored list applies (`tui_gateway/methods_session.py`, `_LISTING_DENY_SOURCES`).
A client that lists through that endpoint (the mobile companion) therefore sees
untitled oneshot rows rendered as "Untitled" (`sessionTitle()`,
`apps/desktop/src/lib/chat-runtime.ts:74`). The portal project tree excludes
`cron, kanban, oneshot` and the messaging sources but not `subagent`
(`tui_gateway/methods_projects.py:369`).

This asymmetry is tracked upstream as issue
[#172287](https://github.com/NousResearch/hermes-agent/issues/172287) ("GET
/api/sessions lists internal sources … mobile app fills with Untitled rows");
the convention here is to rely on the upstream fix (a default
`exclude_sources=INTERNAL_LISTING_SOURCES` in the handler, with `?source=` as
the opt-in) and carry no local override. The title-prefix convention above is
what makes the rows readable in the meantime: a mission row is never "Untitled".

## Back-fill for existing rows

Pre-existing mission rows (created before this convention) carry no title. A
companion owner-run back-fill tool (`hermes_cli/mission/backfill.py`, same
branch) applies the convention to them: dry-run by default, `--apply` writes,
`--archive-completed` sweeps completed mission rows to `archived`. Live runs
against the owner's stores are the owner's to make.
