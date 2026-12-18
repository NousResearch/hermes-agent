---
title: "Brief Edition — Capped, source-linked briefs from sources you pick"
sidebar_label: "Brief Edition"
description: "Capped, source-linked briefs from sources you pick"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Brief Edition

Capped, source-linked briefs from sources you pick.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/brief-edition` |
| Path | `optional-skills/productivity/brief-edition` |
| Version | `1.2.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `Brief`, `Morning`, `Digest`, `Calendar`, `Gmail`, `Kanban`, `Watchlist`, `Feedback`, `Productivity` |
| Related skills | [`google-workspace`](../../optional/productivity/productivity-google-workspace.md), [`weekly-review-planning`](../../bundled/productivity/productivity-weekly-review-planning.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Brief Edition Skill

Compile one finite brief from a small set of sources the user chose (mail, calendar, open
tasks, a watchlist), under a decision budget the user can tune: a maximum number of items,
what counts as a decision, what is filtered and a one-line quiet day. Failed sources and
urgent items stay visible outside the cap. It reads only a source list the user approved,
never schedules anything, never reads chats or session history, and never acts on what it finds.

## When to Use

- "Give me a morning brief from my calendar, inbox and open tasks", "what needs me today?"
- "Keep my brief to five things", "only show what needs a decision", "too verbose".
- "Try a stricter version of my brief and show me what changes before I keep it."
- "Tomorrow's brief: include family events", "always cover local news" (steer).
- "Less sports", "more like this", "undo that", "forget my feedback" (vote, feedback).

Don't use for: the Gmail + Calendar meeting-prep walk-through (`google-workspace`, its
`references/daily-brief.md`), a weekly reset (`weekly-review-planning`), or a recurring
delivery. For "every morning", finish the preview here, then point the user at Routines or
`hermes cron` with the edition file; saving a job is the user's separate step.

## Prerequisites

- Python 3 for `scripts/edition.py` (stdlib only).
- Each source the user picks: Gmail/Calendar through the `google-workspace` skill's
  `scripts/google_api.py` (signed in), Kanban tasks through `hermes kanban list --json`,
  tracked goals through `hermes goals list --all --json` (only where that command is
  installed; otherwise the source fails by name), or a JSON item list / plain-text watchlist
  file the user names.

## How to Run

Run everything through `terminal`. `$SKILL` is this skill's directory, `$GW` the
`google-workspace` skill's directory.

1. Agree the sources with the user (at most eight) and write the edition file with
   `write_file`. Start from `templates/edition.example.json`; only list what the user named.
2. Show the user what will be read, and approve it only once they agree:
   `python3 $SKILL/scripts/edition.py approve --edition morning.json` (it prints each source's
   exact command or file). Nothing is read before this; any edit to a source needs a new approval.
3. Preview: `python3 $SKILL/scripts/edition.py preview --edition morning.json`.
4. Tune the budget: copy `templates/short.template.json`, adjust, preview with `--template`.
5. Optional rehearsal (ask first: it stores a copy of the fetched source output):
   `snapshot --ttl-hours 12`, then `rehearse --template current.json --template stricter.json`.
6. `adopt --template stricter.json` saves the chosen template; `forget` deletes the snapshot.
7. Deliver the edition with `issue` (same flags as `preview`). Use `steer`, `vote` and
   `feedback` for the user's requests about upcoming editions.

## Quick Reference

```
edition.py approve  --edition E                           # print what E reads, record approval
edition.py preview  --edition E [--template T] [--from-snapshot]
edition.py snapshot --edition E [--ttl-hours 24]          # opt-in, max 72 h, file mode 0600
edition.py rehearse --edition E --template A --template B  # snapshot only, no fetch
edition.py adopt    --edition E --template T              # saves T as the edition's template
edition.py forget   --edition E | --name N                # delete the snapshot
edition.py issue    --edition E [--template T]             # the delivered edition (exit 1 if a source failed)
edition.py screen   --edition E --goal ID [--goal ID ...] [--review]  # before research: which goal ids are open
edition.py steer    --edition E --once TEXT | --keep TEXT | --remove ID | --list
edition.py vote     --edition E --item N|source:id --up|--down   # item of the last issued edition
edition.py feedback --edition E [--undo | --clear]         # list, drop the latest, or drop all votes
```

Edition source: `{"name", "kind", "run": [argv...] | "file": path, "check": [argv...]?, "role"?}`.
Kinds: `gmail`, `calendar` (google-workspace JSON), `kanban` (`hermes kanban list --json`),
`goals` (`hermes goals list --all --json`; active tracked goals show as commitments),
`items` (`[{"title", "url"?, "due"?, "urgent"?, "labels"?, "goal"?, "review"?}]`), `lines` (one
interest per line). An `items` row's `goal` is the stable id of the kanban task or tracked goal
it serves: when a goal source of the same edition reports that id finished (kanban `done` or
`archived`; goals `done` or `retired`), the row is dropped and tallied as "for finished goals",
unless the row sets `review: true` (a look back the user asked for). Matching is by id only,
never by words in the title. Keep `--all` on the goals source: without it a retired goal is
missing from the list, so it reads as unknown rather than finished.
`screen` reads only the edition's goal sources and prints one line per id: `research` (open,
or finished with `--review`), `skip` (finished), `unknown` (no goal source reports it) or
`unchecked` (a goal source failed; exit 1). `issue` reads the goal sources once more right
before it publishes, so a goal finished while the edition was being fetched is still caught.
Roles: `inbox`, `schedule`, `commitments`, `interests` (defaults per kind). `run` is an argv
list, never a shell line; an argument starting with `~/` is expanded to the home directory.
Relative paths in `file`, `run` and `check` resolve from the edition file's directory (commands
run there), whatever the shell's directory; moving or copying the edition needs a new approval.
`check` is an access probe that must ask the same service without fetching the brief: Gmail
and Calendar sources need one before a snapshot. Gmail: `google_api.py gmail labels`;
Calendar: `setup.py --check-live` (it calls Calendar only, so it is no proof of Gmail access;
plain `--check` only reads the local token and misses a revoked grant). A rule value has a fixed type: lists of
strings for `sources`/`roles`/`kinds`/`labels`/`keywords`/`from_contains`, a number for
`due_within_hours`, a whole number for `min_priority`, `true`/`false` for `urgent`; anything
else is refused and an already adopted template stays in place.

Template keys: `max_items` (cap on decisions), `max_watch` (cap on watchlist lines),
`decide`, `urgent` and `exclude` (lists of rules), `quiet_day` (sentence). A rule matches when
all its keys match: `sources`, `roles`, `kinds`, `labels`, `keywords`, `from_contains`,
`due_within_hours`, `min_priority`, `urgent`; an exclude rule's `name` is its tally label.

State lives in `<HERMES_HOME>/briefs/<edition>/` (`approved.json`, `template.json`,
`snapshot.json`, `steering.json`, `feedback.json`, `issued.json`), so instructions and votes
belong to one brief in one profile.

Steering: an instruction's words (3+ letters) are matched against each item's title, detail,
sender and labels. A match counts as a decision (even past an `exclude` rule) and ranks right
after urgent items; a one-off instruction outranks a standing one. `issue` uses up one-off
instructions only when every source answered; a run with a FAILED source exits 1 and keeps
them. `preview` and `rehearse` never use them up.

Feedback: a vote is about one item of the last issued edition and its topics (the item's
labels, or its source when it has none). Topic weights are the sum of the votes on each topic,
recomputed every time; they change the order of decisions, never which sources are read, and
every brief that uses them prints a `Feedback:` line with the weights. Source output is capped at 2 MB (error text at 64 KB) while it is read;
output that is not the adapter's shape (an API error object, a non-object row) fails that
source by name instead of reading as an empty, quiet day.

## Procedure

1. **Pick sources with the user.** Ask which accounts, lists and files belong in this brief.
   Do not add a source on your own, and never add chats, session history or memory: the helper
   has no adapter for them and refuses unknown kinds. Gmail example source:
   `{"name": "mail", "kind": "gmail", "run": ["python3", "$GW/scripts/google_api.py", "gmail",
   "search", "is:unread newer_than:1d", "--max", "50"], "check": ["python3",
   "$GW/scripts/google_api.py", "gmail", "labels"]}` (expand `$GW` to the real path in the
   file).
   Run `approve`, read its list back to the user, and fix the file if they object.
2. **Preview and read it back to the user as-is.** The first line names every source with
   its item count or `FAILED (reason)`. A failed source is information: say which one and
   what fixes it (for Google, re-run the `google-workspace` setup); do not guess its content.
3. **Tune the budget, not the prose.** If the user says it is noisy, add an `exclude` rule
   with a `name` (it shows as "30 newsletters" in the tally) or tighten `decide`; if items are
   missing, loosen `decide` or raise `max_items`. Urgent items (`urgent` rules or an item's
   own flag) skip exclusions and are shown past the cap with an "over the limit" line.
4. **Rehearse two versions on identical input** when the user wants to compare. Get consent
   for the snapshot, take it once, then `rehearse` as often as needed: output lists Added,
   Dropped and Reranked decisions and B's full preview, and no source is fetched. If
   `rehearse` refuses because access lapsed (or could not be checked), a source changed, a
   source file is gone or the snapshot expired (real clock; `--now` does not extend it), the
   snapshot has already been deleted: fix access and take a new one.
5. **Save only the chosen template** with `adopt`, then `forget` the snapshot unless the
   user wants to keep rehearsing. Offer, never create, a recurring job.
6. **Steer the next edition, not the user's profile.** "Tomorrow, include X" is
   `steer --once "X"`; "always cover X" is `steer --keep "X"`. Do not write these to memory or
   the template. Read `steer --list` back when asked what the next brief will focus on.
7. **Tie ideas to the goal they serve, by id, and screen before researching.** Before you
   look anything up for a kanban task or tracked goal (packing tips for a trip), run
   `screen --goal <id>` and research only the ids it prints as `research`; `skip` means the
   goal is finished, so do not spend a search on it. Give each resulting `items` row that id as
   `goal`, so finishing the goal later retires it at `issue`; mark a requested retrospective
   `review: true` (and screen it with `--review`). Never drop or keep rows by guessing from
   their wording, and never treat `unknown` or `unchecked` as finished.
8. **Take feedback per item.** After `issue`, "less of this" / "more like this" is `vote --item N
   --down|--up`; "undo that" is `feedback --undo`; "forget my feedback" is `feedback --clear`.
   Votes never dismiss or re-offer scheduling suggestions, and they never change the approved
   source list.

## Pitfalls

- Writing a shell string in `run`: refused. Use an argv list.
- Running `approve` without showing the user its list: approval is the user's choice of what
  gets read, not a formality to clear the refusal.
- Summarising a FAILED source from memory or an older brief. Report the failure.
- Treating the watchlist as decisions: `interests` sources show under Watchlist unless a
  `decide` rule picks them.
- Keeping a snapshot around "just in case": it holds copied mail/calendar text. Use the
  shortest TTL that covers the rehearsal and `forget` it after.
- Raising `max_items` to make urgent overflow disappear: urgent items already show; the
  overflow line is the signal that the budget or the urgent rule needs a look.

## Verification

- [ ] The edition lists only sources the user named and approved; the preview's first line
      covers each.
- [ ] Every item line carries its source tag and a link or reference.
- [ ] A quiet day is one line with counts; failures and urgent overflow are never hidden.
- [ ] Rehearsal used an existing snapshot (the output says no source was fetched).
- [ ] Nothing was scheduled, sent or modified; only `template.json` was saved on adopt.
- [ ] A delivered edition came from `issue`; a one-off instruction is gone only after an issue
      with no FAILED source, and `steer --list` still shows standing ones.
- [ ] A brief that used feedback printed its `Feedback:` weights line.
- [ ] Rows tied to a finished task or goal by `goal` id are tallied, not shown; a
      `review: true` row for it and rows for other goals still show.
- [ ] Research for goal ideas started only for ids `screen` printed as `research`.
