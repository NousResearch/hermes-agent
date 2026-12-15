---
title: "Renewal Brief — Build a dated internal review note before a renewal"
sidebar_label: "Renewal Brief"
description: "Build a dated internal review note before a renewal"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Renewal Brief

Build a dated internal review note before a renewal.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/renewal-brief` |
| Path | `optional-skills/productivity/renewal-brief` |
| Version | `1.0.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `renewal`, `account`, `crm`, `customer-success`, `review`, `contract` |
| Related skills | [`decision-questionnaire`](../../optional/productivity/productivity-decision-questionnaire.md), [`document-to-action-items`](../../bundled/productivity/productivity-document-to-action-items.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Renewal Brief Skill

Packages one account's agreement, usage trend, unresolved issues and recent conversations into a
dated, internal review note for the renewal owner. The helper keeps only that account's records
inside a bounded lookback, flags mergers and conflicting renewal dates instead of picking one, and
lists missing exports as coverage gaps. It never sends anything and never drafts customer copy.

## When to Use

- A renewal owner asks for a renewal packet, account review or "what do we know before the renewal call"
- A contract or subscription renewal date is approaching and the facts are spread across CRM records,
  ticket exports, usage exports and meeting notes
- Do NOT use it to write the customer email or quote: the note is input for a human decision

## Prerequisites

- Python 3 (stdlib only). No network access, no credentials.
- Records the user approves for this account: a CRM or spreadsheet export of the account and its
  agreements, a usage export, a ticket/issue export, and meeting or call notes. A CRM plugin or MCP
  server's read tools (company, deal, event and task lookups) are fine sources; export their results
  to the worksheet rather than pasting them into prose.

## How to Run

```
python "${HERMES_SKILL_DIR}/scripts/renewal_brief.py" template > acme.json      # example worksheet
python "${HERMES_SKILL_DIR}/scripts/renewal_brief.py" build acme.json           # Markdown review note
python "${HERMES_SKILL_DIR}/scripts/renewal_brief.py" build acme.json --json    # structured brief
python "${HERMES_SKILL_DIR}/scripts/renewal_brief.py" build acme.json --as-of 2027-02-01 --out acme-renewal.md
```

## Quick Reference

| Worksheet key | Meaning |
|---|---|
| `account_id` | The one account the note is about; rows for any other ID are never mixed in |
| `as_of`, `lookback_days` | The note's date and window (1-730 days); dated rows outside it are left out and counted |
| `sources` | `[{id, label}]`; every row's `source` (linked accounts' rows too) must name one, otherwise it is a coverage gap |
| `accounts` | `merged_from` / `merged_into` mark mergers; linked accounts are listed apart, not combined |
| `agreements` | `status` current/active/signed, `renewal_date` (a current one without it is a gap), `terms` (recorded, unconfirmed) |
| `usage` | `{period: YYYY-MM or date, metric, value}`; dated by `period` only (a month counts once it closes inside the window); a nonnumeric `value` is a gap |
| `issues` | `{id, title, status, opened}`, dated by `opened`; closed/resolved ones are dropped but still count as a supplied export |
| `conversations` | `{date, summary}` from meetings, calls or email threads, dated by `date` |

Edit stamps such as `updated` never date a row.

Exit 0 = note built; 2 = unreadable worksheet (message on stderr). `status` is `needs-review` whenever
an ambiguity or coverage gap exists, `ready-for-review` otherwise.

## Procedure

1. Confirm the account ID, renewal owner, as-of date and lookback (default 90 days) with the user.
2. Gather each export with read-only tools (`read_file` for files, the CRM's read tools, `search_files`
   for notes). Record each in `sources`; never invent a row for an export you could not read.
3. Write the worksheet with `write_file` (start from `template`), then run `build`.
4. Read the note. Report its status line, every ambiguity and coverage gap first, then the questions.
5. Save it where the user asks (`--out`). Offer, as a separate step, to draft customer-facing copy only
   after the owner has answered the questions.

## Pitfalls

- Two current agreements with different renewal dates (common after an account merger) leave
  `renewal_date` unresolved on purpose. Do not restate either date as "the" renewal date.
- A merged or acquired account's usage and issues are reported as counts under "Linked accounts". Add them
  to the main sections only after the owner says to, by editing the worksheet's `account_id` rows.
- Terms are what the records say, not what was signed. Never quote them to the customer from this note.
- A missing usage export is a gap, not "flat usage". Ask for the export instead of estimating.

## Verification

- `python "${HERMES_SKILL_DIR}/scripts/renewal_brief.py" build <worksheet> --json` and check `status`,
  `ambiguities` and `coverage_gaps` match what you report.
- The note ends with "Customer-facing copy: none drafted".
