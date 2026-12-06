---
title: "Ui Ux Pro Max — Searchable UI/UX design rules, upstream-maintained"
sidebar_label: "Ui Ux Pro Max"
description: "Searchable UI/UX design rules, upstream-maintained"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Ui Ux Pro Max

Searchable UI/UX design rules, upstream-maintained.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/ui-ux-pro-max` |
| Path | `optional-skills/creative/ui-ux-pro-max` |
| Version | `2.15.0` |
| Author | Next Level Builder (nextlevelbuilder/ui-ux-pro-max-skill) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `design`, `ui`, `ux`, `design-system`, `accessibility`, `typography`, `color`, `frontend` |
| Related skills | [`impeccable`](../../optional/creative/creative-impeccable.md), [`popular-web-designs`](../../bundled/creative/creative-popular-web-designs.md), [`claude-design`](../../bundled/creative/creative-claude-design.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# UI/UX Pro Max (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [nextlevelbuilder/ui-ux-pro-max-skill](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill)
> (MIT). `hermes skills install official/creative/ui-ux-pro-max` pulls the
> current skill tree live from that repo
> (quarantined and scanned like any hub install), so this directory holds only
> the catalog metadata. Upstream ships fixes daily; a vendored copy would go
> stale within a week.

UI/UX Pro Max is a local, offline design database with a search CLI. Instead of
asking the model to "make it look good", the agent queries curated CSV tables
and gets concrete answers back: a full recommended design system for a product
type (layout pattern, style, colour roles with hex values, font pairing,
effects, anti-patterns and a pre-delivery checklist), plus targeted lookups for
UX rules, charts, icons, motion presets and per-stack implementation guidance.

## When to Use

- Starting a new page, app or landing page: generate a design system first.
- Reviewing or fixing an interface for accessibility, interaction, layout,
  typography or colour problems.
- Looking up framework-specific UI guidance (React, Next.js, Vue, Svelte,
  SwiftUI, Flutter, Jetpack Compose, shadcn, Tailwind and ~15 more stacks).

Not for backend, API or infrastructure work. For a visual critique-and-polish
pass on an existing frontend use `impeccable`; for copying a named brand's look
use `popular-web-designs`.

## What the install contains

| Path | Use |
|---|---|
| `SKILL.md` | the workflow: analyse the request → design system → supplementary searches → stack rules → pre-delivery checklist |
| `scripts/search.py` | the search CLI (stdlib-only Python 3; no network, no API key) |
| `data/*.csv`, `data/stacks/*.csv` | styles, palettes, typography, UX guidelines, charts, icons, motion, reasoning rules, 23 stacks |
| `references/quick-reference.md`, `references/pro-rules.md` | the rule tables the SKILL.md summarises |
| `scripts/tests/` | upstream's own test suite (not needed at run time) |

## Hermes notes

- Run the CLI from the installed skill dir so its relative paths resolve:
  `cd "$HERMES_SKILL_DIR" && python3 scripts/search.py "<query>" --design-system -p "<Project>"`.
  Use `--persist --output-dir <project root>` to write `design-system/MASTER.md`
  into the user's project instead of the skill dir.
- The basic search tool is fully local. The upstream README also advertises a
  paid "Premium" edition and a website; this skill does not need either, and
  the agent should not send the user there unprompted.
- The CLI's box-drawing output is wide (~90 columns). When the result is going
  into a file or a reply, prefer `--format markdown` or `--json`.

## Verification

After install:

```bash
cd "$HERMES_SKILL_DIR" && python3 scripts/search.py "beauty spa wellness service" --design-system -p "Serenity Spa"
```

prints a `RECOMMENDED DESIGN SYSTEM` block with PATTERN, STYLE, COLORS (hex
values with CSS variable names) and TYPOGRAPHY sections, and exits 0.
