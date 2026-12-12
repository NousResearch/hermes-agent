---
title: "Icon Design — Match, audit or draw SVG icon families, upstream-kept"
sidebar_label: "Icon Design"
description: "Match, audit or draw SVG icon families, upstream-kept"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Icon Design

Match, audit or draw SVG icon families, upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/icon-design` |
| Path | `optional-skills/creative/icon-design` |
| Version | `1.0.0` |
| Author | Jaksen Charles (Jaksenc/icon-design) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `icons`, `svg`, `design-system`, `ui`, `lucide`, `audit`, `iconography` |
| Related skills | [`claude-design`](../../bundled/creative/creative-claude-design.md), [`design-md`](../../optional/creative/creative-design-md.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Icon Design (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [Jaksenc/icon-design](https://github.com/Jaksenc/icon-design) (MIT).
> `hermes skills install official/creative/icon-design` pulls the current
> `skills/icon-design/` tree live from that repo (quarantined and scanned like
> any hub install), so this directory holds only the catalog metadata.

Icon Design works with the icon system an app already has before drawing
anything new: reuse the host set (Lucide, Heroicons, an in-house `<Icon>`
wrapper) for standard concepts, pull an authoritative export when one exists,
and only then draw a custom glyph that matches the host's grid, stroke, caps
and wrapper. It also builds a new family from a calibration specimen, audits a
codebase's SVGs for structural defects, and packages exports with a checked
manifest. A stdlib Python tool does the mechanical parts.

## When to Use

- "Add a custom icon that matches Lucide / our icon set."
- "Fix misaligned or inconsistent toolbar icons", "audit our SVGs."
- "Pick a better icon for share / sync / archive."
- "Trace this screenshot or logo into a clean SVG", or design a new icon family.

Not for designing a brand logo as the product itself. Not for 3D or
animated icons.

## What the install contains

| Path | Use |
|---|---|
| `SKILL.md` | host-first order (reuse → source → custom match), which single reference to read per task, reply rules |
| `references/*.md` | choose-a-symbol, reference matching, interface integration, system decisions, design principles, vector construction, optical review, review loop, delivery, tooling |
| `scripts/icon_tool.py` | `check` a manifest, render a Light/Dark comparison `gallery`, `audit` SVG files and inline `<svg>` in `.tsx/.jsx/.html/.vue/.svelte` |
| `examples/` | a small 16/24 px family with its `icons.json` manifest, two HTML studies |
| `assets/gallery.html` | the gallery template |

## Prerequisites

Python 3.10 or later; `icon_tool.py` uses only the standard library. A browser
(or `browser_navigate`) to open the generated gallery.

## Hermes notes

- Run the tool from the installed skill directory, e.g.
  `uv run --no-project python "$HERMES_SKILL_DIR/scripts/icon_tool.py" audit src/ --use-size 16`.
- `gallery` refuses to overwrite an existing `--out` file: pick a new path
  each round.
- Upstream's Visual pass means looking at the rendered icons beside text on
  Light and Dark: open the gallery with the browser tools and take a
  screenshot, or render it to PNG, and judge it with `vision_analyze` before
  reporting a family as done.

## Verification

After install, `icon_tool.py check examples/basic/icons.json` (from the skill
directory) prints JSON with `"ok": true` and exits 0, and
`icon_tool.py audit examples/basic` lists each SVG's `viewBox` and effective
stroke.
