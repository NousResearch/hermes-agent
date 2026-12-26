---
title: "Unslop Godot — Check Godot scripts and scenes against a target version"
sidebar_label: "Unslop Godot"
description: "Check Godot scripts and scenes against a target version"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Unslop Godot

Check Godot scripts and scenes against a target version.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/gaming/unslop-godot` |
| Path | `optional-skills/gaming/unslop-godot` |
| Version | `0.3.0` |
| Author | Dead Internet, Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `godot`, `gdscript`, `debugging`, `upgrades` |
| Related skills | [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Godot static checks — catalog guide

Unlike a locally bundled guide, this page describes installation only. Hermes loads the [upstream instructions](https://github.com/DeadInternetStudios/unslop-godot/blob/HEAD/skills/unslop-godot/SKILL.md) instead of this text. Those instructions also cover engine-assisted checks for trusted projects.

This catalog entry installs the current [upstream skill](https://github.com/DeadInternetStudios/unslop-godot/tree/HEAD/skills/unslop-godot), including its Node CLI, version tables and references. The hub scans the downloaded files at install time. No engine or editor is needed for a static scan.

## When to Use

Check existing Godot 4 projects for old API calls, missing resources or changes between engine versions. For building or playtesting, use the engine instead.

## Procedure

1. Install with `hermes skills install official/gaming/unslop-godot`. Check Node.js 20 or newer with `terminal` and `node --version`.
2. Locate `scripts/unslop.mjs` in the installed skill directory. Use that absolute path in place of the upstream shorthand `unslop`. Run from the project root, not the skill folder.
3. For a read-only check set `UNSLOP_NO_STATE=1` in the process environment. Run `node "{absolute path to unslop.mjs}" scan --godot 4.3 --no-color` with the actual target in place of 4.3. Report the target and the affected paths.
4. For an upgrade, use `upgrade --from 4.3 --to 4.4` with the requested versions. Review proposed changes before editing. Recheck the same files after a fix.

## Pitfalls

- Without the no-state flag the CLI can save local scan history. Do not install hooks as part of a scan.
- Engine checks can run project code. Keep unfamiliar projects on the static path.

## Verification

Compare findings before and after on the same target. A clean static scan does not prove runtime behavior; state whether the engine was run.
