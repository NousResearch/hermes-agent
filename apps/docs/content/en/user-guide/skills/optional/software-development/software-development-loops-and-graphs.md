---
title: "Loops And Graphs — Plan agent work as loops, graphs, gates, and checks"
sidebar_label: "Loops And Graphs"
description: "Plan agent work as loops, graphs, gates, and checks"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Loops And Graphs

Plan agent work as loops, graphs, gates, and checks.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/loops-and-graphs` |
| Path | `optional-skills/software-development/loops-and-graphs` |
| Version | `0.1.21` |
| Author | Andrew White (@awdemos), Hermes Agent |
| License | MITNCOAI-1.0 |
| Platforms | linux, macos, windows |
| Tags | `orchestration`, `planning`, `agent-control`, `verification`, `parallelism`, `gates`, `loops`, `graphs` |
| Related skills | [`subagent-driven-development`](../../optional/software-development/software-development-subagent-driven-development.md), [`requesting-code-review`](../../bundled/software-development/software-development-requesting-code-review.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Loops and Graphs

Catalog stub. The skill is maintained upstream at
[awdemos/loopsandgraphs](https://github.com/awdemos/loopsandgraphs)
(`skills/loops-and-graphs`, site https://loopsandgraphs.dev): a control
framework for coding agents — write the deterministic check first, split by
blast radius, connect only real dependencies, loop inside every node
(produce/check/correct, exiting on green, budget, or stall), gate on
evidence and reversibility rather than confidence, return failures to the
unit that produced them, and persist accepted results as constraints. The
human approves the merge and nothing else.

`hermes skills install official/software-development/loops-and-graphs`
pulls the current tree live from upstream (quarantined and scanned like any
hub install), so the catalog copy cannot go stale. The upstream skill keeps
the rationale and a Lean-style proof obligation for every rule, and bundles
the v0.1.3 control guide as a reference.
