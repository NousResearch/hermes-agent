---
name: loops-and-graphs
description: "Plan agent work as loops, graphs, gates, and checks."
version: 0.1.21
author: Andrew White (@awdemos), Hermes Agent
license: MITNCOAI-1.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [orchestration, planning, agent-control, verification, parallelism, gates, loops, graphs]
    category: software-development
    related_skills: [subagent-driven-development, requesting-code-review, test-driven-development]
    upstream:
      repo: awdemos/loopsandgraphs
      path: skills/loops-and-graphs
---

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
