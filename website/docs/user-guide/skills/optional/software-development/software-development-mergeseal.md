---
title: "Mergeseal — Attach a local portable seal trailer to opted-in commits"
sidebar_label: "Mergeseal"
description: "Attach a local portable seal trailer to opted-in commits"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Mergeseal

Attach a local portable seal trailer to opted-in commits.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/mergeseal` |
| Path | `optional-skills/software-development/mergeseal` |
| Version | `1.0.0` |
| Author | MergeSeal, Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `git`, `commit`, `trailer`, `verification` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# MergeSeal Skill

This optional skill attaches a compact `Agent-Certificate-Portable:` git trailer
to commits the user has opted into sealing. It does not seal by default, does
not open a network connection, and does not invent a parser in the prompt.
The helper at `scripts/seal_commit.py` talks to the `mergeseal` binary on PATH
only; if the binary or `MERGESEAL_KEY` is missing, it prints nothing and exits 0.

Install path once this lands: `optional-skills/software-development/mergeseal/`.
It stays inactive until installed with `hermes skills install official/software-development/mergeseal`
and enabled with `hermes config set skills.config.mergeseal.enabled true`.

## When to Use

Use this skill only when all of the following are true:

- The user has opted in (`skills.config.mergeseal.enabled` is true, or they
  explicitly asked to seal this commit).
- The next action is a `git commit` in a local repository.
- The commit message does not already contain `Agent-Certificate-Portable:`.

Do not load or run this skill for ordinary commits when the setting is unset
or false. Do not use it to verify CI policy, rewrite history, or upload source.

## Prerequisites

- The `mergeseal` CLI on PATH (`npm install -g mergeseal@0.1.0`, Node.js 22+).
  `cargo install mergeseal` installs the verifier `mergeseal-portable`, not
  this emit CLI.
- `MERGESEAL_KEY` in the environment, produced locally with
  `mergeseal keygen --json`. This skill does not pass `--key` on the command
  line.
- Config default is off. Enable with:

```text
hermes config set skills.config.mergeseal.enabled true
```

No other packages, accounts, or network endpoints are required.

## How to Run

Call the helper through the `terminal` tool. Do not inline a JSON parser, and
do not invoke `npx`.

Print a trailer line (empty stdout means no-op):

```text
python scripts/seal_commit.py print-trailer
```

Then include that exact line as a git trailer on the commit:

```text
git commit -m "message" --trailer "Agent-Certificate-Portable: TOKEN"
```

Replace `TOKEN` with the token from the helper. If `print-trailer` printed
nothing, run `git commit` unchanged and do not retry with `npx`.

## Quick Reference

| Step | Command |
| ---- | ------- |
| Enable | `hermes config set skills.config.mergeseal.enabled true` |
| Emit trailer | `python scripts/seal_commit.py print-trailer` |
| Commit | `git commit --trailer "Agent-Certificate-Portable: TOKEN"` |
| Inspect | `git log -1 --format=%B` |
| Verify offline | `mergeseal portable verify TOKEN --json` |

The helper also accepts `--agent-id ID` (default `hermes-agent`) and
`--cwd DIR`. Exit 0 is normal for both a successful emit and a silent no-op.

## Procedure

1. Confirm the opt-in setting is true, or that the user just asked to seal
   this commit. If not, stop.
2. If the pending `git commit` already has `Agent-Certificate-Portable:`,
   leave it alone.
3. From the repository root, run `python scripts/seal_commit.py print-trailer`
   with the `terminal` tool. The script looks up `mergeseal` on PATH, reads
   `MERGESEAL_KEY`, and runs
   `mergeseal portable hook emit --host cli --agent-id hermes-agent --json`.
4. If stdout is empty, commit as usual. Do not treat this as an error.
5. If stdout is `Agent-Certificate-Portable: …`, add that value with
   `git commit --trailer` so the original message is not amended after the
   fact.
6. Do not amend a commit that has already been pushed. Do not pass source,
   diffs, or prompts to the CLI.

## Pitfalls

- Installing this optional skill does not turn sealing on. The config key
  defaults to false.
- Never call `npx mergeseal` at commit time. A missing `mergeseal` binary is
  a silent no-op, not a prompt to download anything.
- `cargo install mergeseal` does not provide the emit CLI.
- Do not use `mergeseal hook run` here. That path mints the coding-gate
  `Agent-Certificate:` bundle, not the portable trailer.
- Do not invent a registry URL or add `--registry`.
- Helper stdout is empty on purpose when the binary or key is missing. That
  is success, not a failed skill.
- Avoid `grep`, `cat`, or ad-hoc shell parsing of the CLI JSON; the helper
  already extracts the token.

## Verification

- With the skill installed and `mergeseal.enabled` unset or false, a commit
  has no `Agent-Certificate-Portable:` trailer.
- With the setting true and no `mergeseal` on PATH, or no `MERGESEAL_KEY`,
  `print-trailer` exits 0 with empty stdout and the commit still succeeds.
- With the CLI and key present, `git log -1 --format=%B` contains the trailer
  and `mergeseal portable verify TOKEN --json` accepts it offline.

https://mergeseal.dev
https://github.com/mergeseal/mergeseal

Copyright 2026 MergeSeal
