---
title: "Adversarial Review — Adversarial code review: evidence, lenses, challenger"
sidebar_label: "Adversarial Review"
description: "Adversarial code review: evidence, lenses, challenger"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Adversarial Review

Adversarial code review: evidence, lenses, challenger.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/adversarial-review` |
| Path | `optional-skills/software-development/adversarial-review` |
| Version | `1.1.0` |
| Author | Andrew White (@awdemos), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `code-review`, `security`, `adversarial`, `red-team`, `verification`, `quality` |
| Related skills | [`requesting-code-review`](../../bundled/software-development/software-development-requesting-code-review.md), [`simplify-code`](../../bundled/software-development/software-development-simplify-code.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Adversarial Review

Run an adversarial review of code, a diff, or a PR: review as an adversary, not
a linter, with evidence-backed findings and an independent challenger pass.
Implements the ADVERSARIAL_REVIEW.md open standard
(https://github.com/awdemos/adversarial-review, MIT). It does not apply fixes
itself and it does not replace the repo's own review rules when those exist.

## When to Use

- The user asks for an adversarial, security, or deep review / red-team pass
  over code, a diff, or a PR.
- Work is about to be called done or merged and might be rubber-stamped.
- The repo contains an `ADVERSARIAL_REVIEW.md` file declaring this standard;
  its rules are then binding.

## Prerequisites

None. The skill is instructions plus the `delegate_task` tool; no API keys,
no external services, no scripts to install.

## How to Run

Say "run an adversarial review" (or ask for a security/deep review) in any
project. The agent reads this skill, follows the Protocol below, and writes
the report to a file.

## Quick Reference

| Role | Job |
|------|-----|
| M (you) | Author/editor; no edits during the inner loop |
| R | Reviewer: propose findings per lens, with severity and confidence |
| C | Challenger: dispute findings, check severities, hunt misses; different model family where available |

| Lens | Hunts for |
|------|-----------|
| security | Injection, authn/authz gaps, secret handling, path traversal, tamper-evasion |
| correctness | Edge cases, error paths, races, off-by-one, broken invariants |
| spec-compliance | Divergence from documented contract; tests that don't test what they claim |
| performance | Complexity regressions, unbounded growth, hot allocation paths, latency, bloat |
| abuse | Feature used against intent: spam, forgery, downgrade, replay, griefing |
| operational | Deploy/migration hazards, observability gaps, rollback story |
| governance | Signoffs enforced, verified commits, issues-before-PRs, license hygiene, rule changes |

| Severity | Definition |
|----------|------------|
| CRITICAL | Exploitable security hole, data loss, or broken core guarantee; must fix before merge |
| HIGH | Real defect or guarantee weakened under plausible conditions |
| MEDIUM | Correctness/robustness gap with a concrete failure mode |
| LOW | Hardening, clarity, or hygiene |

Per-lens verdict: COVERED (findings, or what was exercised and found clean —
paths read, commands run) or SKIPPED (reason recorded). Bare "clean" is not
a verdict.

## Procedure

1. **Repo rules win — if they are current.** If the repo root has
   `ADVERSARIAL_REVIEW.md`, read its `Version` line. At v1.1.0 or newer,
   follow IT exactly — its repo rules, extra lenses, required commands, and
   role labels override this skill's defaults. At any older version, do not
   follow it silently: tell the operator it lacks the challenger rule and
   give them the upgrade command from the standard's README; use the bundled
   v1.1 protocol until the file is upgraded.
2. **Otherwise use the bundled default protocol** in
   `references/default-protocol.md` (skill-relative path): the standard's
   v1.1.x protocol — one pass per lens, evidence rule, severity taxonomy,
   per-lens verdicts, and the reviewer–challenger loop.
3. **Spawn R and C.** You are M. Delegate an independent reviewer pass
   (`delegate_task`), then a challenger pass that audits R's findings rather
   than re-reviewing the change. Use different model families where
   available; if not, record the limitation. Keep the artifact frozen until
   the review stabilizes (five rounds max), then edit.
4. **One lens at a time.** Each lens is an independent pass; never blend
   them. Every lens ends COVERED or SKIPPED with reason — a silent skip
   fails the review. Read the actual diff and surrounding code with
   `read_file` and `search_files`, not your own summary.
5. **Typed disagreement.** C returns ACCEPT / REJECT / MODIFY /
   NEEDS_EVIDENCE per finding id and labels objections
   `DISAGREE_EVIDENCE: <code citation>` or `DISAGREE_CONCERN: <epistemic
   objection>`. A confident rebuttal with no code citation cannot settle a
   concern.
6. **Evidence rule.** Every finding names a concrete trigger you produced: a
   command run through `terminal`, a code path read, a reproduction, with
   confidence and what would change your mind. Unconfirmed suspicions go to
   UNVERIFIED — never dropped, never promoted to findings.
7. **Reconcile, then fix forward.** Record the disposition of every C
   verdict: accept and fix, or reject with reason and evidence. Escalate
   unresolved concerns on CRITICAL/HIGH findings to a human arbiter. Fix
   CRITICAL/HIGH first, re-review the diff after fixes, and stay in scope.

## Pitfalls

- Rubber-stamping: confirming the code works instead of hunting how it fails.
- Reviewing your own summary instead of the artifact.
- Skipping C, or using the same model family for R and C without recording it.
- False consensus: C agreeing with weak findings, or yielding to a confident
  rebuttal with no code citation.
- Findings without reproducible evidence ("looks vulnerable").
- Blending lenses into one pass, or silently skipping a lens.
- Inflating or under-rating severity.
- Silent drops in reconciliation; out-of-scope fixes introduced as
  "improvements".
- Declaring done with CRITICAL/HIGH findings open, or fixing them without a
  re-review of the diff.

## Verification

- Every core lens appears in the report as COVERED or SKIPPED with a reason.
- Every finding carries a reproducible trigger (command, code path, or
  reproduction) with confidence and a would-change-mind condition; anything
  unconfirmed sits in UNVERIFIED.
- Every C verdict has a recorded disposition; unresolved CRITICAL/HIGH
  concerns are escalated, not closed.
- The report exists at the output path below and states what was not checked.

## Output

Write the report to a file — default `docs/adversarial-review-<YYYY-MM-DD>.md`
or as directed — in the standard's format: header (scope, date, M/R/C and
model families); numbered findings (`[SEVERITY] lens — id — path:line — what
breaks — evidence — confidence — would-change-mind — fix`); UNVERIFIED
section; Reconciliation section; per-lens verdict; what was not checked.
