---
title: "Prompt Engineering Concepts — Pick the right prompting technique for a task"
sidebar_label: "Prompt Engineering Concepts"
description: "Pick the right prompting technique for a task"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Prompt Engineering Concepts

Pick the right prompting technique for a task.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/prompt-engineering-concepts` |
| Path | `optional-skills/software-development/prompt-engineering-concepts` |
| Version | `1.0.0` |
| Author | Joerg Peetz (JPeetz), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `prompting`, `chain-of-thought`, `few-shot`, `react`, `prompt-selection`, `evaluation` |
| Related skills | [`grill-me`](../../optional/software-development/software-development-grill-me.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Prompt Engineering Concepts Skill

Maps the 20 core prompting techniques to the situations where each one earns its
tokens, and gives the exact move for each. It is a selection reference: it helps
choose and correct a technique. It does not cover injection defense, judge
calibration, or eval-harness design.

## When to Use

- Authoring or repairing a system prompt, skill body, or long task prompt
- Diagnosing one specific failure: vague output, wrong shape, unreliable
  reasoning, wrong tone, token bloat, or unparseable JSON
- Deciding between zero-shot, few-shot, chain-of-thought, tree-of-thought, ReAct
- Splitting an overloaded prompt into stages, or choosing what to sample and what
  to make deterministic

Don't use for: injection/safety hardening, judge calibration (that is eval work),
or as a substitute for running the prompt and reading the output.

## Prerequisites

None. No scripts, no network, no credentials — the skill is a reference table plus
a procedure. It applies to any provider or model; technique choice is independent
of vendor.

## How to Run

Load it with `skill_view(name="prompt-engineering-concepts")` when a prompt is
being written or debugged, then follow the procedure below. There is nothing to
execute: the deliverable is the revised prompt and the evidence from running it.

## Quick Reference

Pick a row by its When clause; apply the Exact move verbatim, then keep reading
for the ordered procedure below.

| Reach for | When | Exact move |
|---|---|---|
| Zero-shot | Common, unambiguous, one-shot task | State the task plainly, one sentence, no extra scaffolding |
| Few-shot | Format or judgment is easier to show than describe (1–5 pairs) | Paste 1–5 real input→output pairs that match the target format exactly |
| Chain-of-thought | Math, logic, multi-step reasoning, planning | Append "reason step by step, then give the final answer" |
| Role prompting | Tone, register, or domain expertise matters | Open with the persona ("You are a senior data scientist…") |
| Instruction prompting | Output is vague because the ask is vague | Rewrite the ask as explicit, imperative requirements (what/format/constraints) |
| Output formatting | Output is parsed, or must be consistent | Declare the exact shape and give one concrete example |
| Temperature control | Consistency vs. creativity — not a prompt fix | Set low (≤0.2) for deterministic, higher for varied; don't raise to fix vagueness |
| Prompt chaining | Distinct phases with different goals | Split into stages; define each stage's input and output shape |
| Self-consistency | One sample is unreliable on reasoning | Run the same question N times, majority-vote the answer |
| RAG | Answer must come from specific documents | Say "answer only from the sources, cite the chunk" and pass the documents |
| Prompt templates | Same shape reused across inputs | Parameterize the variable parts; keep the fixed instructions constant |
| Guardrails | User-facing, untrusted input, or side effects | Put refusal/allowed-policy rules before the task instructions |
| Dynamic prompting | One prompt must serve beginner/expert/pro | Branch on the audience with explicit difficulty tiers |
| ReAct | Real tasks needing tools or environment feedback | Define a thought→action→observation loop with an action schema |
| Tree-of-thought | Many plausible paths, one-shot reasoning stalls | Generate several partial solutions, evaluate each, expand the best |
| Prompt compression | Long context, repeated calls, token bills | Summarize/elide redundancy; keep only lines the output depends on |
| Multi-modal | The answer depends on an image or diagram | Pass the image and ground the ask in what it shows |
| JSON mode | Output feeds code | Enable JSON mode and validate shape + types in code afterwards |
| Prompt evaluation | You cannot tell whether a change helped | Define a rubric, run A/B on fixed inputs, record the scores |
| Prompt optimization | It works but is not good enough | Change one variable, re-run, keep whichever scores better |

## Procedure

1. **Name the failure mode** — vague output, wrong format, unreliable reasoning,
   wrong tone, token bloat, or unparsed JSON. Each maps to a different technique.
2. **Pick the smallest technique set** — one or two concepts, not six. Every added
   technique costs tokens and hides the cause of a regression.
3. **Write the prompt** with the task stated plainly and all never-rules grouped
   together, ahead of the task instructions.
4. **Run it on at least three real inputs** and read the outputs. Completion
   criterion: three inputs, three inspected outputs.
5. **Change one variable at a time**, re-run, keep the better version. Completion
   criterion: one recorded change per iteration, with the reason.
6. **Lock the shape** of anything machine-read by validating fields and types in
   code — parse, then assert the required keys and their types against a schema
   or a validator (e.g. a Pydantic/JSON-schema model), not just that it is valid
   JSON or survived a parse-and-catch. Completion criterion: the validator accepts
   the output or the prompt is rejected.

## Pitfalls

1. **Few-shot examples that disagree with the instructions** — the examples win.
   Audit them (wrong label, wrong format) before blaming the model.
2. **Chain-of-thought on tasks that do not need it** — costs latency and tokens on
   lookups and translation, and flattens creative voice.
3. **Guardrails buried at the bottom** — constraints must precede the task
   instructions, or later content overrides them.
4. **"Output JSON" with no schema** — the model invents keys. Ship the exact shape
   plus one example.
5. **Self-consistency on a non-reasoning task** — N× the cost for noise; it only
   pays where independent samples can genuinely disagree.
6. **Chaining without a contract between stages** — each stage needs a defined
   output shape, or errors compound silently.
7. **Changing several prompt elements at once** — no attribution, no learning.
8. **Trusting a "better" prompt without running it** — a prompt is a hypothesis
   until outputs are scored on real inputs.

## Verification

- Three real inputs ran, and their outputs were read
- Parsed output validated programmatically where the prompt feeds code
- Format compliance checked against the requested spec
- Token cost compared to the previous version after compressing or chaining
- Where reliability matters: N runs, success rate recorded, one variable per pass

## Reference

- `references/20-concepts-cheatsheet.md` — the source poster's 20 techniques
  transcribed with their use cases, plus the diagram note for each.
