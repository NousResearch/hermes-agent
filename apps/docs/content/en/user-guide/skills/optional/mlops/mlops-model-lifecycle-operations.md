---
title: "Model Lifecycle Operations — Serve, evaluate, and train models reproducibly"
sidebar_label: "Model Lifecycle Operations"
description: "Serve, evaluate, and train models reproducibly"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Model Lifecycle Operations

Serve, evaluate, and train models reproducibly.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mlops/model-lifecycle-operations` |
| Path | `optional-skills/mlops/model-lifecycle-operations` |
| Version | `1.1.0` |
| Author | caentzminger |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `mlops`, `inference`, `evaluation`, `training`, `provenance` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Model lifecycle operations

Treat inference, evaluation, and training as distinct stages with explicit provenance and authorization. This skill provides workflow gates, not a fixed vendor or hardware recipe; use current runtime-specific documentation before selecting commands.

## When to Use

Use for local or remote model serving, accelerator placement, matched evaluation, trace-derived training data, and artifact promotion.

## Prerequisites

- Confirm the actual host, accelerator, runtime/SDK version, service owner, and repository/data scope.
- Identify model/dataset licensing and privacy constraints before download, transfer, evaluation, or training.
- Separate approval for private-data transfer, paid execution, training, publication, and production promotion.

## How to Run

Start with read-only discovery, then a small smoke test at the real boundary. Keep a durable run manifest and use a supervisor for work that must outlive the session. Do not equate process liveness, model inventory, or missing output with successful inference or evaluation.

## Quick Reference

| Stage | Pin and record | Acceptance evidence |
|---|---|---|
| Inference | Revision, format, tokenizer/template, backend, dtype, device | Real generation/embedding/tool smoke and resource headroom |
| Evaluation | Model pair, dataset, harness, decoding, limits, metrics | Parsed sample counts, finish reasons, metrics and uncertainty |
| Training | Reviewed dataset hash/split, model/config, job ID | Checkpoint, logs, metrics, provenance, terminal supervisor state |
| Promotion | Candidate artifact, health criteria, rollback artifact | Explicit approval and verified rollback path |

## Procedure

1. **Discover and pin.** Verify host, accelerator/runtime, current service ownership, resource headroom, model revision and format, tokenizer/template, dataset, harness, decoding, and success criteria. Mutable model aliases and mismatched settings can conceal regressions.
2. **Check licensing and privacy.** Verify model and dataset usage terms. Keep raw/private data outside public source checkouts. Redact and review trace-derived data before training; retain provenance without publishing sensitive content.
3. **Smoke test.** Use a fresh process and exact snapshot where practical. Verify the real consumer boundary and the behavior required (generation, embeddings, vision, or tool calls). Record exit status and parse the actual result artifact before scaling.
4. **Control resources.** Check weights, KV cache, projectors, buffers, disk, host memory, accelerator memory, temperature, and co-resident workloads. Read launcher/concurrency policy before loading a second model. If headroom or policy is unclear, stop and present a monitored test versus a service switch; do not silently disrupt a live service.
5. **Evaluate matched settings.** Start with a few samples and one worker. Match revisions, formats, devices, sample limits, decoding and metrics. Inspect truncation, finish reasons, sample counts, uncertainty and failure category. Separate model, harness, scorer, environment and backend failures.
6. **Train only reviewed data.** Default to prepare-only. Export → redact → curate → split by session/task → manifest → review before execution. Preserve tool-call boundaries and the exact chat template. Use a durable supervisor for unattended work with bounded runtime, exclusive resource ownership, cancellation, heartbeat/watchdog and terminal-state recording.
7. **Promote explicitly.** Verify adapter/checkpoint, metrics, artifact hashes and tracking state before matched evaluation. Promote only after explicit approval, health checks, and a rollback artifact.
8. **Report.** Give exact revisions, backend, sample counts/results, verified resource state, artifact locations, cleanup, and blockers. Label incomplete or informal runs; never invent a score or claim a launched job produced an artifact.

## Pitfalls

- A visible device or device node does not prove the workload uses that accelerator. Confirm framework/backend and a real workload.
- Unmatched model format, prompt template, tokenizer, quantization, device, or decoding settings invalidate comparisons.
- RSS alone may not represent physical memory pressure, accelerator allocations, or shared-memory use.
- A session-scoped process handle is not durable job ownership. Record a job ID, supervisor, logs, manifest, and final status.
- Clean tool-call termination or a high tool-call count is not proof of task success.
- Do not let raw background trainers outlive their supervisor; cancel the process group and verify descendants are gone.
- Distinguish an authored smoke test from independent evaluation, and preserve ambiguous classifications for human review.

## Verification

Read and parse real run artifacts; verify requested sample counts and results, exact model/data identities, resource headroom, process/supervisor terminal state, and artifact hashes. See [inference and placement](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/mlops/model-lifecycle-operations/references/inference-and-placement.md), [evaluation and provenance](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/mlops/model-lifecycle-operations/references/evaluation-and-provenance.md), and [training and supervision](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/mlops/model-lifecycle-operations/references/training-and-supervision.md).
