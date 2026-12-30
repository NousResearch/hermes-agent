---
title: "Self Hosted Service Operations — Operate self-hosted services and infrastructure safely"
sidebar_label: "Self Hosted Service Operations"
description: "Operate self-hosted services and infrastructure safely"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Self Hosted Service Operations

Operate self-hosted services and infrastructure safely.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/devops/self-hosted-service-operations` |
| Path | `optional-skills/devops/self-hosted-service-operations` |
| Version | `1.1.0` |
| Author | caentzminger |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `self-hosted`, `operations`, `containers`, `kubernetes`, `storage`, `observability` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Self-hosted service operations

Operate user-managed services through their supported control plane. This skill emphasizes evidence, scoped changes, and recovery; it does not prescribe a particular host, product version, or topology. Use `terminal`, `read_file`, and `search_files` for authorized inspection, and consult current upstream documentation before version-sensitive changes.

## When to Use

Use for Compose or Kubernetes workloads, gateways, storage transfers, migrations, observability, and service recovery. For Hermes-specific configuration, also load `hermes-integration`.

## Prerequisites

- Confirm the user authorized the target host, account, cluster/context, and action.
- Identify the supported management tool and current product/version documentation.
- Keep credentials in approved secret storage; never place them in commands, logs, committed files, or chat.

## How to Run

Start read-only. Determine the actual target and ownership before proposing a mutation. For production-adjacent changes, present exact scope, impact, backup/rollback, then wait for approval before executing.

## Quick Reference

| Concern | Evidence to collect |
|---|---|
| Deployment identity | Host/context, project root, manifests, image/revision, supervisor |
| Readiness | Workload state, dependencies, migrations, ready endpoints, consumer request |
| Data safety | Snapshot contents, source/destination bytes, required checksums |
| Change safety | Exact resource diff, authorization, rollback artifact, read-back |

## Procedure

1. **Discover.** Confirm the live host/context and canonical deployment files. Inspect listeners, workload ownership, image/build revisions, dependencies, persistent stores, and relevant environment names without printing secret values. Do not infer identity from a familiar hostname, alias, or port.
2. **Establish a baseline.** Record current routes, health behavior, workload state, data location, and the consumer path. Check user-level as well as system-level supervisors when applicable. Separate process liveness from application readiness.
3. **Protect data.** Before migration or cleanup, establish what must be retained and verify a restorable backup or snapshot. Inspect snapshot contents and compare expected files/objects; a successful backup command alone is not proof of coverage.
4. **Change narrowly.** Prefer documented manifests, APIs, and wrappers over parallel hand-written deployment logic. Pin compatible images/charts where supported. Preserve the existing working service, data, and unrelated routes until replacement behavior is proven. Scope temporary jobs, forwards, and cleanup to resources created for this task.
5. **Verify the real path.** Check dependent services, migration completion, ready endpoints, and an authenticated or otherwise representative request through the intended consumer. A running container, accepted controller condition, frontend HTTP 200, or model listing alone does not establish end-to-end health.
6. **Read back and recover.** Read the exact changed resource back, compare with the intended diff, and test rollback conditions. Preserve logs/evidence needed for an active investigation. Do not use global prune, broad volume removal, or data deletion as a generic repair.
7. **Report.** State exact target, change, health checks and results, preserved data/services, rollback status, and blockers. Distinguish verified facts from assumptions.

## Pitfalls

- A Compose command from the wrong project root can look like an empty or stopped stack; inspect the actual project and wrapper first.
- Stopped containers may hold diagnostic logs or writable-layer evidence. Inventory ownership and mounts before removal; preserve named and anonymous volumes unless separately authorized.
- Restart policies can restart manually stopped workloads. Change restart behavior deliberately before a reversible retirement.
- Environment changes may require container recreation; restart does not necessarily reload deployment environment or startup callbacks.
- A route-not-found response can prove a healthy listener, but not a working backend route. A frontend shell on an API path is not API health.
- Cross-filesystem moves are copy-plus-delete. Prefer copy, verify, then authorized source removal when integrity matters.
- Never infer absence of backup, traffic, or service from one monitoring surface; check the system's native state and relevant user-level jobs.

## Verification

Before declaring completion, verify the target's identity, dependency/readiness state, intended consumer route, data integrity at the required level, and that unrelated workloads/routes remain unchanged. See [workloads and recovery](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/self-hosted-service-operations/references/workloads-and-recovery.md), [cluster and routing](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/self-hosted-service-operations/references/cluster-and-routing.md), [gateways and observability](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/self-hosted-service-operations/references/gateways-and-observability.md), and [storage transfers](https://github.com/NousResearch/hermes-agent/blob/main/optional-skills/devops/self-hosted-service-operations/references/storage-and-transfers.md).
