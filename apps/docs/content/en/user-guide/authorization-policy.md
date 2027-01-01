---
sidebar_position: 9
title: "Authorization Policy"
description: "Optional toolset RBAC policy: map a verified subject on each surface to a role, and each role to an allowlist of toolsets, with owner-only capabilities and fail-closed defaults"
---

# Authorization Policy

Hermes ships an optional authorization policy, referred to as **toolset RBAC**. It answers one question at the seam where a session, a turn or a cron run is built: **which toolsets may this subject use on this surface?** The model is generic: a **subject** (a verified identity on a surface) maps to a **role** (a named allowlist of toolsets), and a role maps to **toolsets**. The owner bit (`is_owner`) sits beside the role. The same structure is built to carry multi-user and multi-tenant deployments in stage 2; stage 1 gates the agent tool surface of one deployment across the surfaces listed below. The policy is optional and off by default: with no `toolset_rbac` block in the profile configuration, Hermes behaves exactly as it does today: no filtering, no deny.

## Configuration

The policy is a **top-level** `toolset_rbac` block in the profile's `config.yaml`, next to `gateway:` and not inside it:

```yaml
toolset_rbac:
  toolset_roles:
    owner: ["*"]
    member: ["web", "vision", "todo", "clarify", "memory", "skills"]
    guest: ["web", "todo"]
  subjects:
    telegram:
      "123456789": member
    tui:
      'auth:v1:["basic","hermes","alice"]': owner
    local:
      "local:alice": member
  default_role: guest
```

The block is parsed by `gateway/toolset_access.py::load_toolset_policy`, and `_BLOCK_KEYS` accepts exactly `toolset_roles`, `subjects` and `default_role`; an unknown block key rejects the whole configuration (see [Activation and fail-closed](#activation-and-fail-closed)).

| Key | Meaning |
|---|---|
| `toolset_roles` | Map of role name to a non-empty allowlist of toolset, plugin and MCP names. Roles are defined once, globally. `*` is a wildcard: a role whose list contains `*` is an owner role, and its subject is the owner. |
| `subjects` | Per surface (`telegram`, `discord`, `slack` and the other messaging surfaces, plus `tui`, `desktop`, `web`, `acp`, `local`), a map of canonical subject id to role name. `subjects.local` grants a role only by explicit entry. |
| `default_role` | Optional role for a verified subject without an explicit entry on its surface. A wildcard role and `owner` are rejected as `default_role`. `default_role` never grants owner and never applies to `local`. |

## Activation and fail-closed

- **No `toolset_rbac` block**: the behavior is exactly today's behavior: no filter, no deny.
- **Block present and non-empty**: gating is active.
- **Block empty or invalid**: wrong type, unknown block key, unknown role, empty role, unknown toolset name, wrong `subjects` format, a non-owner role with any toolset outside `NON_OWNER_ALLOWED_TOOLSETS` (OS-equivalent or not) means gating stays active with deny and one WARNING. A present block is never treated as "off"; every rejection here is a whole-configuration rejection, and the deny applies to the owner too.

An unverified or missing identity is denied with one WARN. There is no fallback to the owner, no `default_role` for an identity that was not verified, and no remote-to-local owner promotion.

## Subject formats per surface

Every `subjects.<surface>` key must be in the canonical format of its surface. A key in the wrong format rejects the whole configuration, and gating stays active with deny and one WARN.

| Surface | Canonical subject key |
|---|---|
| Messaging (`telegram`, `discord`, `slack`, `whatsapp`, `whatsapp_cloud`, `signal`, `email`, `mattermost`, `matrix`, `sms`, `bluebubbles`, `webhook`, `msgraph_webhook`, `relay`) | The adapter-canonical `SessionSource.user_id` exactly, with no prefix (for example `123456789`) |
| `tui`, `desktop`, `web` (dashboard login) | `auth:v1:[provider,issuer,user]`, the same value as `session_identity.authenticated_subject`; never `host_owner_subject` or `principal_subject` |
| `acp` | `local:<os-subject>` (the connection's `SessionActor.subject`) |
| `local` (CLI, batch, Kanban dispatcher) | `local:<os-subject>`, only through an explicit `subjects.local` entry; no `default_role` |
| `cron` | No `subjects.cron`; the key lives on the origin surface (`subjects.<origin_platform>`) with the job's `origin.user_id` |
| `subagent` | Inherits the parent subject and the parent role; no format of its own |
| `api_server`, `hosted_room` | Closed in stage 1: no subject exists, and keys for these surfaces are rejected (stage 2: per-user token, room membership) |

## What a non-owner role may contain

The positive list for non-owners is exactly: `web`, `vision`, `todo`, `clarify`, `tts`, `image_gen`. `memory` and `skills` are allowed read-only; writing the memory store or the skills directories stays owner-only. These names come from `gateway/toolset_access.py`: `NON_OWNER_POSITIVE_TOOLSETS`, `PROFILE_WRITE_TOOLSETS`, `NON_OWNER_ALLOWED_TOOLSETS` and `OS_EQUAL_TOOLSETS`. **Owner-only: `browser`, `session_search`.**

Closed to a non-owner role as well: `*`, `browser`, `session_search`, `terminal`, `file`, `code_execution`, `delegation`, `cronjob`, `moa`, `rl`, `homeassistant`, `computer_use`, `kanban`, every MCP toolset (`mcp-<server>`) and every plugin toolset. A non-owner role that is assigned to a subject (or named as `default_role`) may list only the positive toolsets above, plus read-only `memory` and `skills`. Any other entry is not filtered out at run time: it rejects the entire configuration, and gating stays active with deny and one WARN, for the owner as well. `moa` and `rl` are not in the toolset registry at all: a role naming them is rejected as an unknown toolset name. Roles that contain `terminal`, `file` or `code_execution` are OS-equivalent: assigning such a role to a non-owner subject means the entire configuration is rejected, gating stays active with deny and one WARN, and an OS-equivalent role can only be separated by a sandbox or a separate OS account.

## Owner definition (`is_owner`)

A subject is owner (`is_owner`) when all three hold: the identity is verified, an explicit `subjects.<surface>.<id>` entry exists for it, and its role is `owner`, `*`, or a role whose list contains `*`. `default_role` never counts towards owner; owner-only profile writes cover the memory store, the skills directories and the curator.

## Ops roles and shared group sessions

Ops roles contain no `cron`/`cronjob` toolset, so cron stays owner-only: `cronjob` is not in the non-owner allowlist, and neither is `kanban`; a non-owner role that lists either one rejects the entire configuration. In a shared group session only `default_role` applies and there is no per-speaker lookup: a speaker switch inside the same shared group session does not widen the role (fail-closed), and an explicit `subjects.<surface>` entry for a member is not consulted while the session is shared.

## `hermes serve` without a login

Even single-user deployments need a login (the dashboard login) while gating is active: without a login verified=False means deny, with no fallback to local:owner. `hermes serve`, a legacy deployment token, a stdio session and a PTY child carry no verified login: verified=False means deny with one WARN; the same rule is summarised in the [Security page](./security.md).

## Cron and legacy job migration

At runtime a cron job runs with the intersection of its enabled toolsets, the role of its creator, the role of its last modifier and `platform_toolsets.cron`. Creating, changing or triggering a job is limited to its creator or an owner; each change stamps `last_modified_by`, and the run is capped by the roles of creator and last modifier. A job without a verifiable `origin.user_id` (local legacy jobs, plugin and blueprint jobs, async delivery) does not run while gating is active: deny plus one WARN, with no automatic fallback to the owner or to `default_role`.

An explicit, one-time owner takeover exists only for verified owners: `cron.jobs.adopt_job_origin(job_id, actor)` in `cron/jobs.py`, with no CLI or RPC command. It sets `origin.platform` and `origin.user_id` to the owner subject, stamps `last_modified_by`, and appends an audit record with `action: explicit_owner_takeover` to `cron/origin_migration_audit.jsonl`. A job with a verified creator origin but no stamped modifier only gets `last_modified_by` stamped (audit `migration: modifier_only`); the call raises `PermissionError` for a non-owner or unverified actor and refuses a job that already has a verified origin and modifier.

## Local surfaces: CLI, batch and Kanban workers

`subjects.local` is the only way to give the local surface a role. Without a `subjects.local` entry the local surface denies with one WARN: a batch run aborts, the Kanban dispatcher does not spawn, and the CLI gets an empty tool list `[]`. `default_role` never applies to `local`.

Operational consequence for Kanban workers: when a non-owner is entered in `subjects.local`, a managed Kanban worker does not get the `kanban` lifecycle toolset, because `kanban` is not in the non-owner positive list and the symmetric gate in `tools/toolsets.py::_select_tool_names` removes it. The worker cannot close its card with `kanban_complete` or `kanban_comment`, and the card stays `running` until the dispatcher or an operator steps in. A non-owner role cannot be given `kanban` at all: listing it rejects the whole configuration. The `subjects.local` entry has to be an owner entry (a verified subject with an explicit `subjects.local` entry whose role is `owner`, `*`, or a role whose list contains `*`). The local OS process subject has no expiry attribute; the closest equivalent is the configuration itself: an unreadable or invalid configuration keeps gating active (deny).

## Limits of the role check: the OS boundary

The role check is a guard on the tool surface, not the filesystem. Anyone who can read or write `config.yaml`, `.env`, the state database or the code on the machine can change the policy, or start `hermes`, `batch_runner.py` or Python as the OS user. Only separate OS accounts with file permissions (ACLs), or sandboxing and containers, help against that. Roles that contain `terminal`, `file` or `code_execution` are OS-equivalent and can only be separated by a sandbox or a separate OS account. The local control socket is a same-user boundary (private directory plus peer uid); for Desktop and TUI, the OS boundary of machine access is the only separation.

## Threat model and trust boundaries

### Identity sources

| Surface | Identity source | Canonical key |
|---|---|---|
| Messaging | Adapter `SessionSource.user_id`, verified at the turn seam (`gateway/run_turn.py`) | adapter-canonical user id, no prefix |
| `tui`, `desktop`, `web` | Dashboard login session (`session_identity.authenticated_subject`) | `auth:v1:[provider,issuer,user]` |
| `acp` | `SessionActor.subject` of the connection | `local:<os-subject>` |
| `local` | OS process identity (`local_surface_subject()`) | `local:<os-subject>` |
| `cron` | Job creator `origin.platform` and `origin.user_id`; `last_modified_by` for changes | key on the origin surface |
| `subagent` | Inherited from the parent | parent's key |
| `api_server`, `hosted_room` | Closed in stage 1 | none |

### What the gateway verifies itself

- OIDC login tokens through the identity provider's JWKS check; the dashboard login: Basic with scrypt password hashing plus an HMAC session token.
- The one-time WebSocket ticket, and the gateway-signed forward token: an HMAC-SHA256 over the domain-separated binding `instance_id|profile|subject|purpose|expiry`, single use and expiry-bound.
- Request bodies, query parameters and headers of a gated call never carry an identity.

### What the gateway does NOT trust

- An `auth:v1:[...]` value from a header, query, body or a `forwarded` field without the gateway signature.
- A peer label, a loopback origin or a "localhost" connection as an identity.
- `principal_subject`, `host_owner_subject` or `user_id_alt` as a subject channel.
- A deployment session token: it is not a person login.

### Stage-1 closures

- `api_server` HTTP routes (all except `/api/cron/fire`); Hosted Rooms and `groups.approve`.
- `hermes serve`, a legacy token, stdio and a PTY child without a login (`verified=False`, deny).
- Cron, `auto_resume` and heartbeat without an `origin.user_id`; plugin and blueprint jobs.
- `local` without a `subjects.local` entry; late MCP toolsets added after the policy snapshot; a review fork without a parent subject.

### Ticket, forward and loopback risks

A forward token is single-use, expires, and is bound to `instance_id`, profile, subject and purpose; a reused or tampered token denies. The WebSocket ticket is one-time and short-lived. Loopback is not identity: any process of the same OS user can reach the control socket, and a direct socket call without a forwarded login carries only a kernel peer label, never `auth:v1`, never owner.

### Stage 2

Open for a later stage: per-user tokens for `api_server`, room membership as the subject for Hosted Rooms, a multi-user dashboard login, an ACP client identity, and separating `terminal`, `file` and `code_execution` by sandbox or OS account.

## Coverage matrix and audit

The per-surface coverage matrix (13 surfaces, each with the policy test and the bypass test that guard it) and the stage-E audit report are kept with the pull request description, not in this user guide. The open-items table (B6, V4, V1/V2, D1-1, D1-2, R36) is tracked there as well.
