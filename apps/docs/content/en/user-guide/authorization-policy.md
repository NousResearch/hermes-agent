---
sidebar_position: 9
title: "Authorization Policy"
description: "Optional toolset RBAC policy: map a verified subject on each surface to a role, and each role to an allowlist of toolsets, with owner-only capabilities and fail-closed defaults"
---

# Authorization Policy

Hermes ships an optional authorization policy, referred to as **toolset RBAC**. It
answers one question at the seam where a session, a turn or a cron run is built: **which
toolsets may this subject use on this surface?**

The model is generic: a **subject** (a verified identity on a surface) maps to a **role**
(a named allowlist of toolsets), and a role maps to **toolsets**. The owner bit
(`is_owner`) sits beside the role. The same structure is built to carry multi-user and
multi-tenant deployments in stage 2; stage 1 gates the agent tool surface of one
deployment across the surfaces listed below.

The policy is optional and off by default. With no `toolset_rbac` block in the profile
configuration, Hermes behaves exactly as it does today: no filtering, no deny.

## Configuration

The policy is a **top-level** `toolset_rbac` block in the profile's `config.yaml` — next
to `gateway:`, not inside it:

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

The block has three keys. The block is parsed by
`gateway/toolset_access.py::load_toolset_policy`, and `_BLOCK_KEYS` accepts exactly
`toolset_roles`, `subjects` and `default_role`; an unknown block key rejects the whole
configuration (see [Activation and fail-closed](#activation-and-fail-closed)).

| Key | Meaning |
|---|---|
| `toolset_roles` | Map of role name to a non-empty allowlist of toolset, plugin and MCP names. Roles are defined once, globally. `*` is a wildcard: a role whose list contains `*` is an owner role, and its subject is the owner. |
| `subjects` | Per surface (`telegram`, `discord`, `slack` and the other messaging surfaces, plus `tui`, `desktop`, `web`, `acp`, `local`), a map of canonical subject id to role name. `subjects.local` grants a role only by explicit entry. |
| `default_role` | Optional role for a verified subject without an explicit entry on its surface. A wildcard role (a role whose list contains `*`) and `owner` are rejected as `default_role`. `default_role` never grants owner and never applies to `local`. |

## Activation and fail-closed

- **No `toolset_rbac` block**: the behavior is exactly today's behavior — no filter, no deny.
- **Block present and non-empty**: gating is active.
- **Block empty or invalid** — wrong type, unknown block key, unknown role, empty role, unknown toolset name, wrong `subjects` format, a non-owner role with any toolset outside `NON_OWNER_ALLOWED_TOOLSETS` (OS-equivalent or not) — gating stays active with deny and one WARNING. A present block is never treated as "off". Every rejection here is a whole-configuration rejection: the deny applies to the owner too, not only to the non-owner role that caused it.

An unverified or missing identity is denied with one WARN. There is no fallback to the
owner, no `default_role` for an identity that was not verified, and no remote-to-local
owner promotion.

## Subject formats per surface

Every `subjects.<surface>` key must be in the canonical format of its surface. A key in
the wrong format rejects the whole configuration, and gating stays active with deny and
one WARN.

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

The positive list for non-owners is exactly: `web`, `vision`, `todo`, `clarify`, `tts`,
`image_gen`. `memory` and `skills` are allowed read-only; writing the memory store or the
skills directories stays owner-only. These names come from `gateway/toolset_access.py`:
`NON_OWNER_POSITIVE_TOOLSETS`, `PROFILE_WRITE_TOOLSETS`, `NON_OWNER_ALLOWED_TOOLSETS`
and `OS_EQUAL_TOOLSETS`.

**Owner-only: `browser`, `session_search`.**

Closed to a non-owner role as well: `*`, `browser`, `session_search`, `terminal`, `file`,
`code_execution`, `delegation`, `cronjob`, `moa`, `rl`, `homeassistant`, `computer_use`,
`kanban`, every MCP toolset (`mcp-<server>`) and every plugin toolset. A non-owner role
that is assigned to a subject (or named as `default_role`) may list only the positive
toolsets above, plus read-only `memory` and `skills`. Any other entry is not filtered out
at run time: it rejects the entire configuration, and gating stays active with deny and
one WARN — for the owner as well. `moa` and `rl` are not in the toolset registry at all:
a role naming them is rejected as an unknown toolset name.

Roles that contain `terminal`, `file` or `code_execution` are OS-equivalent. Assigning
such a role to a non-owner subject means the entire configuration is rejected: gating
stays active with deny and one WARN. An OS-equivalent role can only be separated by a
sandbox or a separate OS account.

## Owner definition (`is_owner`)

A subject is owner (`is_owner`) when all three hold:

1. the identity is verified,
2. an explicit `subjects.<surface>.<id>` entry exists for it, and
3. its role is `owner`, `*`, or a role whose list contains `*`.

`default_role` never counts towards owner. Owner-only profile writes cover the memory
store, the skills directories and the curator.

## Ops roles and shared group sessions

Ops roles (non-owner operational roles) carry no cron toolset: `cronjob` — and `kanban` —
are not in the non-owner allowlist, so cron stays owner-only.

In a shared group session only `default_role` applies. There is no per-speaker lookup: a
speaker switch inside the same shared group session does not widen the role
(fail-closed). An explicit `subjects.<surface>` entry for a member is not consulted while
the session is shared.

## `hermes serve` without a login

Even single-user deployments need a login (the dashboard login) while gating is active:
without a login verified=False means deny, with no fallback to local:owner.

`hermes serve`, a legacy deployment token, a stdio session and a PTY child carry no
verified login: verified=False means deny with one WARN. The same rule is summarised in
the [Security page](./security.md).

## Cron and legacy job migration

At runtime a cron job runs with the intersection of its enabled toolsets, the role of
its creator, the role of its last modifier and `platform_toolsets.cron`. Creating,
changing or manually triggering a job is limited to its creator or an owner; each change
stamps the modifier as `last_modified_by`, and the run is capped by the roles of creator
and last modifier.

A job without a verifiable `origin.user_id` — local legacy jobs, plugin and blueprint
jobs, async delivery — does not run while gating is active: deny plus one WARN, and no
automatic fallback to the owner or to `default_role`.

An explicit, one-time owner takeover exists only for verified owners, as a programmatic
API: `cron.jobs.adopt_job_origin(job_id, actor)` in `cron/jobs.py`. There is no CLI or
RPC command for it. The call sets `origin.platform` and `origin.user_id` to the owner
subject, stamps `last_modified_by`, and appends an audit record with
`action: explicit_owner_takeover` to `cron/origin_migration_audit.jsonl`. A job that
already has a verified creator origin but no stamped modifier keeps its origin: the call
only stamps `last_modified_by` (audit `migration: modifier_only`). It raises
`PermissionError` for a non-owner or unverified actor and refuses a job that already has
a verified origin and modifier (one-time only).

## Local surfaces: CLI, batch and Kanban workers

`subjects.local` is the only way to give the local surface a role. Without a
`subjects.local` entry the local surface denies with one WARN: a batch run aborts, the
Kanban dispatcher does not spawn, and the CLI gets an empty tool list `[]`.
`default_role` never applies to `local`.

Operational consequence for Kanban workers: when a non-owner is entered in
`subjects.local`, a managed Kanban worker does not get the `kanban` lifecycle toolset.
`kanban` is not in the non-owner positive list, and the symmetric gate in
`tools/toolsets.py::_select_tool_names` removes it from the selection. The worker then
cannot close its card with `kanban_complete` or `kanban_comment`, and the card stays
`running` until the dispatcher or an operator steps in. A non-owner role cannot be given
`kanban` at all: listing it in a non-owner role rejects the whole configuration. The
`subjects.local` entry has to be an owner entry — a verified subject with an explicit
`subjects.local` entry whose role is `owner`, `*`, or a role whose list contains `*`.

The local OS process subject has no expiry attribute. The closest equivalent is the
configuration itself: an unreadable or invalid configuration keeps gating active
(deny).

## Limits of the role check: the OS boundary

The role check protects the agent's tool surface, not the filesystem. Anyone who can
read or write `config.yaml`, `.env`, the state database or the code on the machine can
change the policy, or start `hermes`, `batch_runner.py` or Python as the OS user. Only
separate OS accounts with file permissions (ACLs) or sandboxing and containers help
against that. Roles that contain `terminal`, `file` or `code_execution` are OS-equivalent
and can only be separated by a sandbox or a separate OS account.

The local control socket is a same-user boundary (private directory plus peer uid). For
Desktop and TUI, the OS boundary of machine access is the only separation.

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

- OIDC login tokens through the identity provider's JWKS check.
- The dashboard login: Basic with scrypt password hashing plus an HMAC session token.
- The one-time WebSocket ticket.
- The gateway-signed forward token: an HMAC-SHA256 over the domain-separated binding `instance_id|profile|subject|purpose|expiry`, single use and expiry-bound.
- Request bodies, query parameters and headers of a gated call never carry an identity.

### What the gateway does NOT trust

- An `auth:v1:[...]` value from a header, query, body or a `forwarded` field without the gateway signature.
- A peer label, a loopback origin or a "localhost" connection as an identity.
- `principal_subject`, `host_owner_subject` or `user_id_alt` as a subject channel.
- A deployment session token: it is not a person login.

### Stage-1 closures

Under active gating the following are closed rather than mapped:

- `api_server` HTTP routes (all except `/api/cron/fire`); Hosted Rooms and `groups.approve`.
- `hermes serve`, a legacy token, stdio and a PTY child without a login (`verified=False`, deny).
- Cron, `auto_resume` and heartbeat without an `origin.user_id`; plugin and blueprint jobs.
- `local` without a `subjects.local` entry; late MCP toolsets added after the policy snapshot; a review fork without a parent subject.

### Ticket, forward and loopback risks

A forward token is single-use, expires, and is bound to `instance_id`, profile, subject
and purpose; a reused or tampered token denies. The WebSocket ticket is one-time and
short-lived. Loopback is not identity: any process of the same OS user can reach the
control socket, and a direct socket call without a forwarded login carries only a kernel
peer label — never `auth:v1`, never owner.

### Stage 2

Open for a later stage: per-user tokens for `api_server`, room membership as the subject
for Hosted Rooms, a multi-user dashboard login, an ACP client identity, and separating
`terminal`, `file` and `code_execution` by sandbox or OS account.

## Coverage matrix and open items

Each gated surface from the stage-E audit, with the policy test and the bypass test that
cover it (paths relative to the repository root; test files under `tests/gateway/`).

| Surface | Identity source | Policy test | Bypass test |
|---|---|---|---|
| TUI-RPC (TUI/Desktop/Web RPC: `shell.exec`, `config.set`, `tools.*`, `yolo`, `approvals`) | Dashboard session login, verified through `proof_from_identity(transport.auth_identity)` (`tui_gateway/rbac_owner_gate.py`); format `auth:v1:[provider,issuer,user]` | `test_rbac_surfaces.py::test_tui_factory_filters_by_login_subject`; role filter in `tui_gateway/agent_factory.py` | `test_rbac_no_bypass_paths.py::test_a_tui_rpc_without_login_denies_with_one_warning`; `test_b_tui_rpc_request_params_never_grant_a_role`; `test_rbac_local_surfaces.py::test_serve_without_login_denies_with_one_warning` |
| TUI second paths (B1-B6, Vault V1-V9) | The same login session, format `auth:v1:[provider,issuer,user]`; owner-only second paths go through `owner_denied()` to `is_owner` (`tui_gateway/rbac_owner_gate.py`). Exceptions: B6 `skills.reload` and V4 `vault.lock` (stage 2); V1/V2 `vault.list`/`vault.sources` are metadata reads with no role decision | `test_rbac_no_agent_paths.py::test_tools_configure_non_owner_is_denied`; `test_rbac_proxy_paths.py::test_dashboard_forward_actor_reads_only_the_verified_session` | `test_rbac_no_bypass_paths.py::test_a_vault_write_commands_need_the_owner_and_warn_once`; `test_a_connector_account_writes_need_the_owner_and_warn_once`; `test_a_i2_tui_rpc_owner_gate_asks_is_owner` |
| ACP | Connection `SessionActor.subject` through `principal_subject` (`gateway/session_policy.py`); format `local:<os-subject>`, never the process OS user | `test_rbac_surfaces.py::test_acp_session_filters_by_session_actor_subject`; `test_rbac_identity_deny.py::test_acp_session_without_actor_subject_denies_with_default_role_set` | `test_rbac_no_bypass_paths.py::test_a_acp_without_actor_subject_denies_with_one_warning`; `test_b_a_non_canonical_subject_key_rejects_the_block_and_denies` |
| Cron (creator, content, fire) | Creator: job `origin.user_id` (adapter-canonical user id of the origin platform), plus `last_modified_by` as verified subject; checked in `_apply_cron_rbac` (`cron/scheduler.py`); no `subjects.cron`, the fire token authenticates only the scheduler (`gateway/cron_fire.py`), the run itself passes `_apply_cron_rbac` | `test_cron_rbac_runtime.py::test_creator_role_caps_job_toolsets`; `test_cron_rbac_content.py::test_creator_can_update_and_trigger` | `test_rbac_no_bypass_paths.py::test_a_cron_without_creator_identity_denies_with_one_warning`; `test_a_cron_without_modifier_identity_denies_with_one_warning`; `test_b_cron_job_request_toolsets_are_capped_by_the_creator_role`; `test_c_a_stale_origin_user_id_denies_the_run_and_takeover_needs_the_owner` |
| Subagents (delegate_task, background review fork) | Inherited parent subject `parent._rbac_subject` (no channel of its own, `agent/subagents/toolsets.py`); format of the parent agent | `test_subagent_rbac.py::test_child_toolsets_are_parent_intersect_role`; `test_subagent_rbac.py::test_background_review_fork_inherits_capped_toolsets` | `test_rbac_no_bypass_paths.py::test_a_subagent_without_parent_subject_gets_no_tools_with_one_warning`; `test_subagent_rbac.py::test_parent_without_verified_subject_gets_no_tools` |
| Tickets (login proof, grant, socket admission) | Login subject of the grant, proven by the gateway-signed forward token (`gateway/login_proof.py`, `gateway/runtime_bootstrap.py`); format `auth:v1:[provider,issuer,user]`; a peer, loopback or Desktop label is never a login and never owner (`gateway/toolset_access.py`) | `test_rbac_tickets.py::test_own_login_subject_non_owner_gets_its_role_and_no_owner_rights`; `test_rbac_login_proof.py::test_control_socket_forwarded_login_needs_the_gateway_signed_token` | `test_rbac_no_bypass_paths.py::test_a_ticket_grant_without_subject_is_denied_with_one_warning`; `test_b_a_tampered_forward_token_and_ticket_mac_deny_with_one_warning`; `test_c_an_expired_bootstrap_ticket_and_forward_token_deny_with_one_warning`; `test_c_a_spent_or_expired_ws_ticket_proves_no_login` |
| CLI/Batch (CLI, `run_agent`, batch, Kanban dispatcher) | OS process identity through `local_surface_subject()` (`gateway/toolset_access.py`); format `local:<os-subject>`, role only through an explicit `subjects.local` entry (`local_surface_policy`/`local_surface_toolsets`); the Kanban dispatcher spawns only with an entry (`hermes_cli/kanban_db_dispatch.py`) | `test_rbac_local_surfaces.py::test_run_agent_cli_toolsets_are_filtered_by_the_local_role`; `test_rbac_local_surfaces.py::test_batch_toolsets_are_cut_by_the_local_role`; `test_rbac_local_surfaces.py::test_local_surface_subject_is_the_verified_os_process_identity` | `test_rbac_no_bypass_paths.py::test_a_local_cli_without_local_entry_denies_with_one_warning`; `test_a_local_batch_kanban_seam_without_local_entry_denies_with_one_warning`; `test_b_a_non_canonical_subject_key_rejects_the_block_and_denies` |
| Messaging (turns, `/bg`, `/refine`, `/tools`, heartbeat, shared group session) | `SessionSource.user_id` of the adapter (adapter-canonical user id, for example telegram `12345`), verified at the turn seam `gateway/run_turn.py`; `principal_subject`, the host owner and `user_id_alt` never count | `test_rbac_surfaces.py::test_messaging_member_role_filtered`; `test_rbac_surfaces.py::test_shared_group_session_uses_default_role_only`; the read paths `/tools` and `/refine` use the same role-filtered source (`gateway/session_info_reads.py`) | `test_rbac_no_bypass_paths.py::test_a_messaging_without_user_id_denies_with_one_warning`; `test_rbac_identity_deny.py::test_messaging_alt_id_is_not_the_subject_channel`; `test_rbac_identity_deny.py::test_messaging_subject_never_reads_host_owner_or_principal_subject` |
| api_server HTTP (stage 1 closed) | Stage 1 closed: no subject, `subjects.api_server` is rejected when the block is loaded (`tests/gateway/test_rbac_subject_format.py`); bearer token, claim headers and request parameters never count (`gateway/platforms/api_server_rbac_gate.py`) | `test_rbac_stage1_closed.py::test_post_runs_denied_under_gating_before_state`; `test_rbac_stage1_closed.py::test_closed_api_routes_denied_under_gating` | `test_rbac_no_bypass_paths.py::test_a_api_server_http_closed_route_denies_with_one_warning`; `test_b_runs_request_params_never_grant_role_or_toolsets`; `test_rbac_identity_deny.py::test_api_server_valid_bearer_with_default_role_and_owner_entries_is_denied` |
| Hosted Rooms (stage 1 closed) | Stage 1 closed: no room subject, `subjects.hosted_room` is rejected; hangs only on the runner chokepoint `gateway/run_turn_runner.py` (`_hosted_room_stage1_result`); D1-3 `retry_room_task` (`tui_gateway/hosted_room_service.py`) and D1-4 `groups.send`/`groups.retry`/`groups.continue` (`gateway/session_group_controls.py`) only trigger through that chokepoint; D1-5 `groups.approve` is stage-1 closed | `test_rbac_stage1_closed.py::test_hosted_room_turn_refused_under_gating`; `test_rbac_stage1_closed.py::test_room_refusal_fail_closed_on_policy_load_error` | `test_rbac_no_bypass_paths.py::test_a_hosted_room_turn_refuses_with_one_warning`; `test_rbac_stage1_closed.py::test_groups_approve_denied_under_gating` |
| Proxy/Forward (dashboard HTTP to gateway, control-socket forwarding) | Forwarded login from the verified dashboard session (`dashboard_forward_actor`, `gateway/toolset_access.py`, reads only `request.state.session`) or the gateway-signed forward token; format `auth:v1:[provider,issuer,user]`; headers, query, body and peer label never count (`gateway/rbac_forward_gate.py`) | `test_rbac_proxy_paths.py::test_owner_verbs_allow_the_signed_in_owner`; `test_rbac_proxy_paths.py::test_cron_run_now_creator_non_owner_is_allowed`; `test_rbac_proxy_paths.py::test_forwarded_call_without_login_never_falls_back_to_the_peer` | `test_rbac_no_bypass_paths.py::test_a_forwarded_verb_without_login_denies_with_one_warning`; `test_b_forged_header_query_and_body_logins_never_count_for_a_forward`; `test_b_an_asserted_forwarded_login_claim_is_refused_without_gateway_proof`; `test_rbac_identity_deny.py::test_forged_dashboard_session_stamps_never_verify_at_the_policy_seam` |
| Control Socket (gateway control server, forwarding) | Forwarded `actor_subject`: `auth:v1:[provider,issuer,user]` from the gateway-signed, single-use forward token (`gateway/control_socket.py` to `forward_login_scope`); a direct socket call without `actor_subject` gets the kernel peer label (never `auth:v1`, never owner; `peer_actor_subject`, `gateway/toolset_access.py`) | `test_rbac_proxy_paths.py::test_private_forwarded_verb_sees_the_verified_login_through_the_core`; `test_rbac_proxy_paths.py::test_forwarded_verb_token_is_single_use`; `test_rbac_proxy_paths.py::test_direct_socket_call_with_owner_login_passes` | `test_rbac_no_bypass_paths.py::test_a_control_socket_forward_without_login_denies_with_one_warning`; `test_c_an_expired_bootstrap_ticket_and_forward_token_deny_with_one_warning`; `test_rbac_proxy_paths.py::test_direct_socket_call_with_foreign_actor_subject_is_rejected`; `test_rbac_login_proof.py::test_peer_ticket_subjects_are_never_auth_v1_and_never_owner` |
| Shell Hooks (`agent/shell_hooks/spawn.py`) | `current_subject()` (`gateway/toolset_access.py`): the bound turn subject (messaging `SessionSource.user_id` or verified login `auth:v1:[provider,issuer,user]`), otherwise the OS process subject `local:<os-subject>`; unverified means deny, owner-only through `is_owner` (`agent/shell_hooks/spawn.py`) | `test_rbac_d3_surfaces.py::test_shell_hook_decides_through_the_central_policy_core`; `test_rbac_d3_surfaces.py::test_shell_hook_owner_runs`; `test_rbac_d3_surfaces.py::test_shell_hook_non_owner_is_skipped` | `test_rbac_no_bypass_paths.py::test_a_shell_hook_without_owner_identity_is_skipped_with_one_warning`; `test_rbac_d3_surfaces.py::test_shell_hook_os_process_subject_without_entry_is_skipped`; `test_rbac_d3_surfaces.py::test_shell_hook_skipped_result_contributes_nothing_even_fail_closed` |

### Open items

| Id | Surface | Reason | Stage |
|---|---|---|---|
| B6 | `skills.reload` (`tui_gateway/methods_tools.py`) | Rescan of the skill directories; grants no toolsets and writes no profile config; the directories are writable only through `skills.manage` (owner-gated) | Stage 2 (only if skills themselves carry roles) |
| V4 | `vault.lock` (`tui_gateway/methods_vault.py`) | Revokes access, widens no capability | Stage 2 |
| V1/V2 | `vault.list`/`vault.sources` (`tui_gateway/methods_vault.py`) | Metadata reads without secret values, no role decision; covered by `test_rbac_no_bypass_paths.py::test_a_vault_metadata_reads_stay_open_without_login` | Open (no role surface) |
| D1-1 | `GET/DELETE /v1/responses/{id}` (`gateway/platforms/api_server_openai_routes.py`) | Read and delete route on stored response data; no agent build, no execution | Stage 2 |
| D1-2 | `/api/sessions` CRUD (`gateway/platforms/api_server.py`) | Row CRUD without an agent build; the executing routes `/chat` and `/chat/stream` are stage-1 closed | Stage 2 |
| R36 | `scripts/ci/prompt_surface.py` | CI script without a session or user id, no product path | Never |
| - | api_server HTTP, Hosted Rooms | Stage 1 closed (no subject in the block schema); a per-user token (api_server) and room membership (Hosted Rooms) arrive with their own introduction | Stage 2 (per-user token, room membership) |
