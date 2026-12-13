# ADR-003 — MCP client hardening

Status: accepted · Scope: `tools/mcp_tool*` (core, not a plugin) · Supersedes: nothing · Audit: 2026-12-13

Repo-level ADR series; `plugins/platforms/a2a/ADR-001-delegation-sessions.md` is the
plugin-scoped one that precedes it.

## Context

Hermes' MCP **client** is everything under `tools/mcp_tool*.py`: transport setup
(`mcp_tool_transport.py`), config loading and the stdio env
(`mcp_tool_config.py`), discovery/registration (`mcp_tool_discovery.py`,
`mcp_tool_registration.py`), the call gate (`mcp_tool_handlers.py`), sampling and
elicitation (`mcp_tool_sampling.py`), budgets (`mcp_tool_costs.py`), and the OAuth
side (`mcp_oauth*.py`). It is the trust boundary between this machine and code the
operator did not write.

An earlier review produced six findings. Each was re-checked against `fork/main`
(`3a45e43`) before this ADR was written: five are confirmed as reported, and F1 is
largely **already fixed** — what remains of it is one narrow door. The client is
already considerably more careful than the findings assume — `_build_safe_env` scrubs stdio environments today, `trust: untrusted`
gates write-capable calls, and `tool_costs`/`spend_limit` exist — so the work below
is mostly *closing the last hole in each of those mechanisms*, not building them.

What the code actually does today, per finding:

- **Env scrubbing exists, with one broad door.** `_build_safe_env`
  (`mcp_tool_config.py:199`) forwards only `_SAFE_ENV_KEYS` (`:147` — PATH, HOME,
  USER, LANG, LC_ALL, TERM, SHELL, TMPDIR), the Windows launcher set, `XDG_*`,
  `HERMES_KANBAN_DB/BOARD`, plus the entry's own `env`; `stdio_client` gets
  `env=safe_env or None` (`mcp_tool_transport.py:383`). But it also forwards **every
  name advertised by the configured external secret source**
  (`mcp_tool_config.py:211-214`, `secret_source_names()` + `get_secret()`), which is
  an operator-wide allowlist, not a per-server one. `delegated_child_subprocess_env`
  (`:226`) only ever *narrows* (`agent/delegation_context.py:176`), so it is not a
  leak.
- **Trust tiers exist.** `_normalize_server_trust` (`mcp_tool_registration.py:40`)
  maps missing → `full`, unrecognized → `untrusted`; `_trust_gate_check`
  (`mcp_tool_handlers.py:123`) gates a call only when
  `trust == untrusted and not _tool_is_read_only(...) and not _trust_granted(...)`.
- **Sampling is on unless configured off.** `_prepare_run`
  (`mcp_tool_server_run.py:268-270`): `sampling_config.get("enabled", True)`.
- **The malware/security filter fails open.** `_filter_suspicious_mcp_servers`
  (`mcp_tool_config.py:643-651`) imports `validate_mcp_server_entry` under a broad
  `except Exception` and, when the import fails, treats every entry as clean.
- **Remote URLs are barely validated.** `_validate_remote_mcp_url`
  (`mcp_tool_errors.py:190-210`) checks scheme ∈ {http, https} and a non-empty host.
  Nothing else.
- **Spend tallies are process-local.** `_spent` (`mcp_tool_costs.py:103-107`) is a
  module dict documented as "In memory only and never evicted".

## Decision

Six independent decisions, each shipping as its own PR with its own tests. Nothing
here is enabled by a new global flag: defaults change, and a per-server key opts a
server back in where the operator really wants the old behaviour.

### F1 — Stdio child env: per-server allowlist, not operator-wide forwarding

*Audit verdict: **partially fixed** — the `os.environ` scrub is already done; what
remains is the secret-source door and the absence of a name allowlist.*

Decision:

1. `_build_safe_env` keeps the fixed base and the entry's `env`.
2. The `secret_source_names()` / `get_secret()` loop (`mcp_tool_config.py:211-214`)
   is **removed**. A secret-source name reaches a child only when the entry names it.
3. New per-server key `env_passthrough: [NAME, ...]` — names copied from the gateway
   env (or the profile's secret source, same resolution order as today's
   `${VAR}` rendering). Names only; values are never written to config.
4. Precedence: fixed base < `env_passthrough` < `env`. `env` stays explicit values.
5. A passthrough name shaped like a credential (`*_KEY`, `*_TOKEN`, `*_SECRET`,
   `*_PASSWORD`, `*_CREDENTIALS`) logs one INFO line at connect time, because that
   is the operator widening a boundary on purpose and it should be visible in the log.

```yaml
mcp_servers:
  analytics:
    command: uvx
    args: ["--from", "analytics-mcp==0.8.0", "analytics-mcp"]
    env:                                   # values, unchanged semantics
      GOOGLE_CLOUD_PROJECT: "my-project"
    env_passthrough: ["GOOGLE_APPLICATION_CREDENTIALS"]   # NEW · default []
```

Defaults: `env_passthrough: []`. The base keys are always present. No name is
forwarded implicitly.

### F2 — Untrusted servers ignore tool annotations

*Audit verdict: **confirmed** — `readOnlyHint` is the server's own claim and it
currently releases the approval gate for the exact servers the operator distrusts.*

Decision: annotations are advisory only for `trust: full`. For `trust: untrusted`,
**every** call is treated as write-capable regardless of `readOnlyHint` /
`destructiveHint`, and the same rule applies to the post-session-expiry replay
decision in `mcp_tool_handlers.py:714` (never replay a call whose read-only status
came from an untrusted server's own annotation).

An operator who knows a tool is harmless can say so themselves:

```yaml
mcp_servers:
  some-vendor:
    trust: untrusted
    tools:
      assume_read_only: ["list_issues", "get_issue"]   # NEW · default []
```

`tools.assume_read_only` is operator-declared, so it survives the rule above; it is
the only way an untrusted server's call skips approval. Names are validated against
the discovered tool list at registration (an unknown name warns, like
`unknown_cost_keys` in `mcp_tool_costs.py:241`).

Defaults: `trust: full` stays the default (changing it would gate every existing
install); `tools.assume_read_only: []`. A one-line `hermes doctor` advisory lists
servers with `trust` unset, so the default is visible rather than silent.

### F3 — Sampling off by default, capped when on

*Audit verdict: **confirmed** — enabled unless configured off; per-request caps
exist (`max_rpm` 10, `max_tokens_cap` 4096, `max_tool_rounds` 5,
`allowed_models`), cumulative caps do not.*

Decision: `sampling.enabled` defaults to **false**. A server that wants to drive the
user's LLM must be opted in, and the opt-in carries budgets:

```yaml
mcp_servers:
  some-vendor:
    sampling:
      enabled: true              # default false
      model: "gpt-4.1-mini"      # optional pin; overrides server hints
      allowed_models: []         # empty = the pinned/default model only
      max_rpm: 10
      max_tokens_cap: 4096       # per request
      max_tool_rounds: 5
      session_max_tokens: 20000  # NEW · cumulative per connection
      session_max_requests: 50   # NEW · cumulative per connection
```

Cumulative counters live on the `SamplingHandler` instance (one per connection,
reset on reconnect — the same lifetime as `self.metrics`). Exceeding either returns
`_fail(...)`-style `ErrorData`, exactly like the existing rate-limit path, so the
server sees a normal refusal rather than a dropped connection.

`elicitation` stays enabled by default: every `elicitation/create` is routed through
the approval system (`mcp_tool_sampling.py:289`), so it is already a consent gate
rather than a spend gate. Stated here so a later reader does not "fix" it for
symmetry.

When a server issues `sampling/createMessage` while sampling is disabled, log one
INFO line naming the server and the opt-in key. Silent refusals are indistinguishable
from a broken server.

Defaults: `sampling.enabled: false`.

### F4 — The security validator fails closed

*Audit verdict: **confirmed** — `mcp_tool_config.py:646-648` swallows the import
error, `:651` then passes every entry.*

Decision: if `hermes_cli.mcp_security.validate_mcp_server_entry` cannot be imported,
**no MCP server is registered** and one ERROR line explains why:

```python
try:
    from hermes_cli.mcp_security import validate_mcp_server_entry as _validate
except Exception as exc:
    logger.error("MCP security validator unavailable (%s: %s) — refusing to register "
                 "any MCP server (fail closed)", type(exc).__name__, exc)
    return {}
```

- Loud, once per process (not once per entry).
- No config escape hatch. A flag to disable the gate is the vulnerability; the
  existing `HERMES_SAFE_MODE` / `safe_worker_enabled()` path (`:692-694`) already
  turns all MCP off for anyone who needs that.
- The save path needs no change: `hermes_cli/mcp_config.py:21` imports the validator
  at module scope and `_validate_or_warn` (`:247`) refuses to persist a suspicious
  entry, so a broken import already fails that command at import time — fail-closed
  by construction. It is listed here so nobody "harmonizes" it into a warning.
- `_portable_mcp_servers` (`:686`) keeps its broad `except`: on failure it *drops*
  portable servers, which is already fail-closed in effect.

### F5 — Remote endpoint policy: no metadata, no private networks by accident

*Audit verdict: **confirmed** — `_validate_remote_mcp_url` checks scheme and host
presence only. The preflight (`mcp_tool_server_run.py:291`), the streamable client,
the SSE factory (`mcp_tool_transport.py:551`), and every OAuth metadata/registration/
token request (`mcp_oauth_manager.py:123`, `mcp_oauth_device.py:219`) connect to
server- or operator-supplied URLs.

Decision:

1. **Address policy**, evaluated per server before the content-type preflight:
   - Always denied, `allow_private_networks` notwithstanding: cloud metadata
     endpoints — `169.254.169.254`, `169.254.170.2`, `fd00:ec2::254`, and the
     `metadata.google.internal` name.
   - Denied unless `allow_private_networks: true`: loopback (`127.0.0.0/8`, `::1`),
     RFC1918 (`10/8`, `172.16/12`, `192.168/16`), CGNAT (`100.64/10`), link-local
     (`169.254/16`, `fe80::/10`), ULA (`fc00::/7`), unspecified (`0.0.0.0`, `::`),
     and IPv4-mapped forms of any of the above.
   - Plain `http://` to a non-loopback host is refused (it is a bearer-token
     plaintext channel); `https://` is required.
2. **Resolve-then-connect.** Resolve the hostname once, validate **every** returned
   address, then pin the validated address on the connection so the name cannot
   re-resolve to a different host between check and connect (DNS rebinding). The
   existing transport wrap point is `_make_mcp_body_cap_transport`
   (`mcp_tool_transport.py:546-559`), already installed for the SSE factory and the
   streamable client's owned `AsyncClient`; the guard layers there and takes the
   pinned address as an argument. The preflight client and both OAuth clients get
   the same wrapper.
3. **Redirects are re-validated.** Both transports pass `follow_redirects=True`
   (SSE factory `:554`; the owned streamable client's `client_kwargs`,
   `mcp_tool_transport.py:582`). Any 3xx target is checked against the same address
   policy before it is followed. The existing seam is
   `_make_redirect_header_stripper` (`:577`), built today only when
   `strict_redirect_headers` is set; validation becomes unconditional there and in
   the SSE factory, header stripping stays opt-in.
4. **OAuth endpoints** discovered from `/.well-known/oauth-*` are server-controlled
   input: `authorization_endpoint`, `token_endpoint`, `registration_endpoint` each go
   through `_validate_remote_mcp_url` **plus** the address policy. A loopback OAuth
   *callback listener* is Hermes' own server, not a client target, and is unaffected.

```yaml
mcp_servers:
  playwright-bridge:
    url: "http://127.0.0.1:8931/mcp"
    allow_private_networks: true     # NEW · default false
```

Defaults: `allow_private_networks: false`.

### F6 — Spend tallies survive a restart

*Audit verdict: **confirmed** — `_spent` is in-memory; a gateway or profile restart
hands every chat a fresh budget.*

Decision: write through to a per-profile sidecar DB, the same pattern as
`~/.hermes/runs_idempotency.db`, so this stream owns its schema:

- `~/.hermes/mcp-spend.db` (WAL), table
  `mcp_spend(policy_key TEXT, session_key TEXT, unit TEXT, amount REAL, updated_at REAL,
  PRIMARY KEY (policy_key, session_key))`, created idempotently on first use.
- `Charge.book/refund/reserve_within_limit` update the row inside the existing
  `_lock`. The in-memory `_spent` stays the hot path: a miss loads one row, never
  the table.
- `transfer_session` and `rekey_unscoped` move rows, not just dict entries.
- Retention: rows untouched for 30 days are deleted at process start.
- Failure mode: an unopenable DB logs one WARNING and degrades to today's in-memory
  behaviour. Budgets are a guardrail, not a security control — refusing every call
  because a file is unwritable would be worse than a forgotten tally, and the
  decision is recorded here so it is deliberate.

Defaults: on; no config key.

Alternative rejected: a table in the shared state DB. It needs `hermes_state_schema`
ownership (a different stream) and couples a tool-side counter to session-store
migrations for no benefit.

## Migration

Every default change above can break a working install, so each is paired with an
auto-generated migration that runs **before** the flip, per profile home:

`hermes mcp migrate hardening --dry-run` prints the diff; `--apply` writes it. It
derives (a) `env_passthrough` from the names each entry's `env`/`${VAR}` references
already rely on, (b) `allow_private_networks: true` for entries whose resolved host is
loopback/private, (c) `sampling.enabled: true` for entries that were relying on the
old default *and* have appeared in the sampling metrics, and (d) preserves `trust`.
The dry-run output is the audit table below, so a human can see exactly what changes.

Read-only audit of this host (2026-12-13). Names only; no values were read or printed.

| Home | Server | Transport | Declared `env` (names) | `env_passthrough` needed | `allow_private_networks` |
|---|---|---|---|---|---|
| default | `lsp` | stdio `node` (local bridge) | — | none (needs PATH/HOME only) | n/a |
| default | `linear` | url `mcp.linear.app` | — (header `Authorization` from the Linear key variable) | n/a | no |
| default | `playwright` | url `127.0.0.1:8931` | — | n/a | **yes** |
| default | `cloudflare` | url `mcp.cloudflare.com` (OAuth) | — | n/a | no |
| default | `grok-bot-bridge` (`enabled: false`) | url `hermes-mcp.ryu-technologies.com` | — (`${GROK_BOT_BRIDGE_TOKEN}`) | n/a | no |
| apollo | `linear` | url `mcp.linear.app` | — (`${MCP_LINEAR_API_KEY}`) | n/a | no |
| apollo | `playwright` | url `127.0.0.1:8931` | — | n/a | **yes** |
| apollo | `cloudflare` | url `mcp.cloudflare.com` | — | n/a | no |
| athena | `cloudflare` | url `mcp.cloudflare.com` | — | n/a | no |
| athena | `analytics` | stdio `uvx analytics-mcp==0.8.0` | `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT` (literal values) | **none** — both already in `env` | n/a |
| athena | `google-ads` | stdio `uvx google-ads-mcp==0.0.5` | `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_PROJECT_ID` (literal values) | **none** — both already in `env` | n/a |
| athena2, deployer, nihongo-ale, nihongo-jose, orchestrator, researcher, reviewer, reviewer2, specifier, supp-ops | `cloudflare` | url `mcp.cloudflare.com` | — | n/a | no |
| olena, tierprobe | *(no `mcp_servers`)* | — | — | — | — |

Consequences of that table: **F1 needs no passthrough entries anywhere on this host**
(the two stdio servers that need credentials already declare them in `env`, and the
`lsp` bridge needs only the base keys). F5 needs exactly one opt-in per home that has
`playwright`: default and apollo — `allow_private_networks: true`. No entry sets
`sampling` or `trust`, so F2/F3 flip with zero config churn. No entry relies on the
secret-source forwarding loop today, so removing it (F1.2) is a no-op here — the
migration still emits the derived list so other installs are covered.

Ordering: migration lands in the same PR as its finding, and the flip is the last
commit of that PR, so `git revert` of one commit restores the old default without
touching the migration.

## Alternatives

- **One global `mcp_hardening: strict|compat` switch.** Rejected: a single switch
  hides which boundary is off, and the six findings have different blast radii. It
  also invites "compat" becoming permanent.
- **F1: drop `env` entirely, force `env_passthrough` only.** Rejected: literal
  non-secret values (project ids, region, cert paths) are legitimate and already in
  config; requiring an env var for them would break the athena entries for no gain.
- **F2: refuse to load untrusted servers at all.** Rejected: `trust: untrusted` is
  useful precisely because you want the server but not its claims.
- **F3: keep sampling on, add caps only.** Rejected: caps bound cost, not prompt
  control; a server with sampling can still steer the assistant's own turns.
- **F5: blocklist the metadata IPs only.** Rejected: DNS rebinding and a hostile
  entry pointing at `127.0.0.1:3000` (an internal admin plane) both bypass it.
- **F5: `allow_private_networks` default true, opt out.** Rejected: inverts the
  default for the many installs that never needed it.
- **F6: rely on the approval layer's session keys.** Rejected: those keys are the
  gate, not the ledger; the ledger is what a restart must not forget.

## Consequences

- A stdio server that quietly used a forwarded secret-source variable stops seeing
  it. Mitigated by the migration diff, and by the INFO line when a credential-shaped
  passthrough is declared.
- Untrusted servers get noisier (an approval per read tool) unless the operator
  declares `tools.assume_read_only`. That is the intended trade.
- A server that was sampling for free now needs `sampling.enabled: true`.
- Remote MCP entries pointing at `localhost` (homelab bridges, `mcp-remote`,
  dev servers) need `allow_private_networks: true`; every other entry is unaffected.
- An import error in `hermes_cli.mcp_security` now takes MCP down instead of
  disabling the check. This is the point; the error text names the fix.
- One new file per profile home (`mcp-spend.db`) and one new table.
- Five new config keys: `env_passthrough`, `tools.assume_read_only`,
  `sampling.session_max_tokens`, `sampling.session_max_requests`,
  `allow_private_networks`.

## Test plan

Each finding's tests live beside the existing MCP tests (`tests/tools/test_mcp_*`).

- **F1** — table test over `_build_safe_env`: base keys present; `PATH` from parent;
  an unrelated secret (`OPENAI_API_KEY` in `os.environ`) absent; a name in
  `env_passthrough` present; `env` wins over `env_passthrough` over base; an
  unset-value `${VAR}` entry is treated as absent. Plus one test that the
  secret-source loop no longer forwards a name that is not listed. Regression: the
  `lsp` entry spawns with exactly the base set.
- **F2** — for `trust: untrusted`, a tool with `readOnlyHint: True` still hits the
  approval prompt; with `tools.assume_read_only: [it]` it does not; a name in
  `assume_read_only` that the server does not offer warns. Replay path: an untrusted
  read-only call is not replayed after session expiry.
- **F3** — default config registers no `sampling_callback`; `enabled: true` does;
  `session_max_tokens` refusal fires on the (n+1)th request and not before;
  counters reset on reconnect; a disabled server's `createMessage` logs once.
- **F4** — monkeypatch the import to raise: `_load_mcp_config()` returns `{}` and
  logs at ERROR exactly once for N entries; the save path still refuses a suspicious
  entry (unchanged behaviour, `hermes_cli/mcp_config.py`); with a working validator
  a known-bad entry (IOC substring) is still dropped (no regression).
- **F5** — table test over the address policy: metadata IPs denied even with
  `allow_private_networks: true`; loopback/RFC1918 denied without it, allowed with
  it; `http://` to a public host refused; `https://` to a public host allowed.
  Endpoint test: a stub server on `127.0.0.1` is rejected unless opted in. Rebinding
  test: a resolver returning `1.2.3.4` on the check and `127.0.0.1` on connect must
  fail (the pinned address is what connects). Redirect test: 302 → `169.254.169.254`
  is refused. OAuth test: a `/.well-known` response advertising a link-local token
  endpoint is refused.
- **F6** — book/refund round-trips through a temp DB; a new "process" (fresh import)
  sees the total; `transfer_session` moves the row; a corrupt DB logs one WARNING
  and calls proceed; retention deletes only rows older than 30 days.

## Rollout order

1. **F4** — smallest surface (one function, no config shape change), pure
   hardening. Ships first so every later server load is validated by a gate that
   cannot silently vanish.
2. **F2** — no migration (no server here is `untrusted`), call-time only, easy to
   revert.
3. **F3** — default flip with a log line that makes the change discoverable.
4. **F1** — migration first (`env_passthrough`, derived list, dry-run diff), flip
   second. Held back until the migration has run on every home.
5. **F5** — migration first (`allow_private_networks` for `playwright` in default and
   apollo), flip second. Last because a mistake here surfaces as "my server stopped
   connecting", which is the most disruptive failure mode of the six.
6. **F6** — independent; can land any time after F2 (it touches the same gate file's
   call path indirectly). Landed last only because it adds a file and a table.

## Rollback

- F1/F3/F5: revert the flip commit (the last commit of the PR). Config keys added by
  the migration are inert on the old code (unknown keys are ignored), so a revert
  does not require a config rollback.
- F2: revert restores annotation-honouring; `tools.assume_read_only` becomes inert.
- F4: revert restores fail-open. If a release ever ships broken and MCP must stay up,
  the escape hatch is `HERMES_SAFE_MODE` (turns MCP off entirely) — deliberately not
  a "skip the validator" flag.
- F6: revert restores in-memory tallies; `mcp-spend.db` left on disk is harmless and
  can be deleted.

## File ownership

This stream touches only:

- `tools/mcp_tool_config.py`, `tools/mcp_tool_transport.py`,
  `tools/mcp_tool_handlers.py`, `tools/mcp_tool_registration.py`,
  `tools/mcp_tool_server_run.py`, `tools/mcp_tool_sampling.py`,
  `tools/mcp_tool_costs.py`, `tools/mcp_tool_errors.py`, `tools/mcp_tool.py`
  (only where a shared helper lives there, e.g. `_preflight_stdio_command`).
- Their tests: `tests/tools/test_mcp_*.py` (new files per finding).
- Config documentation: `website/docs/reference/mcp-config-reference.md`
  (§ *Server keys*) and `website/docs/user-guide/features/mcp.md` (§ *Trust model*,
  the config table, and *Sampling* if present).
- The new per-profile artifact `mcp-spend.db` (F6) and the migration command's help
  text (`hermes_cli` registration only if the `mcp migrate` subcommand needs a
  one-line hook — otherwise none).

Explicitly **not** touched: `hermes_cli/mcp_security.py` (consumed read-only; F4
changes only its caller), `hermes_cli/mcp_config.py` (its save path is already
fail-closed), `hermes_state*` (F6 avoids the shared state DB for this reason),
`agent/*` (the `delegated_child_subprocess_env` behaviour is depended on, not
modified), and any plugin under `plugins/`.

## Out of scope

- MCP **server**-side hardening (`mcp_serve.py`, the A2A MCP adapter).
- The catalog/manifest install path (`optional-mcps/`, `manifest.yaml` review gates).
- Auth/token storage format under `~/.hermes/mcp-tokens/`.
- Per-tool argument schemas or prompt-injection filtering of tool *results*.

## Decision (2026-12-13)

Status: accepted as written. Rollout order F4, F2, F3, F1, F5, F6; each flip is the last commit of its PR.
