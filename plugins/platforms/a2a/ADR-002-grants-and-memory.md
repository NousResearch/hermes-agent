# ADR-002 — Per-client agent grants and read-only cross-profile memory search

Status: proposed · Scope: `plugins/platforms/a2a` + `hermes_delegate/` · Supersedes: nothing
· Depends on: ADR-001 (delegation sessions)

## Context

ADR-001 gave A2A a session model: who a peer *is* (an authenticated identity), what a task is,
and how a session is owned. It deliberately left authorization out of scope — "per-credential
profile and operation scopes plus spend caps — who a credential may reach, and what it may cost,
is authorization layered on top of this contract."

That layer is now the gap. Today the trust gate is one bit:

- `security.A2ASecurityContext.authenticate()` turns a bearer token into a peer identity
  (`A2A_PEER_TOKENS` name, or `ip:<addr>` for the shared `A2A_BEARER_TOKEN`).
- `is_trusted_peer(identity)` decides whether *that identity may use A2A at all*
  (`A2A_TRUSTED_PEERS` / config `a2a.trusted_peers`), and `dispatch_fails_closed()` refuses every
  peer when a network-exposed bind has neither an allow-list nor allow-all.
- Every served agent in `platforms.a2a.extra.agents` is then reachable by every trusted identity:
  the route comes from the URL prefix (`_route_for_path`) or a `tenant` param
  (`_route_for_request`), and nothing compares that route to the caller.

So one credential handed to one client reaches every profile on the gateway. `hermes_delegate`
— the stdio MCP bridge over the same contract — inherits the same reach with no way to ask for
less, which makes the bridge unusable as a *scoped* integration: an MCP client in an editor is
exactly the place where a narrow grant is wanted.

Ale's profiles (`athena`, `athena2`, `nihongo-ale`) have to be served agents too, and the
operational ask is that they be *ordinary* served agents — same credential model, same gate — not
a second, special-cased authorization path. `apollo` stays out: it is oversight-only and no
external peer should be able to reach it.

The second gap is memory. A delegation into another profile is blind: the caller's agent cannot
see that profile's memory, and the only way to ask would be to delegate a question — an unbounded,
non-deterministic, prompt-shaped query that also costs a full run. The six ClawMem-backed
profiles (`default`, `apollo`, `nihongo-ale`, `nihongo-jose`, `reviewer`, `reviewer2`) and the
`MEMORY.md`/`USER.md` profiles both need a read path that is scoped, cheap, deterministic and
auditable.

Two facts about the memory backends are load-bearing for the design, and both were verified
against the running host:

- **ClawMem is queried over REST, not over MCP or the CLI.** `plugins/memory/clawmem/__init__.py`
  reaches it with `_rest_call(port, "POST", "/retrieve", {"query", "compact", "limit"})`, on the
  port from `plugins.clawmem.serve_port` → `CLAWMEM_SERVE_PORT` → `7438`. The serve process is
  started separately (`clawmem serve --port N`) or by the plugin in `managed` mode.
- **ClawMem's index is shared, and `/retrieve` supports a `collection` filter.** One
  `clawmem serve` on this host owns `/home/vivojf/.cache/clawmem/index.sqlite` with nine
  collections, of which `hermes-memories` points at `/home/vivojf/.hermes/memories` — the
  *default* profile's memory. Per-profile memory directories are not indexed as
  collections today. `POST /retrieve` accepts `collection` (comma-separated) and returns
  `{docid, path, title, score, contentType, snippet}` per hit — so collection selection, not
  port selection, is the only real isolation handle a caller can be trusted with.

Anything that reads another profile's memory therefore has to select the collection itself, and
must never fall back to an unfiltered search.

## Decision

**(a) Grants are policy in `config.yaml`, and they are per peer identity, not per token.** Tokens
stay in `.env` (`A2A_PEER_TOKENS`); grants live next to the agent table they refer to,
`platforms.a2a.extra.peers`. Reason: a token is a secret and belongs in the secret store; a grant
is reviewable policy that must be diffable, must be able to name an agent that does not exist yet,
and must survive a token rotation. Putting scopes inside `A2A_PEER_TOKENS` (`name:token:scopes`)
would put policy in the secret store, make rotation and authorization one edit, and leave the
grants invisible to `config.yaml` review. An env override exists for an out-of-git emergency
(`A2A_PEER_GRANTS`, `A2A_DEFAULT_GRANTS`), and it wins over the file — the same precedence
`_configured_trusted_peers()` already uses for `A2A_TRUSTED_PEERS`.

**(b) One gate, at route resolution.** The grant check happens where the served agent is chosen —
`_route_for_path` / `_route_for_request` and the `do_GET` summary — not per RPC handler. A peer's
granted set *is* its view of `self._agents`; there is no second, independent check to keep in
sync, and no handler can be reached on a route the peer does not have.

**(c) An ungranted agent is indistinguishable from a nonexistent one.** Not a 403, not a distinct
code. The route simply is not served on this connection, so the request answers what a path this
server does not serve answers today: `GET` ⇒ HTTP 404 `{"error": "not found"}`; `POST` ⇒ the
existing `-32601 method not found: <method>` at HTTP 200, exactly as `do_POST`'s `_METHODS` miss
does. The agent also disappears from the authenticated `GET /` `served_agents` list (so from
`hermes_agents` and from `hermes_delegate`'s `resolve_agent`), from tenant routing, and from the
Agent Card's `url`. A peer cannot enumerate what it may not use.

**(d) No spend cap.** A grant is a reachability statement, never a budget. A2A keeps its existing
per-identity rate limiter (`A2A_RATE_LIMIT`) and ADR-001's per-peer session cap; nothing in this
ADR meters a run's cost or refuses work because of it. What grants add is *visibility*: denials
and memory searches are counted and audited per peer, so an operator can see who used what.

**(e) Ale's profiles are ordinary served agents.** `athena`, `athena2` and `nihongo-ale` appear in
`extra.agents` like any other slug and are governed by the same `peers` table. No second gate, no
`profile_kind`, no separate allow-list. `apollo` is simply not granted to any peer.

**(f) Memory search is a new read-only RPC over the caller's granted profiles.** `hermes.memory.search`
takes a query, an optional agent list and a limit, and returns snippets tagged with the agent and
the source. It is served on any granted route (the route does not choose the scope — `agents`
does), never writes, and answers in bounded size and bounded time. The matching MCP tool is
`hermes_memory_search` in `hermes_delegate`.

**(g) Backward compatibility is explicit, not implicit.** Missing grant configuration means *no
access*, and the rollout ships the one line that preserves today's behaviour
(`default_grants: ["*"]`) so an upgrade does not silently stop every existing client. New peers
added after that line is flipped to `[]` get nothing until they are named.

## Grants model

Where it lives:

```yaml
platforms:
  a2a:
    extra:
      agents:
        "":           {profile: default}
        athena:       {profile: athena}
        athena2:      {profile: athena2}
        nihongo-ale:  {profile: nihongo-ale}
      default_grants: ["*"]
      peers:
        "jose-laptop": {agents: ["*"]}
        "athena":      {agents: ["default", "athena2"]}
        "mcp-cursor":  {agents: ["default"]}
        "ip:100.64.0.9": {agents: ["default"]}
```

Semantics, all frozen below in the contract section:

- A peer key is the **authenticated identity** produced by `authenticate()`: a name from
  `A2A_PEER_TOKENS`, or the literal `ip:<addr>` a shared `A2A_BEARER_TOKEN` yields. Keying on the
  identity (not the token) keeps grants stable across a token rotation.
- `agents` is a list of slugs, a comma string, or `*`. `*` means every served agent, **including
  ones added later** — it is a wildcard over the table, not a snapshot of it.
- Slug spelling: `""`, `"default"` and `"root"` all name the root route and are normalized to
  `default` at load. An unknown slug in a grant list is kept and logged once (a grant may name an
  agent that is not served yet), and grants nothing until that agent exists.
- `default_grants` is the grant for an identity with no `peers` entry. **Absent means `[]`.**
  There is no "unset means everything" case anywhere in this design.
- Env overrides: `A2A_PEER_GRANTS="alice:*,bob:default|athena"` and `A2A_DEFAULT_GRANTS="*"`.
  `,` separates peers, `|` separates slugs. Deliberately a different separator set from
  `A2A_PEER_TOKENS` (`name:token,`) so a mis-pasted grants string can never be read as a token
  table or vice versa.
- Identities are compared exactly, and `ip:<addr>` grants are documented as the weak case: the
  address is a property of a connection, not of a client, so per-peer tokens are the recommended
  shape for anything narrower than `*`.
- **Localhost-only mode is unchanged.** With no `A2A_BEARER_TOKEN` and no `A2A_PEER_TOKENS` the
  socket is the credential (`localhost_only()`), every identity is `ip:<addr>`, and grants are not
  consulted — exactly like `is_trusted_peer()`, which also returns `True` there. Grants only bind
  once a token exists.
- Fail-closed audit trail: at connect the adapter logs one INFO line
  `A2A grants: N explicit peers, default=<*|none>, localhost_only=<bool>` so the mode is never a
  guess in a log review.

Precedence when both `extra.peers` and `A2A_PEER_GRANTS` are set: **env wins for the identities it
names**, the file supplies the rest, `A2A_DEFAULT_GRANTS` overrides `default_grants` when set.
This is a merge, not a replacement — an operator can tighten one client without restating the
table.

## Where the gate sits

Enforcement points, by function. This is the whole list; a grant check anywhere else would be a
second source of truth.

| function | today | with ADR-002 |
| --- | --- | --- |
| `A2ASecurityContext.capture()` | captures bearer/peer tokens, trusted peers, bind host | gains one keyword, `capture(extra=...)`, and captures the grant table (`grants.GrantTable.from_config(extra, _startup_env)`), resolved once at startup for the same reason as the other fields: HTTP threads do not inherit the profile ContextVar. `extra` is already read on the first line of `A2AAdapter.__init__` (`getattr(config, "extra", {})`), so passing it costs nothing |
| `A2ASecurityContext.authenticate()` | token → identity | unchanged (identity is not authorization) |
| `A2ASecurityContext.is_trusted_peer()` | identity may use A2A | unchanged; grants are the *next* question, not a replacement |
| `grants.GrantTable.view(identity)` (new) | — | `dict[str, dict]`: the served agents this identity may use; `*` expands to `self._agents`; empty dict when nothing is granted |
| `grants.GrantTable.is_granted(identity, slug)` (new) | — | the single predicate behind `view()` |
| `A2AAdapter._route_for_path()` | longest-prefix over `self._agents`, root fallback | longest-prefix over `self._grants.view(identity)`; when nothing matches and the root is not granted, returns `{"agent": None}` instead of falling back to root |
| `A2AAdapter._route_for_request()` | tenant lookup over `self._agents` | tenant lookup over the granted view, so a tenant belonging to an ungranted agent is not a match (and is not disclosed as a mismatch) |
| `RequestHandler.do_GET` | card at `/.well-known/*`, then `/metrics`/`/health`, then `served_agents` when authenticated | three exact-path checks move **ahead of routing**: raw `/metrics` and `/health` answer unscoped for every caller (they carry no agent topology), and the **root** `/.well-known/agent-card.json` / `agent.json` answers every caller (public discovery — see the Discovery amendment below). A per-agent `/.well-known/…` on a route that is not granted answers 404 like any other path on that route — never the root card. Everything below that line resolves against the granted view |
| `RequestHandler.do_POST` | checks: params → version → route → rate → trust → method | adds one check **after** trust and before method dispatch: `agent is None` ⇒ HTTP 200 + `-32601 method not found: <method>` |
| `A2AAdapter._served_agent_summary()` | every agent in `self._agents` | takes `identity`; emits only the granted view |
| `A2AAdapter._prepare_task()` | resolves session/task for `(peer, agent)` | unchanged — the route is already gated; keeping the check here would be the second source of truth |
| `A2AAdapter._forward_to_profile()` | forwards to `agent["profile"]` | re-checks `is_granted(peer, slug)` and returns `("[route unavailable]", STATE_FAILED)` — matching its existing `"[profile unavailable]"` refusal style. Belt and braces at the one function that crosses a profile boundary |
| `A2AAdapter._rpc_session_*`, `_rpc_tasks_*`, `_rpc_push_config_*` | scoped by `(peer, agent route, tenant)` | unchanged: ADR-001's ownership scoping already answers `-32001` for a foreign row, and the route can no longer be an ungranted one |
| `hermes_delegate` `A2AClient.list_agents()` | reads `served_agents` | unchanged — it now receives the filtered list, which is the whole point |

Order in `do_POST` is deliberate: params → version → route → rate limit → trust → **grant** →
method. Rate limiting stays ahead of the grant check so a denied peer still spends budget
identically to an unknown-method peer (no shape difference to measure), and the grant check stays
ahead of `_METHODS` so a granted route can reach any method it serves while an ungranted one
reaches none.

## Error codes

No new codes. The table is the contract:

| situation | HTTP | JSON-RPC | message |
| --- | --- | --- | --- |
| no/invalid bearer | 401 | `-32050` `ERR_UNAUTHORIZED` | `unauthorized` |
| identity not in the trust allow-list | 403 | `-32052` `ERR_UNTRUSTED_PEER` | `peer '<id>' not trusted` |
| rate limiter | 429 | `-32051` `ERR_RATE_LIMITED` | `rate limit exceeded` |
| **route not granted** (or not served) | 200 | `-32601` `ERR_METHOD_NOT_FOUND` | `method not found: <method>` |
| **`GET` on a route not granted** | 404 | — | `{"error": "not found"}` |
| unknown/ungranted slug named in `hermes.memory.search.agents` | 200 | `-32001` `ERR_TASK_NOT_FOUND` | `agent not found` |
| memory search params invalid (empty query, limit out of range, too many agents) | 200 | `-32602` `ERR_INVALID_PARAMS` | specific |
| foreign/expired session or task (ADR-001) | 200 | `-32001` | `context not found` / `task not found` |

`-32001 agent not found` for memory search is the one new *use* of an existing code: it reports
exactly what an unknown slug reports, so an ungranted-but-served slug and a slug that does not
exist are the same answer. `-32601` is reused for an ungranted route because that is what this
server already says when a method is not served at the path that was called.

Two endpoints are deliberately outside the route gate and answer identically for every caller:
`GET /metrics` and `GET /health`, matched on the **raw path** before routing (a snapshot of counters
and a liveness string carry no agent topology). Their per-agent spellings — `/apollo/metrics` — are
ordinary routes and are gated like everything else. An ungranted route's **per-agent**
`/.well-known/agent-card.json` is a 404, never the root card: serving the root card there would
advertise a route the caller cannot use and would make the prefix look served. (The **root** card is
public — see the Discovery amendment below.)

## Discovery amendment (2026-12-13): the root Agent Card is public

ADR-002 as originally accepted also scope-gated the **root** `/.well-known/agent-card.json`. That
was wrong, and it shipped: a grant-scoped server answered 404 for its own root card, so an A2A
client that had not authenticated yet could not discover how to authenticate (`securitySchemes`) and
saw "no such endpoint" instead. A2A discovery is credential-free by design — the card is what a
client reads *before* it holds a token.

The rule now, in one line each:

- **The root card is public.** `GET /.well-known/agent-card.json` and the legacy
  `/.well-known/agent.json`, matched on the raw path before routing, answer **200 to every caller,
  unauthenticated included**, exactly as `GET /metrics` and `GET /health` already did.
- **It describes only the root agent.** No `served_agents`/`agents` member, no tenant, no other
  profile's name or URL. The only thing a stranger learns is what the port already tells them:
  there is a Hermes A2A agent here and it wants a bearer token. A caller's granted list stays where
  it belongs — `GET /` for an authenticated peer.
- **Per-agent cards stay grant-scoped.** `/<slug>/.well-known/…` on a route that is not granted is
  a 404, byte-identical to a slug that is not served; the public root card is never substituted for
  it.
- **Every RPC stays grant-gated**, including on the root route: the card is readable, the route is
  not callable (`POST /` without a root grant is still `-32601 method not found`).

Denial accounting is unchanged: an ungranted per-agent card read is a real denial (counter + audit
line), the root card is discovery and is neither. Code: `_ROOT_CARD_PATHS` and the branch at the top
of `A2ARequestHandler.do_GET`; tests live in `tests/plugins/test_a2a_grants.py::TestDiscovery`.

## Observability

Metrics (module singleton `protocol.metrics`, one flat snapshot for `/metrics` JSON and for the
Prometheus exposition):

| series | kind | meaning |
| --- | --- | --- |
| `a2a_grants_denied_total` | counter | requests that resolved to a route the identity is not granted |
| `a2a_memory_searches_total` | counter | `hermes.memory.search` calls served |
| `a2a_memory_search_errors_total` | counter | backend timeouts/errors folded into a shorter result |
| `a2a_memory_search_truncated_total` | counter | searches whose result hit a cap |

Per-peer detail is not a Prometheus label — cardinality would be unbounded and peer names are not
a fixed set. It is a JSON-only section of the same snapshot (`metrics.per_peer`, bounded to 64
identities, least-recently-seen evicted), holding `{searches, hits, denied, errors}` per identity.
`prometheus_exposition()` skips non-scalar snapshot values, so the text exposition stays valid.

Audit (`security.audit(direction, peer, task_id, summary)`, the append-only
`~/.hermes/a2a_audit.jsonl`):

- denial — `direction="grant"`, summary `denied agent=<slug> method=<m> path=<p>`;
- search — `direction="memory-search"`, summary `query=<first 200 chars> agents=<a,b> hits=<n>
  truncated=<bool>`. Both go through the existing 500-char truncation; neither carries a snippet.

## Memory search

### Backends

One adapter per backend, both read-only, both behind one interface
(`memory_rpc.Backend.search(query, limit) -> list[Hit]`):

**`ClawMemBackend`** — for a profile whose `memory.provider` is `clawmem` (the six profiles named
in the context). Resolves the port the same way the plugin does, but for *that profile*:
`plugins.clawmem.serve_port` from `<profile home>/config.yaml`, else `CLAWMEM_SERVE_PORT` in that
profile's `.env`, else `7438` — read with a plain YAML/env read of
`hermes_cli.profiles.get_profile_dir(profile)`, never by switching the profile ContextVar (that is
the multiplexing hazard `A2ASecurityContext.capture()` exists to avoid). Then
`POST /retrieve {"query": q, "mode": "hybrid", "collection": <that profile's collection(s)>,
"compact": true, "limit": n}`. The call is a stdlib `urllib` POST, not the plugin's
`_rest_call()`: that helper is private to `plugins/memory/clawmem/` and reaches for `httpx`. If
`CLAWMEM_API_TOKEN` is set in that profile's env it is sent as `Authorization: Bearer …`, exactly
as `_rest_call()` would.

`collection` is mandatory and is the isolation guarantee: `hermes-memories` for `default`,
`hermes-memories-<profile>` for every other profile. A profile with no collection has **zero**
hits; the backend never widens to an unfiltered search, because the shared index would then answer
with some other profile's documents. Wiring those collections
(`clawmem collection add ~/.hermes/profiles/<p>/memories --name hermes-memories-<p>`) is a rollout
step, tracked in the open questions.

**`FilesBackend`** — for every other profile (built-in memory store, `memory.provider` empty or a
non-ClawMem plugin). Reads `<profile home>/memories/MEMORY.md`, `USER.md` and the sibling `*.md`
holder documents (the same files `agent/learning_mutations.py` writes, `_MEMORY_FILES = {"memory":
"MEMORY.md", "profile": "USER.md"}`), and ranks by case-insensitive substring hits, heading match,
and file recency. No index, no embeddings: this is a fallback that must answer in milliseconds and
must never be able to write.

Backend choice is per profile and static for a call; a profile that is ClawMem-backed but has no
collection is reported as zero hits rather than silently re-read from disk, so "the index says
nothing" and "the files say nothing" never blur into one answer.

### Merge, ranking, caps

- Per agent: take up to `limit` hits from its backend.
- Across agents: **round-robin, one hit per agent per pass**, ordered inside each agent by score
  descending — so no single profile can fill every slot. Ties break on agent slug, then document
  path. Scores are *not* comparable across backends (ClawMem's hybrid score is not a substring
  count), which is why the merge is round-robin and not a global sort; `source` is authoritative
  about where a hit came from.
- Caps, all env-overridable under `platforms.a2a.memory`:

| key | env | default | meaning |
| --- | --- | --- | --- |
| `limit` | — | 5 (max 20) | hits per agent |
| `max_agents` | `A2A_MEMORY_MAX_AGENTS` | 8 | agent slugs per call |
| `max_results` | `A2A_MEMORY_MAX_RESULTS` | 40 | hits in the response |
| `snippet_chars` | `A2A_MEMORY_SNIPPET_CHARS` | 600 | per hit, after redaction |
| `max_bytes` | `A2A_MEMORY_MAX_BYTES` | 32768 | whole response; overflow sets `truncated` |
| `timeout` | `A2A_MEMORY_TIMEOUT` | 3.0 | one backend call |
| `total_timeout` | `A2A_MEMORY_TOTAL_TIMEOUT` | 8.0 | the whole RPC, inside `A2A_REPLY_TIMEOUT` |
| `workers` | `A2A_MEMORY_WORKERS` | 4 | per-call thread budget |

The backends run on a bounded worker pool, one task per agent, joined with `total_timeout`; a
backend that misses its own `timeout` contributes nothing and bumps `errors`. A search therefore
cannot outlive its deadline, whatever a ClawMem instance does.

### Privacy

- Every `title` and `snippet` goes through `security.redact_outbound()` (the shared egress scrub
  plus the A2A email rule) before it is serialized. A peer is a third party; memory is the most
  personal text on the host.
- `document` is **relative**: `MEMORY.md`, `USER.md`, or the collection-relative `path` ClawMem
  returns. No absolute host paths, no `docid` round-trip in v1 (no `clawmem_get`, no document
  fetch, no session log, no transcript, no `timeline`/`similar`/graph modes).
- `mode` is fixed to `hybrid` server-side; a caller cannot ask for a retrieval mode that returns
  sessions or graph neighbours.
- Only profiles in the caller's granted set are searched. `agents` naming an ungranted slug is
  `-32001 agent not found` — the same answer as a slug that does not exist.
- No writes in v1: no `sync_turn`, no `on_session_end`, no memory card mutation, no `clawmem`
  lifecycle call. The RPC is a pure read and is registered with `readOnlyHint` in MCP so clients
  can auto-approve it.

## FROZEN CONTRACT

Two implementers build against this section in parallel; it does not move without a superseding
ADR. Everything here is normative.

### 1. Config schema

```yaml
platforms:
  a2a:
    extra:
      agents:                                  # unchanged (ADR-001)
        "":           {profile: <name>}        # root route; slug "" is spelled "default" in grants
        <slug>:       {profile: <name>, tenant: <t>?, advertised_toolsets: [<ts>]?}
      default_grants: ["*"] | ["default", "<slug>", ...] | []   # default [] when absent
      peers:
        <identity>: {agents: ["*"] | ["default", "<slug>", ...]}
        "ip:<addr>": {agents: [...]}
```

Env overrides (win over the file for the identities they name):
`A2A_PEER_GRANTS="<identity>:<slug>[|<slug>...],..."`, `A2A_DEFAULT_GRANTS="*" | "<slug>|<slug>"`.

Load rules, normative:
1. `""`, `default`, `root` ⇒ canonical slug `default`.
2. `agents: "*"` (or a list containing `*`) ⇒ `{*}`.
3. missing `extra.peers` and missing `A2A_PEER_GRANTS` ⇒ every identity gets `default_grants`.
4. missing `default_grants` and missing `A2A_DEFAULT_GRANTS` ⇒ `[]`.
5. `security.localhost_only()` ⇒ grants are not evaluated (all routes reachable).
6. an unparsable grants value logs one WARNING and is treated as `[]` (fail closed, never `*`).

### 2. Grant surface (new module `plugins/platforms/a2a/grants.py`)

```python
class GrantTable:
    @classmethod
    def from_config(cls, extra: dict, scoped_env: Callable[[str], str]) -> "GrantTable": ...
    def is_granted(self, identity: str, slug: str) -> bool: ...            # "" normalized to "default"
    def view(self, identity: str, agents: dict[str, dict]) -> dict[str, dict]: ...   # served subset, keyed as _agents
    def describe(self) -> str: ...                                          # the one startup INFO line
```

`*` is expanded at call time (in `view`/`is_granted`), never at load, so an agent added to
`extra.agents` later is covered by an existing `*` grant without a restart of the config read.
`A2AAdapter` holds `self._grants = self._security_context.grants` (built in
`capture(extra=...)`, so the table is captured with the rest of the security context, not read per
request).

### 3. RPC: `hermes.memory.search`

Served on **any granted route**; the route does not scope the search.

Request params:

```json
{"query": "<1..1000 chars>", "agents": ["<slug>", "..."], "limit": 5}
```

- `query` required, non-empty after strip, ≤1000 chars (longer ⇒ `-32602`).
- `agents` optional; absent/empty ⇒ every granted agent, capped at `max_agents`; >`max_agents`
  ⇒ `-32602`. Names unknown **or** ungranted ⇒ `-32001 agent not found`.
- `limit` optional, integer 1..20, default 5; out of range ⇒ `-32602`.

Result:

```json
{
  "query": "<echo>",
  "results": [
    {"agent": "apollo", "source": "clawmem|memory_md|user_md|memories_file",
     "document": "MEMORY.md", "title": "<redacted, ≤200 chars>",
     "snippet": "<redacted, ≤600 chars>", "score": 0.87}
  ],
  "agents_searched": ["apollo", "reviewer"],
  "count": 3,
  "truncated": false
}
```

Invariants: `count == len(results)`; `agents_searched` lists only agents actually queried (a timed-
out backend is still listed — it was searched, it answered nothing); `truncated` is true when
`max_results`, a per-agent `limit`, or `max_bytes` clipped the answer; the serialized result never
exceeds `max_bytes`.

### 4. MCP surface (`hermes_delegate`)

```python
A2AClient.memory_search(self, agent: str, query: str, *, agents: Optional[str] = None,
                        limit: int = 5) -> dict
    # -> rpc(self.agent_path(agent), "hermes.memory.search", params={"query": q, "agents": [...], "limit": n})
```

Two different names on purpose: `agent` is the **route** the RPC is sent to (any granted route
answers; it does not scope the search), `agents` is the **memory scope**. The MCP tool exposes no
route argument — it sends through `self.client.agent_path("")`, which resolves to the root agent or
the first granted entry.

```python
DelegateTools.hermes_memory_search(self, query: str, agents: Optional[str] = None,
                                   limit: int = 5) -> str
```

Registered in `TOOL_SPECS` as
`("hermes_memory_search", "hermes_memory_search", <description>, True)`,
`agents` a comma-separated string (not a list) so the derived JSON schema stays a scalar, and
`True` (read-only) so clients auto-approve. Payload returned to the model:

```json
{"results": [{"agent": "...", "source": "...", "document": "...", "title": "...", "snippet": "..."}],
 "count": 3, "agents": ["apollo"], "truncated": false}
```

Client changes required by the grants work (owned by the memory stream, one PR):

- `_assert_contract()` probes `agents[0]["path"]`, not `"/"`: with grants, the root route may not
  be in the caller's set and a `-32601` there would be misread as `ContractMismatch`.
- `_explain_missing_agents()` must say "this credential has no agent grants — ask the gateway
  operator" when `GET /` answers `served_agents: []`, instead of blaming the token.

### 5. Adapter hook (3 lines, owned by the grants stream)

```python
# _METHOD_TABLE
    ("_rpc_memory_search", "hermes.memory.search"),

# do_POST dispatch chain, before the generic branch
        elif handler_name == "_rpc_memory_search":
            self._json(200, self._rpc_memory_search(req_id, params, agent=agent, peer=identity))

# A2AAdapter
    def _rpc_memory_search(self, req_id, params, agent=None, peer=""):
        try:
            from . import memory_rpc
        except ImportError:                      # grants-only build
            return _err(req_id, protocol.ERR_METHOD_NOT_FOUND, "method not found: hermes.memory.search")
        return memory_rpc.handle(self, req_id, params, peer=peer, agent=agent)
```

`memory_rpc.handle(adapter, req_id, params, *, peer, agent) -> dict` returns a finished JSON-RPC
result or error object; it never raises.

### 6. Metrics names

Frozen, and the grants stream adds them to `protocol.Metrics._COUNTERS` and `_METRIC_HELP` in one
commit so the memory stream never edits `protocol.py`:

`a2a_grants_denied_total`, `a2a_memory_searches_total`, `a2a_memory_search_errors_total`,
`a2a_memory_search_truncated_total`, plus the JSON-only `metrics.per_peer` map.

### 7. File ownership

| file | owner | contents |
| --- | --- | --- |
| `plugins/platforms/a2a/grants.py` | **grants** | `GrantTable`, parsing, normalization, `describe()`, per-peer counters |
| `plugins/platforms/a2a/security.py` | **grants** | `A2ASecurityContext.capture()` builds and exposes `grants`; no signature changes to `authenticate` / `is_trusted_peer` |
| `plugins/platforms/a2a/adapter.py` | **grants** | `do_GET` / `do_POST` gate, `_route_for_path` / `_route_for_request` identity-scoped views, `_served_agent_summary(identity=...)`, `_forward_to_profile` re-check, the 3-line memory hook |
| `plugins/platforms/a2a/protocol.py` | **grants** | the four counters + `_METRIC_HELP`, `prometheus_exposition` skips non-scalars |
| `plugins/platforms/a2a/memory_rpc.py` | **memory** | `handle()`, `ClawMemBackend`, `FilesBackend`, merge/rank/caps/redaction |
| `hermes_delegate/client.py` | **memory** | `memory_search()`, `_assert_contract` probe fix, empty-grants message |
| `hermes_delegate/tools.py` | **memory** | `hermes_memory_search` + `TOOL_SPECS` entry |
| `hermes_delegate/server.py` | — | unchanged (`build_server()` iterates `TOOL_SPECS`) |
| `tests/plugins/test_a2a_grants.py` | **grants** | see test plan |
| `tests/plugins/test_a2a_memory_rpc.py` | **memory** | see test plan |
| `tests/plugins/test_hermes_delegate_mcp.py` | **memory** | the new tool + probe fix |
| `plugins/platforms/a2a/ADR-002-*.md`, `MCP.md` | shared | doc edits only, appended, never rewritten |

No stream edits the other's files. The only cross-stream coupling is the frozen signatures above:
`GrantTable.is_granted/view`, `memory_rpc.handle`, and the counter names.

## Alternatives rejected

- **Grants inside `A2A_PEER_TOKENS`** (`name:token:scopes`). Policy in the secret store: rotation
  and authorization become one edit, `config.yaml` review cannot see who reaches what, and the
  existing parser (`_parse_peer_tokens`, `split(":", 1)`) would have to change shape — breaking any
  token that contains a colon.
- **A second allow-list gate answering 403 `ERR_UNTRUSTED_PEER`.** Cheap, but it discloses that the
  agent exists and that the caller merely lacks it. The requirement is the opposite: the route must
  look absent.
- **Per-agent bearer tokens** (one credential per profile). Correct isolation in principle, and
  more than v1 needs: it multiplies secrets by profiles, gives no notion of "this client may use
  two agents", and still needs a table to say which token reaches which route.
- **OAuth2 scopes / `X-A2A-Scope` header.** DESIGN.md already lists OAuth as out of scope for this
  surface; there is no authorization server here and no client that could complete a flow.
- **Per-agent *processes*** (one A2A listener per profile, isolated by port). ADR-001 already
  settled this: under multiplexing there is one process and one socket per port, and a second
  bind is refused (`port_served_in_process`).
- **Spend caps / budgets in the same change.** Explicitly excluded by the requirement. A cap
  without a metering source (token counts per task are not attributed to a peer today) would be a
  number that does not mean what it says.
- **Cross-profile memory over MCP** (a `clawmem` MCP server per profile). Puts a second protocol,
  a second auth model and a second process between two parts of one product; and the MCP server has
  no idea about A2A peer identity, so it cannot enforce the grant.
- **Cross-profile memory as a delegated task** ("ask apollo what it remembers about X"). A full
  agent run to answer a lookup: expensive, non-deterministic, prompt-injectable, and it can write.
- **Searching the shared ClawMem index unfiltered and filtering after the fact.** The index holds
  nine collections including another profile's memory and the semantic prompt cache; hits would
  already have been ranked against content the caller may not see, and the filter would depend on
  path prefixes that the index does not guarantee.
- **Letting `agents` name any served agent and trusting the caller.** Trivially bypasses (a) the
  grant model and (b) indistinguishability.

## Consequences

- One credential no longer means one reach. An MCP client in an editor, a peer on another host and
  the internal delegating agent can each be given exactly the agents they need, and the operator
  can read that off `config.yaml`.
- An ungranted route is invisible: it is absent from `served_agents`, from `hermes_agents`, from
  tenant routing, and answers like a path this server does not serve. Enumeration is not a way to
  discover the topology.
- The trust gate keeps its meaning. `A2A_TRUSTED_PEERS` still answers "may this identity use A2A at
  all"; grants answer "which agents". Two questions, two places, no overlap.
- Cost is one small module plus a view function: no new process, no store, no daemon. The grant
  table is captured once at connect, like the rest of `A2ASecurityContext`.
- A mis-set `default_grants` is now an outage-shaped mistake (every client loses every agent
  except the root). Mitigated by the startup INFO line, by failing closed only after the rollout
  line lands, and by the `A2A_PEER_GRANTS` env escape hatch.
- Memory search is a *read* path with a deadline, not a delegation: an answer in tens of
  milliseconds, no run, no session, nothing to close.
- ClawMem's shared index is the one real limitation, and the ADR states it rather than hides it:
  until per-profile collections exist, a non-default ClawMem profile answers zero hits, and no
  caller can get the default profile's memory by asking for another profile.
- `hermes_delegate` gains its first tool that is not about delegation sessions, so MCP.md grows a
  section. The tool is read-only and annotated as such.
- A2A's error surface does not grow: `-32001`, `-32601`, `-32602` and the existing `-3205x` band
  carry every new refusal.

## Test plan

Grants (`tests/plugins/test_a2a_grants.py`, plus additions to `test_a2a_plugin.py` and
`test_a2a_no_token_guards.py`):

1. Parsing: `*`, a list, a comma string, slug normalization (`""`/`root`/`default`), unknown slug
   kept, unparsable value ⇒ `[]` with one WARNING.
2. Precedence: file only; env only; env for one identity + file for another (merge, not replace);
   env default override.
3. Defaults: no `peers`, no env ⇒ `default_grants`; no `default_grants` ⇒ empty; localhost-only ⇒
   gate not consulted.
4. Route gate: granted prefix ⇒ 200; ungranted prefix on `POST` ⇒ HTTP 200 + `-32601`
   `method not found: <method>`; ungranted `GET` ⇒ 404 `{"error":"not found"}`; an ungranted
   **per-agent** `/.well-known/agent-card.json` ⇒ 404 (not the root card) while the root card
   itself is 200 for every caller (Discovery amendment); raw `/metrics` and `/health` ⇒ 200 for
   an all-denied caller; identical bytes to the same request against a slug that does not exist in
   `extra.agents`.
5. Discovery: `GET /` `served_agents` excludes ungranted slugs for that identity and includes them
   for a `*` peer; unauthenticated `GET /` still carries no list; `hermes_agents` (via the client)
   shows the same filtered set.
6. Root fallback: a peer granted only `apollo` gets `-32601`/404 for `/` and 200 for `/apollo`;
   a peer granted everything keeps today's fallback behaviour.
7. Tenant routing: a `tenant` belonging to an ungranted agent is not matched (and does not produce
   the `tenant ... does not match` error); one belonging to a granted agent still routes.
8. `_forward_to_profile` refuses an ungranted slug with `("[route unavailable]", STATE_FAILED)`
   even when called directly.
9. Sessions/tasks: a session opened on a granted route is listed on that route and `-32001` on
   another; ADR-001 ownership tests still pass unchanged.
10. Metrics/audit: `a2a_grants_denied_total` increments once per denial; one `grant` audit line per
    denial; `per_peer` bounded at 64.

Memory (`tests/plugins/test_a2a_memory_rpc.py`):

11. `ClawMemBackend` passes `collection` on every call and never an unfiltered request; a profile
    with no collection returns zero hits without a second request.
12. `FilesBackend` ranks `MEMORY.md`/`USER.md`/holder docs, ignores files outside
    `<home>/memories`, and returns relative document names only.
13. Merge: round-robin across agents, per-agent `limit`, `max_results`, `max_bytes`, and
    `truncated` set exactly when a cap clipped the answer; `count == len(results)`.
14. Caps and errors: empty query ⇒ `-32602`; `limit` 0/21 ⇒ `-32602`; 9 agents ⇒ `-32602`;
    ungranted slug ⇒ `-32001 agent not found`; a granted-but-slow backend ⇒ partial result,
    `errors` incremented, total latency under `total_timeout`.
15. Redaction: a snippet containing a token-shaped string and an email comes back scrubbed; no
    absolute path appears anywhere in the payload.
16. Grants ∩ memory: a peer granted `[apollo]` asking for `athena` ⇒ `-32001`; asking with no
    `agents` ⇒ `agents_searched == ["apollo"]`.
17. `hermes_delegate`: `hermes_memory_search` returns the frozen payload, is registered read-only,
    and `agents` accepts a comma string; `_assert_contract` probes `agents[0]["path"]` when root is
    not granted; empty `served_agents` produces the "no agent grants" message.
18. Regression: `pytest tests/plugins/test_a2a_sessions.py tests/plugins/test_a2a_plugin.py
    tests/plugins/test_hermes_delegate_mcp.py tests/hermes_cli/test_a2a_config.py` — green with no
    config change (default grants preserve today's reach).

## Rollout

1. **Land the code with deny-by-default.** `default_grants` absent ⇒ `[]`. No config change in the
   same PR — the tests above supply the safety.
2. **Add the migration line in the deployment's `config.yaml`** (this host: default profile), in a
   separate, reviewable commit:

   ```yaml
   platforms:
     a2a:
       extra:
         default_grants: ["*"]   # preserves pre-ADR-002 reach; tighten per peer, then remove
   ```

   Restart the gateway and confirm the startup line reads `default=<*>`.
3. **Enumerate the real peers** from `A2A_PEER_TOKENS` and write explicit `peers:` entries for
   every one — including `apollo`'s absence, which must be deliberate: no entry, and no `apollo` in
   any list.
4. **Flip `default_grants: []`.** From here a new token reaches nothing until granted. Verify with
   one granted client (`hermes_agents` shows exactly its list) and one ungranted client
   (`-32601` on `POST /`, 404 on `GET /`, empty `served_agents`).
5. **Memory, part 1:** add per-profile ClawMem collections —
   `clawmem collection add ~/.hermes/profiles/<p>/memories --name hermes-memories-<p>` for
   `apollo`, `nihongo-ale`, `nihongo-jose`, `reviewer`, `reviewer2` — and confirm with
   `GET /collections` that each exists with a non-zero document count.
6. **Memory, part 2:** smoke one search per backend from a granted client; confirm the audit line
   and the counter; confirm a snippet never contains a token or an absolute path.

Rollback, in one step each and in this order: set `A2A_DEFAULT_GRANTS="*"` in the gateway env and
restart (restores pre-ADR-002 reach without touching the file); or revert the `extra.peers` /
`default_grants` block (same effect, file-only); or revert the commit — the code path is additive,
sessions and tasks are untouched, and the memory RPC simply stops being advertised. No store, no
migration, nothing to unwind. The ClawMem collections added in step 5 are harmless on their own
(a collection is an index input, not an authorization) and can stay.

## Open questions

1. **Per-profile ClawMem collections are a rollout step, not a code path.** Until they exist, the
   non-default ClawMem profiles answer zero memory hits. Should the backend instead expose the
   collection's absence in the response (`"source": "clawmem", "status": "not_indexed"`) so a
   caller is not left guessing between "no memory" and "not indexed"? Current decision: zero hits,
   one audit field — silence is safer than a hint.
2. **`ip:<addr>` grants** are address-shaped, not client-shaped. Worth allowing them at all, or
   should the shared `A2A_BEARER_TOKEN` path be documented as `*`-only? Current decision: allowed,
   documented as the weak case.
3. **Does memory search belong on non-root routes too?** Frozen as "any granted route", because a
   caller may legitimately be granted only `apollo` and still want its memory. The counter-argument
   is that the route then means nothing for this method. 
4. **Snippet budget vs. usefulness.** 600 chars per hit, 40 hits: a model can read it, but it is
   still a lot of someone else's notes. Open until one real consumer exists.
5. **Granting by group.** Every peer is enumerated today; at some point `groups: [team]` will be
   wanted. Deliberately out of v1 — a group is a second indirection with no current consumer.
6. **Who may read `apollo`'s memory.** The grant model allows it; whether it *should* (oversight
   notes about other profiles are not neutral data) is a policy question for the operator, not a
   code question. No peer is granted `apollo` in the rollout above.

## Out of scope

- Spend caps, budgets, quotas, cost attribution per peer (explicitly excluded).
- Memory **writes** from a peer: no card mutation, no `sync_turn`, no session-end extraction, no
  graduation.
- Memory **documents**: fetching a whole document, transcripts, timelines, graph traversal, the
  semantic prompt cache.
- OAuth2 / JWT scopes, DID identity, per-operation scopes (`read` vs `send`): grants are per agent
  slug, and a grant carries every method that route serves.
- Per-agent listeners, per-agent processes, or bind isolation.
- Granting on anything other than the authenticated identity (no `tenant`-based grants, no
  body-asserted identity — the latter is already forbidden by `security.authenticate`'s contract).
- The `hermes.session.*` surface: unchanged by this ADR.

## Decisions (2026-12-13, approved)

- Status: accepted.
- Rollout grants: existing peers `hermes`, `athena`, `apollo`, `orchestrator`, `mcp-local` get `agents: "*"`; `default_grants: []` so any new peer starts with nothing.
- Ale's profiles `athena`, `athena2`, `nihongo-ale` are added to `extra.agents` in the same deploy; `apollo` stays unserved.
- No spend cap; usage stays observable (per-peer metrics, audit).
- ClawMem: give each ClawMem profile its own collection during rollout so memory search answers for every granted profile (open question 1 resolved: until then the backend reports `not_indexed`, never a wider query).
- No peer is granted apollo's memory.
- Memory search stays read-only.
