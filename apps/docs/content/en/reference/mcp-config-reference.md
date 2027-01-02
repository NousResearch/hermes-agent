---
sidebar_position: 8
title: "MCP Config Reference"
description: "Reference for Hermes Agent MCP configuration keys, filtering semantics, and utility-tool policy"
---

# MCP Config Reference

This page is the compact reference companion to the main MCP docs.

For conceptual guidance, see:
- [MCP (Model Context Protocol)](../user-guide/features/mcp.md)
- [Use MCP with Hermes](../guides/use-mcp-with-hermes.md)

## Root config shape

```yaml
mcp_servers:
  <server_name>:
    command: "..."      # stdio servers
    args: []
    env: {}

    # OR
    url: "..."          # HTTP servers
    headers: {}

    # Optional HTTP/SSE TLS settings:
    ssl_verify: true                # bool or path to a CA bundle (PEM)
    client_cert: "/path/to/cert.pem"  # mTLS client certificate (see below)
    # client_key: "/path/to/key.pem"  # optional, when key lives in a separate file

    enabled: true
    timeout: 120
    connect_timeout: 60
    supports_parallel_tool_calls: false
    tools:
      include: []
      exclude: []
      resources: true
      prompts: true
```

## Server keys

| Key | Type | Applies to | Meaning |
|---|---|---|---|
| `command` | string | stdio | Executable to launch |
| `args` | list | stdio | Arguments for the subprocess |
| `env` | mapping | stdio | Environment passed to the subprocess |
| `url` | string | HTTP | Remote MCP endpoint |
| `headers` | mapping | HTTP | Headers for remote server requests |
| `ssl_verify` | bool or string | HTTP | TLS verification. `true` (default) uses system CAs, `false` disables verification (insecure), or a string path to a custom CA bundle (PEM) |
| `client_cert` | string or list | HTTP | mTLS client certificate. String = path to a PEM file containing cert + key. List `[cert, key]` = separate files. List `[cert, key, password]` = encrypted key |
| `client_key` | string | HTTP | Path to the client private key, when `client_cert` is a string and the key is in a separate file |
| `enabled` | bool | both | Skip the server entirely when false |
| `timeout` | number | both | Tool call timeout in seconds (default: `300`) |
| `connect_timeout` | number | both | Initial connection timeout in seconds (default: `60`) |
| `protocol` | string | both | Protocol-era negotiation: `auto` (default — probes the 2026-07-28 `server/discover` stateless endpoint first and falls back to the legacy `initialize` handshake), `stateless` (aliases `modern`, `2026-07-28` — same `server/discover`-first probe with legacy fallback), or `legacy` (alias `handshake` — `initialize` handshake only, no `server/discover` probe) |
| `supports_parallel_tool_calls` | bool | both | Allow tools from this server to run concurrently |
| `single_instance` | bool | stdio | Only one live child may exist system-wide (single-writer datastore). A second context that finds the resource already held parks quietly (no timed self-probe) and revives on an explicit reconnect — see the MCP guide |
| `skip_preflight` | bool | HTTP | Bypass the fail-fast content-type probe for valid Streamable HTTP endpoints whose HEAD/GET answers a non-MCP content type (default: `false`) |
| `transport` | string | HTTP | Set to `sse` to use the SSE transport instead of Streamable HTTP |
| `keepalive_interval` | number | both | Liveness ping cadence in seconds (floored at 5s). HTTP defaults to `180`; set it below the server's session TTL when the server GC's idle sessions quickly. Stdio disables keepalive when omitted; set a value to opt in explicitly |
| `lazy` | bool | both | Register the server's tools from the on-disk schema cache at startup and only spawn/connect it on the first tool call (default: `false`). Needs one prior live connect to fill the cache; a missing or stale entry falls back to the normal eager connect. Status surfaces show the server as `lazy` with its cached tool count until first use |
| `idle_timeout_seconds` | number | stdio | Optional stdio server recycle after idle time (`0` disables). May also live under a `lifecycle:` mapping |
| `max_lifetime_seconds` | number | stdio | Optional stdio server recycle after age (`0` disables). May also live under a `lifecycle:` mapping |
| `tools` | mapping | both | Filtering and utility-tool policy |
| `auth` | string | HTTP | Authentication method. Set to `oauth` to enable OAuth 2.1 with PKCE |
| `sampling` | mapping | both | Server-initiated LLM request policy (see MCP guide) |
| `elicitation` | mapping | both | Server-initiated user-input requests. `enabled` (default `true`) and `timeout` in seconds (default `300`). Form-mode requests are asked as clarify questions; on messaging platforms, a form with no fields, or with a single choice that offers `allow_once`, goes to the approval prompt under the `approvals` rules; URL-mode is declined (see MCP guide) |
| `events` | bool | both | Experimental MCP events client with webhook delivery (default: `false`). Registers `list_event_types`, `subscribe_event` and `unsubscribe_event` for this server. Needs `platforms.webhook.extra.public_url` (HTTPS) and a running gateway. Hermes refreshes subscriptions only while it is connected to the server, so with `lazy: true` or `idle_timeout_seconds` a subscription can lapse until the next connection resubscribes it. See [MCP Events](../user-guide/features/mcp.md#mcp-events-experimental) |
| `trust` | string | both | Trust tier: `full` (default) or `untrusted`. On an `untrusted` server, every tool call requires user approval through the standard approval surface before it runs — self-declared `readOnlyHint: true` annotations from an untrusted server are ignored for both approval and session-expiry replay (MCP spec). The prompt offers Allow Once, Session (that tool, for the rest of the chat) and Always (written to `command_allowlist` as `mcp:<server>/<tool>`; deleting the entry revokes it for every other chat, while the chat that answered Always keeps it until that chat ends); each covers one tool, never the server's others. [YOLO](../user-guide/security.md#yolo-mode) and `approvals.mode: off` skip this prompt (`/yolo` for that chat, `--yolo` for that process, `approvals.mode: off` for that agent); a declared `spend_limit` still asks. On a `trust: full` server, `readOnlyHint: true` decides whether a call is transparently retried after the transport session expires mid-call: only `readOnlyHint: true` tools are replayed, while unannotated (write-capable) tools return an `outcome_uncertain` error — on a Streamable-HTTP server that expires idle sessions this means the first unannotated call after an idle period may fail and must be verified before re-invoking. Unrecognized values are treated as `untrusted` (fail-closed). A portable package can request `untrusted` for its own server in `plugin.json` (see [Portable Agent Plugins](../developer-guide/plugins/index.md#portable-agent-plugins-v1-packages)); a same-name `config.yaml` entry keeps that request unless it sets `trust` itself |
| `tool_costs` | mapping | both | What each tool spends, keyed by the MCP tool name: a non-negative number, a `[min, max]` range, or `{credits: <number or range>, note: "per animation"}`. The approval prompt names the cost and the chat's running total. Undeclared and zero-cost tools are unaffected. See [Tool costs and spend limits](../user-guide/features/mcp.md#tool-costs-and-spend-limits) |
| `spend_limit` | number | both | Per-chat budget for this server's costed tools (`0`/absent = no limit). A costed call that would take the chat past it asks first, even on a `trust: full` server, and is refused where nobody can answer (cron, `chat -q`) |
| `cost_unit` | string | both | Label shown with costs and totals (default: `credits`) |

## Environment variable references

String values anywhere in a server entry (`env`, `headers`, `args`, `url`, …) may reference environment variables with `${VAR}` or the Cursor-style SecretRef form `${env:VAR}` — both resolve to the same variable, so MCP snippets copied from Cursor / Claude configs work unchanged:

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "${env:GITHUB_TOKEN}"   # same as "${GITHUB_TOKEN}"
```

Values resolve from the active agent's secret scope (falling back to the process environment), so put the secret in `~/.hermes/.env`. An unset (or empty) variable keeps its literal placeholder, with two exceptions. A stdio server's `env` entry whose whole value is one reference to an unset variable (`GHIDRA_INSTALL_DIR: "${GHIDRA_INSTALL_DIR}"`) is treated as if the entry weren't there: the server doesn't get the placeholder, and the variable keeps whatever value the server would have without that line (usually unset; basics such as `PATH`, `HOME` or `TERM` keep the value Hermes passes every server). So a config or plugin can forward an optional variable safely. A variable that is set is always passed as is, even if its value happens to look like `${...}`; a value that only contains a reference (`"${OPT_DIR}/bin"`) is still passed with the placeholder. And in a remote server's `url` or `headers`: sending a literal `${VAR}` there is a guaranteed 401 that reads as a bad credential, so the connect fails closed instead, with the variable named in the server's status (`MCP server 'name': ${VAR} in url/headers is not set in this profile's .env or secret source`). Fix the agent's `.env` (or its secret source); the next connect attempt renders the reference afresh.

### Context variables

Beyond env vars, the Cursor-style context variables are interpolated too (names are case-sensitive):

| Variable | Resolves to |
|---|---|
| `${userHome}` | The current user's home directory |
| `${workspaceFolder}` | The session workspace root (the session's terminal cwd when known, else the process cwd) |
| `${workspaceFolderBasename}` | The basename of `${workspaceFolder}` |
| `${pathSeparator}` / `${/}` | The OS path separator (`os.sep`) |

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "${workspaceFolder}"]
    env:
      CACHE_DIR: "${userHome}${/}.cache${/}mcp"
```

Any other `${...}` reference falls through to the env-var lookup above.

### Version-agnostic paths: `${latest:<glob>}`

Servers installed from version-keyed directories (Claude Code plugin caches, vendored `node_modules`, toolchains under `~/.local/lib/<pkg>/<version>/`) delete the old version on upgrade, so an entry pinned to an absolute versioned path silently stops spawning. The `${latest:<glob>}` reference resolves to the newest existing path matching the glob:

```yaml
mcp_servers:
  claude-mem:
    command: "/usr/bin/node"
    args:
      - "${latest:~/.claude/plugins/cache/thedotmack/claude-mem/*/scripts/mcp-server.cjs}"
    enabled: true
```

Semantics:

- **Newest = highest version**, compared path component by path component: numbers compare numerically (`15.13.0 < 15.15.2 < 15.100.0`, `v2 < v10`), and a pre-release ranks below its final release (`16.0.0-rc1 < 16.0.0`, while `16.0.0-rc1` still beats `15.15.2`). Between pre-releases of one release the stage orders them `dev < alpha < beta < pre/preview < rc` (`a`/`b` abbreviate alpha/beta), then the pre-release number (`1.0.0-beta.3 < 1.0.0-rc.1 < 1.0.0-rc.2`). mtime only breaks ties within one version; non-versioned names (`snapshot-a`, `release`) are ordered by newest mtime.
- **Resolved at render time, re-resolved at every connect and every stdio respawn** — so a plugin upgrade that deletes the old version directory takes effect when the server next starts or reconnects, without a config edit. The pattern must be absolute or start with `~`; a relative pattern never matches. Env vars inside the pattern are not expanded, and `**` recursive globs are not enabled.
- **`config.yaml` only** — a plugin-provided MCP server that uses `${latest:...}` anywhere in its definition is skipped with a warning, so a package cannot probe which paths exist on your machine.
- **No match keeps the literal placeholder** — the server fails to spawn with the unresolved pattern in the error, and the pattern is logged once (`${latest:...} matched no existing path`) instead of the server silently vanishing from the toolset. A later install recovers on the next connect, no restart needed.

Security note: when a `${latest:...}` pattern matches, it spawns whatever version the plugin/cache ecosystem last installed, **unsigned, with no human decision between release and execution** — the same auto-update-to-newest pattern as a package manager pointing at a moving origin, one hop downstream of the usual `mcp_servers` trust boundary. Only point it at ecosystems you already trust to install code on your machine.

## `tools` policy keys

| Key | Type | Meaning |
|---|---|---|
| `include` | string or list | Whitelist server-native MCP tools. Entries may be exact names or fnmatch-style globs (`*_radar_*`, `get_zones_*`) |
| `exclude` | string or list | Blacklist server-native MCP tools. Same exact-name / glob semantics as `include` |
| `resources` | bool-like | Enable/disable `list_resources` + `read_resource` |
| `prompts` | bool-like | Enable/disable `list_prompts` + `get_prompt` |

## Filtering semantics

### `include`

If `include` is set, only those server-native MCP tools are registered.

```yaml
tools:
  include: [create_issue, list_issues]
```

### `exclude`

If `exclude` is set and `include` is not, every server-native MCP tool except those names is registered.

```yaml
tools:
  exclude: [delete_customer]
```

### Precedence

If both are set, `include` wins.

```yaml
tools:
  include: [create_issue]
  exclude: [create_issue, delete_issue]
```

Result:
- `create_issue` is still allowed
- `delete_issue` is ignored because `include` takes precedence

## Utility-tool policy

Hermes may register these utility wrappers per MCP server:

Resources:
- `list_resources`
- `read_resource`

Prompts:
- `list_prompts`
- `get_prompt`

Events (only on servers with `events: true`):
- `list_event_types`
- `subscribe_event`
- `unsubscribe_event`

### Disable resources

```yaml
tools:
  resources: false
```

### Disable prompts

```yaml
tools:
  prompts: false
```

### Capability-aware registration

Even when `resources: true` or `prompts: true`, Hermes only registers those utility tools if the MCP session actually exposes the corresponding capability.

So this is normal:
- you enable prompts
- but no prompt utilities appear
- because the server does not support prompts

The event utilities are the exception. The MCP SDK drops a server's `events` capability while parsing
it, so Hermes cannot check for it and registers them whenever `events: true` is set.

## `enabled: false`

```yaml
mcp_servers:
  legacy:
    url: "https://mcp.legacy.internal"
    enabled: false
```

Behavior:
- no connection attempt
- no discovery
- no tool registration
- config remains in place for later reuse
- opening the server in Desktop or the `/mcp` picker, or running `hermes doctor --live`, does not start it

`hermes mcp test <name>`, `hermes mcp get <name> --probe` and `hermes mcp configure <name>` still connect, because
you asked for that server by name. They say that it is turned off and leave it off.

## Empty result behavior

If filtering removes all server-native tools and no utility tools are registered, Hermes does not create an empty MCP runtime toolset for that server.

## Example configs

### Safe GitHub allowlist

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [list_issues, create_issue, update_issue, search_code]
      resources: false
      prompts: false
```

### Stripe blacklist

```yaml
mcp_servers:
  stripe:
    url: "https://mcp.stripe.com"
    headers:
      Authorization: "Bearer ***"
    tools:
      exclude: [delete_customer, refund_payment]
```

### Resource-only docs server

```yaml
mcp_servers:
  docs:
    url: "https://mcp.docs.example.com"
    tools:
      include: []
      resources: true
      prompts: false
```

### TLS client certificate (mTLS)

For HTTP/SSE servers that require a client certificate, set `client_cert` (and optionally `client_key`):

```yaml
mcp_servers:
  # Combined cert + key in a single PEM file
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: "~/secrets/mcp-client.pem"

  # Separate cert and key files
  partner_api:
    url: "https://mcp.partner.example.com/mcp"
    client_cert: "~/secrets/client.crt"
    client_key: "~/secrets/client.key"

  # Encrypted key with a passphrase (3-element list form)
  bank_api:
    url: "https://mcp.bank.example.com/mcp"
    client_cert: ["~/secrets/client.crt", "~/secrets/client.key", "my-passphrase"]

  # Custom CA bundle (private CA / self-signed server)
  lab_api:
    url: "https://mcp.lab.local/mcp"
    ssl_verify: "~/secrets/lab-ca.pem"
    client_cert: "~/secrets/lab-client.pem"
```

Notes:
- Paths support `~` expansion. Missing files fail fast at connect time with a server-scoped error message.
- `ssl_verify: false` disables server certificate verification entirely. Don't use this with real services.
- Works on both Streamable HTTP and SSE transports.

## Reloading config

After changing MCP config, reload servers with:

```text
/reload mcp
```

## Tool naming

Server-native MCP tools become:

```text
mcp__<server>__<tool>
```

Examples:
- `mcp__github__create_issue`
- `mcp__filesystem__read_file`
- `mcp__my_api__query_data`

Utility tools follow the same prefixing pattern:
- `mcp__<server>__list_resources`
- `mcp__<server>__read_resource`
- `mcp__<server>__list_prompts`
- `mcp__<server>__get_prompt`

The double-underscore delimiter (`mcp__…__…`) matches the convention used by Claude Code, Codex, and OpenCode, and disambiguates the server/tool boundary even when either component contains underscores.

### Name sanitization

Any character outside ASCII letters, digits, or underscores (hyphens, dots, spaces, etc.) in both server names and tool names is replaced with an underscore before registration. This ensures tool names are valid identifiers for LLM function-calling APIs.

For example, a server named `my-api` exposing a tool called `list-items.v2` becomes:

```text
mcp__my_api__list_items_v2
```

When either component contains non-ASCII characters, Hermes also appends a stable hash of the original server and tool names. This keeps names such as `天气实况` and `生活指数` distinct after their characters become underscores. Generated names remain within the 64-character provider limit, and calls still use the original tool name on the MCP server. Existing ASCII naming behavior is unchanged.

Keep this in mind when writing `include` / `exclude` filters — use the **original** MCP tool name (including Unicode characters or hyphens/dots), not the sanitized version.

## OAuth 2.1 authentication

For HTTP servers that require OAuth, set `auth: oauth` on the server entry:

```yaml
mcp_servers:
  protected_api:
    url: "https://mcp.example.com/mcp"
    auth: oauth
```

Behavior:
- Hermes uses the MCP SDK's OAuth 2.1 PKCE flow (metadata discovery, client identification, token exchange, and refresh)
- On first connect, a browser window opens for authorization
- OAuth state is persisted in the active agent's `$HERMES_HOME/mcp-tokens/` and reused across sessions (a named agent normally uses `~/.hermes/profiles/<name>/mcp-tokens/`)
- Stored grants are reused and refreshed automatically when possible; a grant that can no longer be used requires re-authorization
- Only applies to HTTP/StreamableHTTP transport (`url`-based servers)
- Under a [multiplexed gateway](../user-guide/multi-profile-gateways.md), an OAuth connection is never shared across agents: each agent authenticates with its own token and opens its own connection, even when the `mcp_servers` entries are identical

### Persisted OAuth state

OAuth JSON state is stored in the active profile's `$HERMES_HOME/mcp-tokens/` directory (`~/.hermes/mcp-tokens/` for the default profile): `<server>.json` stores tokens, `<server>.client.json` stores client registration, and `<server>.meta.json` stores discovered authorization-server metadata, including the token endpoint and the host that provided it. A server configured with `oauth.client_id` also gets `<server>.client-binding.json`, which records the authorization server that client first signed in with so its secret is never presented to a different one. Here `<server>` is the sanitized server name used for filenames. Files are created as needed; internal lock, marker, or backup files may also be present.

Hermes restores cached metadata on startup. If it is missing and stored tokens exist, Hermes attempts metadata discovery before refresh; keeping the metadata file avoids that extra discovery step and preserves the discovered token endpoint. Missing metadata does not by itself require a new login, but failed discovery or refresh can still require re-authorization.

When pre-seeding another machine, stop Hermes processes using that server on the source first, then copy whichever of these JSON files exist (including `<server>.client-binding.json`) into the destination profile's `mcp-tokens/` directory. Keep the same server configuration, restrict file access to the Hermes service account, and use mode `0600` on Unix. Do not share refresh tokens between concurrently running machines.

### Device-code login (RFC 8628)

For an authorization server advertising `device_authorization_endpoint`, explicitly choose
device authorization from a terminal on the machine running Hermes:

```bash
hermes mcp login protected_api --flow device
```

Open the printed verification URL on any device and enter the displayed user code.
Hermes polls for approval, respects `authorization_pending` and `slow_down`, and stops
on denial or expiry. No browser is launched and no callback listener is needed.
`oauth.timeout` bounds the approval wait (default 300 seconds), also limited by the code's lifetime.
When the server's protected-resource metadata lists several authorization servers, device
login scans them in order and uses the first one whose metadata issuer matches its advertised
URL and that offers the `device_code` grant (a browser-only server listed first is skipped);
the only accepted difference is the path-scoped shape described under "OAuth-authenticated HTTP servers"
in the MCP feature guide (a server advertised as `https://host/path` whose document at
`/.well-known/oauth-authorization-server/path` names `https://host`).

Without protected-resource metadata, device login reads the authorization-server metadata from the
MCP host. When that document names an issuer on another host and its token, registration or device
endpoint is somewhere else, Hermes reads the issuer's own metadata and uses the endpoints listed
there. It tries each well-known location of the issuer until one serves usable metadata; if none
does, login stops with `Authorization server metadata issuer mismatch` and the last reason. An MCP
server on `https` must name an `https` issuer. A browser sign-in page on another host does not
matter to device login, and is not saved for a later browser sign-in.

Set `oauth.flow: device` on the server to make `hermes mcp login` and `hermes mcp reauth`
(including `reauth --all`) use device authorization. `login --flow browser` overrides that
setting for one login; browser PKCE remains the default. Unsupported metadata produces
an actionable error rather than silently falling back to a different flow.

Device login requests the device and refresh grants during dynamic registration, or uses
your configured `oauth.client_id`, `oauth.client_secret`, and `oauth.token_endpoint_auth_method`.
The registered client must permit device authorization. The browser CIMD document is not used.
`oauth.scope` is sent on the device authorization request exactly as you wrote it. If you leave it
unset and the authorization server lists `offline_access` in `scopes_supported` (and does not exclude
the `refresh_token` grant), Hermes asks for `offline_access` plus the scope in the server's 401
challenge, else the scopes the resource advertises, so the sign-in keeps working after the first access
token expires. If the server refuses that, the request is sent once more without a scope. With your own
`oauth.scope`, add `offline_access` to it on such a server. `oauth.user_agent` also applies to token polling. Tokens, registration, and issuer metadata stay in the active agent's
MCP token store and the existing runtime refresh path reuses them after a restart.
Failed device grants do not replace previously saved credentials.

Initial device login is terminal-only: dashboard/browser callbacks and background reconnects
do not start device authorization. Run the login command against the **same agent and host**
as the gateway. An expired/rejected device grant without a usable refresh token requires
another explicit login.

### Client identification: CIMD and DCR

Hermes identifies itself to authorization servers with a **Client ID Metadata Document** (CIMD), the mechanism the MCP `2026-07-28` spec adopted in place of Dynamic Client Registration. The document is published at
`https://hermesagent.com/oauth/client-metadata.json`, and that URL *is* the `client_id` — the authorization server fetches it to learn Hermes' name, logo, and permitted redirect URIs. Nothing is registered per install, and nothing is user-specific.

Earlier releases used `https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json`. A server login made with one of them keeps that `client_id`, because Hermes reuses a saved client registration instead of starting a new one, so it goes on working after an upgrade. The old document stays published for those logins. Run `hermes mcp login <server>` to move one to the new `client_id`.

The final choice belongs to the authorization server: the SDK sends the document URL as the `client_id` only when the server advertises `client_id_metadata_document_supported: true` in its metadata, and otherwise registers via DCR exactly as before. DCR is deprecated in the MCP spec but still what almost every deployed server uses today.

#### Callback ports

The document declares a fixed set of loopback redirect URIs, and the spec requires the redirect URI in an authorization request to be an *exact string match* against one of them — so a CIMD flow cannot use the random high port Hermes normally picks. Hermes therefore pins the callback to one of ports `27890`–`27894`.

That pin has to be chosen before the server's capabilities are known, because the redirect URI is fixed at the start of the flow while the server's metadata only arrives partway through. So Hermes pins the port for any flow that *could* end up using CIMD, and reverts to a random port for the rest:

- A server Hermes has connected to before, whose cached metadata does not advertise CIMD, keeps the random port it has always used.
- A server Hermes has never reached gets a pinned port on that first login, since guessing is the only way CIMD can ever be used.
- Anything that would move the callback elsewhere reverts too: a pre-registered `oauth.client_id`, an `oauth.client_secret`, a custom `oauth.client_name` or `oauth.token_endpoint_auth_method`, an `oauth.redirect_uri` or `oauth.redirect_port` override, a dashboard- or desktop-driven login, an existing client registration on disk, or all five ports being held by other processes.

Each pinned port is bound as soon as it is chosen and held until the browser redirect arrives, so two concurrent logins — a second agent, or another server in the same process — cannot land on the same listener.

#### When a server rejects the document

If a server fetches the document and refuses it at the *token* endpoint (`invalid_client`), Hermes logs the rejection, records it under `~/.hermes/mcp-tokens/<server>.cimd-off`, and uses DCR for that server from then on.

A server that cannot fetch or validate the document at all aborts at the *authorization* endpoint instead, before any redirect happens. There is no signal Hermes can observe there, so the browser shows an invalid-client error and the login times out after five minutes. The timeout message names the document and points at `cimd: false`. Running `hermes mcp login <server>` clears the recorded rejection, so a corrected document gets another chance.

#### Optional per-server keys

```yaml
mcp_servers:
  protected_api:
    url: "https://mcp.example.com/mcp"
    auth: oauth
    oauth:
      client_metadata_url: "https://example.com/my-cimd.json"  # self-hosted document
      cimd: false                                              # force DCR
      user_agent: "My-MCP-Client/1.0"                          # token-request User-Agent
```

`client_metadata_url` must be an HTTPS URL with a path (no bare origin, no fragment, no userinfo, no `.`/`..` segments) that returns `200` and `Content-Type: application/json` with **no redirect** — authorization servers are forbidden from following redirects when fetching it. Hermes still pins its callback to the same `27890`–`27894` range, so a self-hosted document must declare all ten loopback URIs (`http://127.0.0.1:<port>/callback` and `http://localhost:<port>/callback` for each port), and its `client_id` must be its own URL.

`user_agent` replaces the default `User-Agent` on **token-endpoint requests only** (authorization-code exchange, refresh and the device-flow token poll). Without it Hermes sends `Hermes-Agent/<version>` — never a header-less request, which WAF-fronted authorization servers answer with `403`. It never applies to MCP traffic, and no other OAuth-only headers are configurable (the server's `headers` reach OAuth requests on its own origin, see below). Empty or null values are ignored. A failed exchange reports the status plus a short, redacted excerpt of the error body (a WAF's "Request blocked" page vs the issuer's `invalid_grant`), so the cause is visible without packet captures. `hermes mcp login` clears the stale grant and client registration before re-authorizing but keeps the cached authorization-server metadata, so the announced authorize URL stays the discovered one even when the metadata document cannot be re-fetched.

OAuth discovery and dynamic-client-registration requests (the `/.well-known/...` metadata documents and the `registration_endpoint` POST) always carry `User-Agent: Hermes-Agent/<version>`. The MCP SDK builds those requests without any client default headers, and WAF-fronted authorization servers answer a header-less request with `403` — the metadata document then looks unreadable, registration falls back to a guessed `/register` on the MCP host, and the login fails with `Registration failed: 404`. When every metadata fetch does fail, the error now leads with those statuses (`Could not read authorization-server metadata (403 from https://…/.well-known/oauth-authorization-server; …)`) before the registration fallback's own error.

A server's configured `headers` also go on every OAuth request to the **MCP server's own origin** (same scheme, host and port as its `url`): metadata discovery, client registration, the token exchange and refresh, and the device flow. This lets `hermes mcp login` reach a server behind an auth proxy that turns away requests without its headers, such as Cloudflare Access service tokens (`CF-Access-Client-Id` / `CF-Access-Client-Secret`) or an API-gateway key. Without them, each OAuth request got the proxy's `302` to its login page. They are never sent to an authorization server on another origin, and OAuth requests do not follow a redirect that leaves the origin. A `User-Agent` in `headers` replaces Hermes' default there; `oauth.user_agent` still wins on token requests. `Accept`, `Authorization`, `Content-Type`, `Host`, `Mcp-Session-Id` and `Mcp-Protocol-Version` are never copied.

## Add to Hermes link

MCP vendors and docs can offer a one-click **"Add to Hermes"** button that opens the Hermes desktop app with a pre-filled server config, mirroring Cursor's `cursor://anysphere.cursor-deeplink/mcp/install` scheme:

```text
hermes://mcp/install?name=NAME&config=BASE64
```

- `name` — the server name. Must match `^[A-Za-z0-9._-]{1,64}$`.
- `config` — the server config object as **base64url-encoded JSON** (standard base64 is also accepted). The decoded JSON must be an object with either a string `url` field (`http://`/`https://` only) or a string `command` field, and may carry any of the server keys documented above. Payloads over 32KB are rejected.

Example (JavaScript):

```js
const config = { url: 'https://mcp.example.com/mcp' }
const link = `hermes://mcp/install?name=example&config=${btoa(JSON.stringify(config))
  .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')}`
```

Opening the link never installs anything by itself: the desktop app shows a confirmation dialog with the server name and the full pretty-printed config (with an extra caution for `command`-based servers, which run a local process), and the user must explicitly confirm. Existing server names are never overwritten — the user is asked to rename or cancel.
