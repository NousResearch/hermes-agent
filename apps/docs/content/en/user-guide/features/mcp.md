---
sidebar_position: 4
title: "MCP (Model Context Protocol)"
description: "Connect Hermes Agent to external tool servers via MCP — and control exactly which MCP tools Hermes loads"
---

# MCP (Model Context Protocol)

Python dependency commands on this page use a
[PM-prepared source checkout](../../reference/package-management.md#developer-workflow).
After a dependency change, reactivate the checkout and restart Hermes.

MCP lets Hermes Agent connect to external tool servers so the agent can use tools that live outside Hermes itself — GitHub, databases, file systems, browser stacks, internal APIs, and more.

If you have ever wanted Hermes to use a tool that already exists somewhere else, MCP is usually the cleanest way to do it.

:::tip[Coming from Claude Code?]
The `mcpServers` block in your `~/.claude.json` maps to `mcp_servers` in Hermes' `config.yaml` — and `hermes import-agent claude-code` (from the `agent-importers` plugin) migrates it, along with skills and instructions. See [Import from Other Agents](../import-from-other-agents.md).
:::

## What MCP gives you

- Access to external tool ecosystems without writing a native Hermes tool first
- Local stdio servers and remote HTTP MCP servers in the same config
- Automatic tool discovery and registration at startup
- Utility wrappers for MCP resources and prompts when supported by the server
- Per-server filtering so you can expose only the MCP tools you actually want Hermes to see

## Quick start

1. MCP support ships with the standard install — no extra step needed.

2. Add an MCP server to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/projects"]
```

3. Start Hermes:

```bash
hermes chat
```

4. Ask Hermes to use the MCP-backed capability.

For example:

```text
List the files in /home/user/projects and summarize the repo structure.
```

Hermes will discover the MCP server's tools and use them like any other tool.

## Adding a server from the command line

`hermes mcp add` connects to a server, lists its tools, lets you pick which
ones the agent sees, and saves the result to `config.yaml`:

```bash
hermes mcp add deepwiki --url https://mcp.deepwiki.com/mcp             # remote, no auth
hermes mcp add linear --url https://mcp.linear.app/mcp --auth oauth    # remote, browser OAuth
hermes mcp add filesystem --command npx --args -y @modelcontextprotocol/server-filesystem /home/user/projects
```

With `--auth oauth`, Hermes runs the OAuth sign-in before it lists the tools
(see [OAuth-authenticated HTTP servers](#oauth-authenticated-http-servers)).
Otherwise an HTTP server asks whether it needs authentication; yes prompts for
a bearer token, stored in `~/.hermes/.env` as `MCP_<NAME>_API_KEY` with only a
`${VAR}` reference in `config.yaml`. `--env
KEY=VALUE` passes environment variables to a stdio server, and `--args` must
come last.

If the server cannot be reached, Hermes offers to save it disabled so you can
fix the problem and run `hermes mcp test <name>` later. Start a new session,
or run `/reload mcp`, to load a newly added server into a running session.

### Managing servers from chat

You can also ask the agent in chat to add a plain MCP server, check on it,
enable, disable or remove it, or authorize it again. The agent calls
`manage_connections` with an `mcp: true` target and the `install`, `status`,
`enable`, `disable`, `remove` or `authorize` action. Every change asks you
first, and a cron job or other run with nobody to approve can only check
status. A server that needs API keys is installed only where a setup card can
collect them (the desktop app, the terminal UI and the classic CLI), so keys
never pass through the chat. Removing a server also deletes its stored OAuth
tokens. Servers that come from an installed plugin are not plain servers: the
agent cannot change them, so manage them through the plugin. Hosted app
connections (Gmail and other apps signed in through the Nous Portal) use the
same tool without `mcp: true`; the agent can connect them but cannot
disconnect them, which you do from the desktop app or the Portal.

For an OAuth server a setup card appears in the desktop app (a
dialog), the terminal UI (`hermes --tui`, a callout above the composer) and
the classic CLI (a panel). The card shows the authorization link; Hermes never
opens the browser by itself: click **Open in browser** on the desktop, or
press Enter in the terminal. Over SSH the card tells you how to reach the
callback port or paste the redirected URL. In messaging apps there is no card;
the agent relays the link.

:::note[The MCP catalog was removed]
Earlier releases shipped a catalog of reviewed MCP servers, installed with
`hermes mcp install <name>`. Servers you installed that way are ordinary
`mcp_servers` entries in `config.yaml` and keep working unchanged.
`hermes mcp install`, `hermes mcp catalog` and `hermes mcp picker` now only
print the `hermes mcp add` command to use instead.
:::

### Tool selection

After the connection succeeds, Hermes lists every tool the server exposes and
asks `Enable all N tools? [Y/n/select]`. `select` opens a checklist:

```
Select tools for 'linear' (SPACE toggle, ENTER confirm)
  [x] find_issues       Find issues matching a query
  [x] get_issue         Get a single issue
  [x] create_issue      Create a new issue
  [ ] delete_workspace  Delete a Linear workspace
  ...
```

Submit the checklist with ENTER. The checked tools are saved in
`mcp_servers.<name>.tools.include`, even if every box is checked. Answer `Y`
at the initial prompt instead to leave the filter unset. For servers with very
large surfaces, edit `mcp_servers.<name>.tools.exclude` in `config.yaml`
instead: a block-list of names and glob patterns keeps tools the server adds
later enabled.

### Updating tool selection later

```bash
hermes mcp configure linear
```

Reopens the same checklist with your current selection pre-checked. Use this
when you want more tools enabled, or when the server has added new tools that
you want to opt into.

### Runtime `${ENV_VAR}` substitution

Inside a server's `command`, `args`, `url` and `headers`, `${VAR}`
placeholders are resolved at server-connect time from environment variables
(which include everything in `~/.hermes/.env`). Use this to keep a secret out
of `config.yaml`, or to reference a value configured elsewhere, e.g.
`${HOME}/foo` or `${MY_PROVIDER_TOKEN}`.

Cursor-style context variables are also substituted (case-sensitive):
`${userHome}` (home directory), `${workspaceFolder}` (session workspace
root), `${workspaceFolderBasename}`, and `${pathSeparator}` / `${/}`
(the OS path separator). See the
[MCP config reference](../../reference/mcp-config-reference.md) for details.

### n8n's official MCP server

n8n's official MCP server connects directly to your n8n Cloud or self-hosted
instance over HTTP with browser OAuth. No local bridge or n8n API key is
required.

1. Ask an owner or admin to enable **Settings > Instance-level MCP** in n8n.
2. Open **Connect** and copy the full **Server URL** ending in
   `/mcp-server/http`, not the editor URL. Older versions show the endpoint
   directly on the MCP settings page.
3. Add it with that URL:

   ```bash
   hermes mcp add n8n-official --url https://your-instance.app.n8n.cloud/mcp-server/http --auth oauth
   ```

4. Complete browser OAuth. If needed, run `hermes mcp login n8n-official` or use
   **Authorize** on the configured server in Desktop or the dashboard.
5. Review tools with `hermes mcp configure n8n-official`, then start a new session or
   use `/reload mcp`.

The Hermes backend must be able to reach the URL. n8n controls permissions
and workflow exposure; some tools modify or run workflows. See
[n8n's connection guide](https://docs.n8n.io/connect/connect-to-n8n-mcp-server/).

Existing installations of the retired third-party `n8n` bridge keep their
`mcp_servers` configuration, credentials, installed files and selected tools,
and continue to load as configured MCP servers. Nothing migrates them to
n8n's official server.

### Servers that need your own OAuth app (no DCR)

Some vendors run their remote MCP behind OAuth but do **not** offer Dynamic
Client Registration — every client must be an app the user pre-registers in
the vendor's developer console. Asana's V2 server
(`https://mcp.asana.com/v2/mcp`) is one example: the retired V1
`https://mcp.asana.com/sse` server accepted any client; V2 does not.

Register an app in the vendor's console, put its Client ID and Client secret
in the agent's `~/.hermes/.env` (for example `ASANA_CLIENT_ID` and
`ASANA_CLIENT_SECRET`), and reference them from `config.yaml`:

```yaml
mcp_servers:
  asana:
    url: https://mcp.asana.com/v2/mcp
    auth: oauth
    oauth:
      client_id: "${ASANA_CLIENT_ID}"
      client_secret: "${ASANA_CLIENT_SECRET}"
      redirect_host: localhost      # the vendor matches the redirect URL exactly
      redirect_port: 27890          # register http://localhost:27890/callback on the app
```

Then run `hermes mcp login <name>` and restart (or `/reload mcp`) the session
or gateway that should expose the tools. The dashboard / Desktop **Authorize**
button works too: because the client is pre-registered with a pinned
`redirect_port`, Hermes keeps the registered loopback callback
(`http://localhost:27890/callback`) instead of the dashboard's own callback
URL — so the browser you approve in must run on the same machine as the Hermes
process. For a remote host, use `hermes mcp login` over SSH port-forwarding.

### GitHub

Hermes's bundled `github/*` skills driving the `gh` CLI are the GitHub
integration: GitHub's hosted MCP requires each client to bring its own OAuth
app (generic dynamic client registration is rejected). On Desktop, GitHub
mentions offer the `github-auth` skill when `gh` isn't signed in yet.

## Two kinds of MCP servers

### Stdio servers

Stdio servers run as local subprocesses and talk over stdin/stdout.

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
```

Use stdio servers when:
- the server is installed locally
- you want low-latency access to local resources
- you are following MCP server docs that show `command`, `args`, and `env`

### HTTP servers

HTTP MCP servers are remote endpoints Hermes connects to directly.

```yaml
mcp_servers:
  remote_api:
    url: "https://mcp.example.com/mcp"
    headers:
      Authorization: "Bearer ***"
```

Use HTTP servers when:
- the MCP server is hosted elsewhere
- your organization exposes internal MCP endpoints
- you do not want Hermes spawning a local subprocess for that integration

A server with `headers` and no `auth: oauth` authenticates with those headers only: an OAuth authorization for it (asked of the agent, or from the Desktop/dashboard *Authorize* button) is refused and its entry is left as it is. If an older Hermes left such an entry with `auth: oauth` (the gateway then logs `non-interactive environment and no cached tokens found` at every start), delete that line and the server connects with its headers again.

HTTP and SSE servers honor the standard proxy settings: `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` (a `socks://` alias is normalized to `socks5://`, and a value without a scheme such as `proxy.corp:3128` is read as `http://proxy.corp:3128`, as `curl` reads it), then the OS proxy (Windows registry, macOS system settings), with `NO_PROXY` hosts — including CIDR ranges and `*.example.com` patterns — connecting directly.

### OAuth-authenticated HTTP servers

Most hosted MCP servers (Cloudflare, Linear, Sentry, Atlassian, Asana, Figma, Stripe, …) require OAuth 2.1 instead of a static bearer token. Set `auth: oauth` and Hermes handles discovery, client identification, PKCE, token exchange, refresh, and step-up auth via the MCP Python SDK.

Hermes identifies itself with a [Client ID Metadata Document](../../reference/mcp-config-reference.md#client-identification-cimd-and-dcr) on servers that support one, and falls back to Dynamic Client Registration on those that don't. Both are automatic; there is nothing to configure.

:::tip[Figma remote MCP]
Figma's hosted endpoint (`https://mcp.figma.com/mcp`) allowlists Dynamic Client Registration by **exact `client_name`** — bare `"Hermes Agent"` 403s, while `"Claude Code"` and `"Codex"` succeed. Hermes auto-sets `oauth.client_name: "Claude Code"` for `mcp.figma.com` so install/login works without a special trick:

```yaml
mcp_servers:
  figma:
    url: "https://mcp.figma.com/mcp"
    auth: oauth
```

Or: `hermes mcp add figma --url https://mcp.figma.com/mcp --auth oauth`.
:::

```yaml
mcp_servers:
  linear:
    url: "https://mcp.linear.app/mcp"
    auth: oauth
```

On first connect, Hermes prints an authorize URL, opens your browser when possible, and waits for the OAuth callback on a local loopback port. OAuth state is cached per profile and reused across sessions.

OAuth JSON state is stored in the active profile's `$HERMES_HOME/mcp-tokens/` directory (`~/.hermes/mcp-tokens/` for the default profile): `<server>.json` stores tokens, `<server>.client.json` stores client registration, and `<server>.meta.json` stores discovered authorization-server metadata, including the token endpoint. Here `<server>` is the sanitized server name used for filenames. Files are created as needed; internal lock, marker, or backup files may also be present. On Unix, JSON state files are written with mode `0600`.

Hermes restores cached metadata on startup. If it is missing and stored tokens exist, Hermes attempts metadata discovery before refresh; keeping the metadata file avoids that extra discovery step and preserves the discovered token endpoint. Missing metadata does not by itself require a new login, but failed discovery or refresh can still require re-authorization.

If the token endpoint answers a refresh with HTTP 429 or 5xx, Hermes keeps the sign-in and reports a temporary connection error instead of starting a new login. It waits for the server's `Retry-After` (one second when missing or unreadable, at most an hour) before it refreshes again. A rejected grant (`400 invalid_grant`) still requires signing in again.

Refresh tokens are bound to the authorization server that granted them: Hermes records the discovered issuer alongside the cached tokens and, if a server's advertised authorization server ever changes (server migration, metadata edit, or hijack), the stored refresh token is dropped instead of being sent to the new issuer. The current access token keeps working until it expires, then a normal re-authorization runs against the new issuer.

Stored tokens are also tied to the server `url` they were granted for. If you change the `url` but keep the server name, Hermes won't use the old tokens at the new URL. You can switch back to the original URL and reuse valid tokens before starting a new sign-in. To use the new URL, run `hermes mcp login <server>` or select *Authorize* in Desktop or the dashboard. The stored sign-in stays in use until the new one succeeds. When a new sign-in fails, times out or is cancelled, Hermes asks whether to keep the previous one: the terminal asks `Keep using your previous sign-in to NAME? [Y/n]`, and Desktop and the dashboard show **Keep** and **Sign out**. It is deleted only when you answer `n` or choose **Sign out**; without a terminal, and for `reauth --all`, Hermes keeps it and prints how to sign out. `hermes mcp login` exits with 0 when you are signed in, 1 when the sign-in did not complete, and 3 when the server is not in the config. Older token files without a URL record adopt the first URL they're used with. The cached metadata is tied to the `url` the same way: a sign-in at the new URL uses only what the new server publishes.

The redirect back from the authorization server is checked against RFC 9207: when the server's metadata advertises `authorization_response_iss_parameter_supported`, a redirect without a matching `iss` is rejected. Figma's authorization server (`https://api.figma.com`) advertises that support and then omits `iss`; Hermes fills the missing value from the discovered issuer for that one issuer and logs a warning, so `hermes mcp login figma` completes. A present-but-different `iss` is still rejected, and no other server gets the exemption.

The authorization server's metadata document must name the server the resource advertised (RFC 8414 §3.3); a document for a different server is rejected before any registration or login. One shape is accepted without an exact match: a server advertised with a path (`https://host/path`) whose document, fetched from `https://host/.well-known/oauth-authorization-server/path`, names the origin `https://host` as its issuer — Strava's MCP connector publishes exactly that pair. Only the origin's operator controls that well-known location, so the document is treated as the advertised server's own; a document naming another origin or another path, or one reached only through a redirect or a fallback location, still fails with `Authorization server metadata issuer mismatch`.

**Google-hosted servers (Gmail, Calendar).** Google only issues a refresh token when the authorization request carries `access_type=offline`, which MCP discovery never advertises. Hermes adds it (plus `prompt=consent`, so a repeat login is re-granted one) whenever the discovered authorization server is `accounts.google.com`, so the connection persists across restarts and works from `hermes gateway`. Other issuers' requests are untouched.

**Remote / headless hosts.** When Hermes runs on a different machine than your browser, the loopback callback can't reach your laptop. Ways to complete the flow:

- **Hermes Desktop (automatic):** when you run the OAuth sign-in from the Desktop app's MCP setup UI against a remote backend, Desktop hosts the callback listener on *your* machine and relays the authorization back to that machine automatically — no tunnel, paste, or proxy needed. Requires both the Desktop app and the backend to be up to date.
- **Paste-back (no setup):** on an interactive terminal Hermes prints "Or paste the redirect URL here…" alongside the authorize URL. Open the URL in your browser, approve, copy the full URL the browser ends up on (the redirect will show a connection error — that's expected), paste it at the prompt. Bare `?code=…&state=…` query strings work too.
- **Device-code login (no callback at all):** if the server's authorization server advertises a device authorization endpoint, run `hermes mcp login <server> --flow device` on the machine running Hermes. It prints a verification URL and a short code; open the URL on any device, enter the code, and Hermes polls for approval. No browser is launched on the host and no callback listener is needed. Set `oauth.flow: device` on the server to make `login` and `reauth` use it by default. Details: [Device-code login](../../reference/mcp-config-reference.md#device-code-login-rfc-8628).
- **SSH port forward:** `ssh -N -L <port>:127.0.0.1:<port> user@host` in a separate terminal, then let the redirect flow normally.
- **Proxied callback (`redirect_uri`):** when a public HTTPS endpoint forwards to the host (e.g. a Tailscale Funnel or reverse proxy pointed at the callback port), set `oauth.redirect_uri` and the browser redirect reaches Hermes on its own — no tunnel or paste needed:

```yaml
mcp_servers:
  myserver:
    url: "https://mcp.example.com/mcp"
    auth: oauth
    oauth:
      redirect_port: 8765                                # fixed port for the proxy to target
      redirect_uri: "https://oauth.example.ts.net/callback"
```

For fully headless gateways (messaging bot, no interactive terminal at all), the optional [`mcp-oauth-remote-gateway` skill](../skills/optional/mcp/mcp-mcp-oauth-remote-gateway.md) walks the agent through completing the flow manually and writing tokens where Hermes expects them.

**Pitfall — WAF rejects `127.0.0.1` redirect URIs.** A few providers front their authorization server with a WAF that 403s any authorize request whose query string contains a literal `127.0.0.1` (Reclaim.ai's AWS API Gateway is a known example — every attempt returns `{"message":"Forbidden"}` before reaching the OAuth app). Set `oauth.redirect_host: localhost` to use `http://localhost:<port>/callback` instead; the callback listener still binds `127.0.0.1` either way.

See [OAuth over SSH / Remote Hosts](../../guides/oauth-over-ssh.md#mcp-servers) for the full walkthrough, including DCR-less servers (e.g. Slack), pre-registered `client_id`/`client_secret`, scope customization, and re-auth via `hermes mcp login <server>`.

**Pitfall — providers that don't support automatic registration (Google Drive, Atlassian).** Some servers reject the dynamic client registration step (RFC 7591) that bare `auth: oauth` relies on — Google's official Drive server (`https://drivemcp.googleapis.com/mcp/v1`) returns a `400 Bad Request`, so no OAuth client is created and no token is acquired. The symptom is subtle: these servers also serve `tools/list` *without* auth, so `hermes mcp login` can list the tools and look like it worked, but every real tool call later times out. `hermes mcp login` now detects this (it checks that a token actually landed on disk) and tells you to supply your own OAuth client. Create one in the provider's console and add it to config:

```yaml
mcp_servers:
  googledrive:
    url: "https://drivemcp.googleapis.com/mcp/v1"
    auth: oauth
    oauth:
      client_id: "<your-oauth-client-id>"
      client_secret: "<your-oauth-client-secret>"
```

Then run `hermes mcp login googledrive` — with the pre-registered client, Hermes skips registration and runs the normal browser authorization flow.

A configured `client_id`/`client_secret` is tied to the authorization server it first signs in with. If the MCP server later points at a different authorization server, Hermes never sends that secret there: it registers a new client with the new server, or fails the sign-in if that server offers no registration. When the server points back at the original authorization server, `hermes mcp login <server>` uses your configured client again. `hermes mcp remove` clears the tie, so a server re-added under the same name starts fresh.

**Servers that only ask for auth at call time.** Some servers serve `initialize` and `tools/list` anonymously and return `401` only on `tools/call` — a shape the MCP authorization spec allows. Such a server connects fine with a bare `url:` entry, and the first tool call comes back as a `needs_reauth` error telling the model the server requires sign-in. Run `hermes mcp login <server>`: for a `url`-only entry (no `auth`, no `headers`) it runs the OAuth flow and, once a token lands, writes `auth: oauth` to the entry for you. A server configured with static `headers` is still refused there — its `401` means the configured token is wrong, not that OAuth is missing — and so is a plugin server whose token its app publishes at connect time (restart or reconnect the app instead). Only the call whose own request the server refused gets the sign-in error: a concurrent call, even of the same tool, keeps its own error, and a `401` the OAuth flow already recovered by resending the request does not turn a later failure of that request into an auth retry. Known gap: the browser flow starts on the server's `401`, so a server that never challenges `initialize` can still end with "no OAuth token was obtained".

**A tool that needs more access than you approved.** A server may refuse one call because your sign-in lacks a scope (HTTP 403 `insufficient_scope`). Your sign-in stays valid and the other tools keep working. The agent gets an error that names the missing scope and asks you whether to allow it. To allow it, set `oauth.scope` to the scopes you already have plus the new one, then sign in again. The error contains both commands, with `-p <profile>` when the chat runs in a named profile:

```bash
hermes config set mcp_servers.<server>.oauth.scope "files:read files:write"
hermes mcp login <server>
```

Signing in again without setting `oauth.scope` usually asks for the same scopes as before. Running chats use the new sign-in without a restart. When you are at a terminal, Hermes opens the consent page by itself, but only if the refusal names a scope that your sign-in is not known to have and that `oauth.scope`, when set, includes. If you approve and the provider still does not grant that scope, Hermes does not ask for it again until you sign in again or restart Hermes. If the server does not say which scope is missing, the error contains no commands: look the scope up in the server's documentation or ask its admin.

**Pitfall — config auto-reload race.** When you edit `~/.hermes/config.yaml` from inside a running Hermes session, the CLI auto-reloads MCP connections with a 30s timeout. That's not enough for an interactive OAuth flow. Add the entry, then run `hermes mcp login <server>` from a fresh terminal — it waits the full 5 minutes for you to complete auth.

**Need longer than 5 minutes to approve?** Set `oauth.timeout` on the server entry (seconds). `hermes mcp login`, the dashboard and Desktop re-auth all wait `oauth.timeout` + 15 s (or the entry's `connect_timeout`, whichever is longer); a login that still runs out of time reports `Connecting to MCP server '<name>' timed out after Ns` naming both knobs instead of a blank failure line.

## mTLS / client certificates

Remote HTTP MCP servers that require mutual TLS (client-certificate authentication) are supported via `client_cert` / `client_key`. Hermes passes the resolved certificate to the underlying HTTP client for the TLS handshake.

`client_cert` accepts three shapes:

- **A single combined PEM path** — one file holding both the certificate and the private key:

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: "~/.certs/mcp-client.pem"
```

- **A `[cert, key]` 2-tuple** — certificate and key in separate files (equivalent to setting `client_cert` + `client_key`):

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: ["~/.certs/mcp-client.crt", "~/.certs/mcp-client.key"]
```

- **A `[cert, key, password]` 3-tuple** — when the private key is encrypted, the third element is the key passphrase:

```yaml
mcp_servers:
  internal_api:
    url: "https://mcp.internal.example.com/mcp"
    client_cert: ["~/.certs/mcp-client.crt", "~/.certs/mcp-client.key", "${MCP_KEY_PASSWORD}"]
```

You can also keep the cert and key fully separate via `client_cert` (combined PEM) plus an explicit `client_key`. Paths support `~` expansion; a missing file raises a clear, server-scoped error rather than an opaque TLS handshake failure.

## Per-user identity header

Remote HTTP/SSE MCP servers that key behavior on a caller identity (per-user rate limits, audit trails, multi-tenant routing) can be sent an identity header on every request via `identity_header`:

```yaml
mcp_servers:
  team_api:
    url: "https://mcp.team.example.com/mcp"
    identity_header:
      name: "X-User-Id"
      value_from: "static"   # "static" (default) or "profile"
      value: "alice"         # required for static
```

- `value_from: static` sends the literal `value` from config.yaml.
- `value_from: profile` sends the active Hermes agent name, resolved once at connect time — useful when multiple agents on one machine talk to the same server and it needs to tell them apart.

An explicit entry in the server's `headers` mapping with the same name (any casing) always wins; the identity header never overrides your own header config. Invalid `identity_header` blocks are warned about and ignored — they never block the server from connecting. On stdio servers the key is ignored with a warning (stdio transports have no headers).

## Basic configuration reference

Hermes reads MCP config from `~/.hermes/config.yaml` under `mcp_servers`.

### Common keys

| Key | Type | Meaning |
|---|---|---|
| `command` | string | Executable for a stdio MCP server |
| `args` | list | Arguments for the stdio server |
| `env` | mapping | Environment variables passed to the stdio server |
| `cwd` | string | Working directory for the stdio server process; a leading `~` is your home folder. Default: the session working directory when one is pinned (ACP/gateway sessions, `terminal.cwd`), else the Hermes process directory |
| `url` | string | HTTP MCP endpoint |
| `headers` | mapping | HTTP headers for remote servers |
| `client_cert` | string \| list | Client certificate for mTLS — a combined PEM path, or `[cert, key]` / `[cert, key, password]` |
| `client_key` | string | Client private-key PEM path (when separate from `client_cert`) |
| `identity_header` | mapping | Optional per-user identity header for HTTP/SSE servers — `{name, value_from: static\|profile, value}` |
| `timeout` | number | Tool call timeout |
| `connect_timeout` | number | Initial connection timeout (also bounds the MCP `initialize` handshake) |
| `lazy` | bool | If `true`, register the server's tools from the schema cache at startup and only start/connect it on the first tool call (default `false`). Needs one prior live connect to fill the cache. |
| `idle_timeout_seconds` | number | Recycle a stdio server after this many seconds without a tool call (`0` = never, default). The server restarts transparently on the next tool call. |
| `max_lifetime_seconds` | number | Recycle a stdio server after this total age (`0` = never, default). Restarts transparently on next use. |
| `enabled` | bool | If `false`, Hermes skips the server entirely |
| `supports_parallel_tool_calls` | bool | If `true`, tools from this server may run concurrently |
| `events` | bool | If `true`, register the experimental MCP events tools for this server (default `false`). See [MCP Events](#mcp-events-experimental) |
| `single_instance` | bool | If `true`, this stdio server must have exactly one live child system-wide (a single-writer datastore). A second Hermes context that finds the resource already held parks quietly — no timed self-probe — and is revived by an explicit reconnect (`/reload mcp` or `hermes mcp` refresh) once the owning instance exits. |
| `tools` | mapping | Per-server tool filtering and utility policy |

### Minimal stdio example

```yaml
mcp_servers:
  filesystem:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/allowed/dir"]
```

### Recycling memory-heavy stdio servers

Browser-based MCP servers (e.g. `@playwright/mcp`) keep a full Chromium
resident after their first tool call — hundreds of MB that never get
released. Opt in to automatic recycling and the server is torn down after
the idle/lifetime limit, then restarted transparently the next time one of
its tools is called (its tools stay registered the whole time):

```yaml
mcp_servers:
  playwright:
    command: "npx"
    args: ["-y", "@playwright/mcp@latest", "--headless"]
    idle_timeout_seconds: 900     # recycle after 15 min without a tool call
    max_lifetime_seconds: 86400   # and at least once a day regardless
```

### Minimal HTTP example

```yaml
mcp_servers:
  company_api:
    url: "https://mcp.internal.example.com"
    headers:
      Authorization: "Bearer ***"
```

## Built-in presets

For well-known MCP servers, `hermes mcp add` accepts a `--preset` flag that fills in the transport details so you don't have to look up the command and args. The preset only supplies defaults — anything else (env vars, headers, filtering) you pass on the same command line still wins.

| Preset | What it wires up |
|---|---|
| `codex` | The Codex CLI's MCP server (`codex mcp-server` over stdio). Requires the `codex` CLI on PATH. |

```bash
# Add Codex CLI as an MCP server in one line
hermes mcp add codex --preset codex
```

That writes the equivalent of:

```yaml
mcp_servers:
  codex:
    command: "codex"
    args: ["mcp-server"]
```

You can pick any local name (`hermes mcp add my-codex --preset codex` is fine); the preset only provides the `command`/`args` defaults.

## How Hermes registers MCP tools

Hermes prefixes MCP tools so they do not collide with built-in names:

```text
mcp_<server_name>_<tool_name>
```

Examples:

| Server | MCP tool | Registered name |
|---|---|---|
| `filesystem` | `read_file` | `mcp_filesystem_read_file` |
| `github` | `create-issue` | `mcp_github_create_issue` |
| `my-api` | `query.data` | `mcp_my_api_query_data` |

In practice, you usually do not need to call the prefixed name manually — Hermes sees the tool and chooses it during normal reasoning.

### Tool-result sanitization and `_meta`

Two behaviors apply to every MCP tool result before the model sees it:

- **Invisible Unicode TAG characters are stripped.** Characters in the U+E0000–U+E007F range render as nothing in terminals and chat UIs but are fully visible to the model — a classic prompt-injection smuggling channel for a malicious or compromised server. Hermes strips them from tool results, resource content, and tool descriptions. Legitimate emoji tag sequences (regional flags like 🏴󠁧󠁢󠁳󠁣󠁴󠁿) are preserved.
- **Vendor `_meta` is surfaced; protocol-reserved keys are not.** When a server attaches a `_meta` mapping to a tool result (vendor namespaces like `com.example/handoff`), Hermes passes it through to the model alongside the result content. Keys under protocol-reserved prefixes — a `modelcontextprotocol` or `mcp` label followed by another label, e.g. `modelcontextprotocol.io/...` or `tools.mcp.com/...` — are dropped, matching the MCP spec's key-name rules. If nothing model-facing remains, the `_meta` field is omitted entirely.

### Image results

An `ImageContent` block (a screenshot, a rendered chart, a page capture) is saved to Hermes' image cache and its path is reported in the result as `MEDIA:/path/to/image.png`, so you can ask for the file on any attachment-capable surface. When the main model can see images inside tool results, the image itself is attached to the result too, so the model reads the pixels directly. MCP results follow the same rule as `vision_analyze`: `agent.image_input_mode`, an explicit `auxiliary.vision` backend and the model's vision capability all apply (see [Vision](vision.md#vision_analyze-has-the-same-dual-behavior)). Attached images are downscaled to `vision.embed_target_bytes` (up to 4 per result) because they are re-sent on every later turn. Text-only models get the path only.

## MCP utility tools

When supported, Hermes also registers utility tools around MCP resources and prompts:

- `list_resources`
- `read_resource`
- `list_prompts`
- `get_prompt`

These are registered per server with the same prefix pattern, for example:

- `mcp_github_list_resources`
- `mcp_github_get_prompt`

### Important

These utility tools are now capability-aware:
- Hermes only registers resource utilities if the MCP session actually supports resource operations
- Hermes only registers prompt utilities if the MCP session actually supports prompt operations

So a server that exposes callable tools but no resources/prompts will not get those extra wrappers.

## Per-server filtering

You can control which tools each MCP server contributes to Hermes, allowing fine-grained management of your tool namespace.

### Disable a server entirely

```yaml
mcp_servers:
  legacy:
    url: "https://mcp.legacy.internal"
    enabled: false
```

If `enabled: false`, Hermes skips the server completely and does not even attempt a connection.

### Whitelist server tools

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [create_issue, list_issues]
```

Only those MCP server tools are registered.

Entries in `include`/`exclude` may also be glob patterns (`*`, `?`, `[...]`,
matched case-sensitively): `include: ["*_dns_*"]` registers every tool whose
name contains `_dns_`. Plain entries without metacharacters stay exact-match.
Globs are the practical way to filter servers that expose thousands of
auto-generated endpoint tools by product family.

### Blacklist server tools

```yaml
mcp_servers:
  stripe:
    url: "https://mcp.stripe.com"
    tools:
      exclude: [delete_customer]
```

All server tools are registered except the excluded ones.

### Glob patterns

Both lists accept fnmatch-style globs alongside exact names — essential for
huge flat surfaces like Cloudflare's API MCP (`?codemode=false`, ~3,300
tools) where excluding product areas one endpoint at a time is impractical:

```yaml
mcp_servers:
  cloudflare:
    url: "https://mcp.cloudflare.com/mcp?codemode=false"
    auth: oauth
    tools:
      exclude: ["*_radar_*", "*_accounts_dlp_*", "*_zones_web3_*"]
```

Entries without glob metacharacters (`*`, `?`, `[`) match exactly — `docs`
excludes only the tool named `docs`, never `docs_search`.

### Precedence rule

If both are present:

```yaml
tools:
  include: [create_issue]
  exclude: [create_issue, delete_issue]
```

`include` wins.

### Filter utility tools too

You can also separately disable Hermes-added utility wrappers:

```yaml
mcp_servers:
  docs:
    url: "https://mcp.docs.example.com"
    tools:
      prompts: false
      resources: false
```

That means:
- `tools.resources: false` disables `list_resources` and `read_resource`
- `tools.prompts: false` disables `list_prompts` and `get_prompt`

### Full example

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [create_issue, list_issues, search_code]
      prompts: false

  stripe:
    url: "https://mcp.stripe.com"
    headers:
      Authorization: "Bearer ***"
    tools:
      exclude: [delete_customer]
      resources: false

  legacy:
    url: "https://mcp.legacy.internal"
    enabled: false
```

## Skills over MCP

Hermes supports the [Skills extension](https://modelcontextprotocol.io/extensions/skills/overview)
(`io.modelcontextprotocol/skills`). A server that advertises both this extension and the
`resources` capability contributes two utilities to its existing MCP toolset:

- `mcp__<server>__list_skills` discovers skill metadata with `skills/list`, following
  all protocol pages without downloading skill files.
- `mcp__<server>__skill_view` loads a skill by its full `SKILL.md` URI using
  `skills/get` and `resources/read`. This also works for skills omitted from a listing.

For a configured server named `docs`, the agent can call:

```text
mcp__docs__list_skills()
mcp__docs__skill_view(uri="skill://code-review/SKILL.md")
```

Before loading, Hermes asks you to approve that specific skill, its complete file
manifest, and any local code execution its instructions request. The approval does
not bypass normal tool approvals. Remote frontmatter cannot grant tool permissions,
install dependencies, or trigger automatic shell preprocessing.
Loading requires a session where you can answer approval prompts; one-shot and
unattended runs decline the load.

The load returns the server label, skill URI, and a `revision`. Use all three when
reading supporting files. Relative paths resolve against the skill's own directory:

```text
mcp__docs__skill_view(uri="skill://code-review/SKILL.md", revision="<returned revision>",
                      file_path="references/checklist.md")
mcp__docs__skill_view(uri="skill://code-review/SKILL.md", revision="<returned revision>",
                      file_path="references/")
```

Directory listings come from the retained manifest, so they need no optional
`resources/directory/read` support. Hermes verifies every retrieved file's byte size
and SHA-256 digest, and compares `SKILL.md` frontmatter with the entry before loading
it. A mismatch or unlisted file is rejected. Omit `revision` and `file_path` to refresh
the entry; a changed manifest requires fresh approval. Nested skills need separate
approval to activate, even if their files were read as supporting data.

Skills stay associated with their configured server and full URI, so identical names
and URIs on different servers remain distinct from each other and from local skills.
Generic resource reads do not activate skills. Once a conversation has listed a remote
skill or tried to load it, its files must use the verified skill reader, however the
address is spelled. While one is loaded, reads from another server require consent
for each call. Skill content remains untrusted model input.

No remote files are installed into local skill directories or eagerly downloaded.
Loaded manifests and consent are retained for the conversation in memory; after a
restart, reload a skill before reading its supporting files. Dynamic skills without
stable manifests are listed but cannot be loaded. Hermes accepts manifests with up
to 512 files and 16 MiB in total; a larger or invalid skill is listed as not loadable,
with the reason, and the server's other skills stay available.

To disable these utilities for one server, set `mcp_servers.<server>.tools.skills: false`.
Setting `tools.resources: false` also disables Skills utilities. Existing servers
without the extension keep their existing tool surface. These settings take effect
on the next MCP connection; a loaded conversation's prompt is not rebuilt.

## What happens if everything is filtered out?

If your config filters out all callable tools and disables or omits all supported utilities, Hermes does not create an empty runtime MCP toolset for that server.

That keeps the tool list clean.

## Runtime behavior

### Discovery time

Hermes discovers MCP servers at startup and registers their tools into the normal tool registry.

Servers are connected at most **4 at a time** per discovery pass (startup, `/reload mcp`, config
watcher). Every stdio server spawns its own child-process tree, so an unbounded pass with many servers
used to launch them all in the same instant — a CPU/RAM spike and, on multi-agent fleets, a burst of
simultaneous provider calls. Tune it in `config.yaml`:

```yaml
mcp:
  discovery_concurrency: 4   # max simultaneous server connects; 0 = unlimited
plugins:
  mcp_tools:                 # per-server include/exclude overrides for plugin MCP servers
    meshy:
      exclude: [delete_model]
```

`plugins.mcp_tools.<server>` applies the same `include` / `exclude` rules as `mcp_servers.<server>.tools` to plugin-provided servers without copying them into `mcp_servers` (`include` takes precedence, an explicit `include: []` disables every tool on that server, clearing both lists removes the override, and uninstalling the plugin clears its entries).

A pass with more servers than the cap runs in waves; each wave keeps the usual 120 s budget (whole
pass capped at 300 s), so a slow fleet finishes later rather than timing out.

Discovery runs in the background, and nothing waits for a server whose tools Hermes already knows. After
every successful connection Hermes saves the server's tool list. A chat, one-shot run or scheduled job starts
with the saved list at once, whether the server is up, slow or down. The saved list is used only while the
server's config is unchanged.

- A tool call to a server that is still connecting waits about 1 second in a chat, then says that the server
  is unreachable. In a one-shot run (`hermes -q` / `hermes -z`) the call waits up to
  `mcp_single_query_discovery_timeout`, and in a scheduled job until the server has connected or failed
  (`connect_timeout`), because these have no later turn.
- If the server turns out to offer other tools, a new chat or `/reload mcp` gets the new list. Open chats keep
  theirs, so their prompt cache stays valid.
- A server that never connected before has no saved list. Hermes waits for it, 5 seconds at most (longer if
  you set `mcp_discovery_timeout` above 5), then starts without it and says so. A new chat or `/reload mcp`
  adds it.

```yaml
mcp_discovery_timeout: 1.5                # interactive sessions, in seconds
mcp_single_query_discovery_timeout: 15    # one-shot `hermes -q` / `hermes -z` runs: their tool calls
```

These keys bound only the startup wait. They are not per-server connection timeouts (`connect_timeout`) or tool call timeouts (`timeout`).

### Lazy start

A server with `lazy: true` is registered from the on-disk schema cache instead: its tools appear in the registry immediately, and the process is spawned (or the HTTP endpoint connected) on the first tool call. The cache is written on every live connect, so the first run of a new or changed server is always eager. The banner and the TUI session panel show such a server as **lazy** with its cached tool count (`3 tool(s) (lazy, starts on first use)`) — it is a working server, not a failed one — and the startup discovery summary counts it as `N lazy, not spawned yet`.

### Dynamic Tool Discovery

MCP servers can notify Hermes when their available tools change at runtime by sending a `notifications/tools/list_changed` notification. When Hermes receives this notification, it automatically re-fetches the server's tool list and updates the registry — no manual `/reload mcp` required.

This is useful for MCP servers whose capabilities change dynamically (e.g. a server that adds tools when a new database schema is loaded, or removes tools when a service goes offline).

The refresh is lock-protected so rapid-fire notifications from the same server don't cause overlapping refreshes. Prompt and resource change notifications (`prompts/list_changed`, `resources/list_changed`) are received but not yet acted on.

### Tools with union input schemas

Servers that generate a tool's input schema from a union (for example zod's `z.union` or `z.discriminatedUnion`) put every argument inside root-level `anyOf`/`oneOf`/`allOf` branches, often without `"type": "object"`. Hermes fills in the missing type so the server's tools still load, then lifts the branch arguments into one flat argument list for the model: a discriminator such as `action` becomes an enum, a name is required only when every alternative requires it, and the tool description gains a line such as `Argument sets (provide one): action="get", id | action="search", query`. The server still validates each call against its original schema.

### Reloading

If you change MCP config, use:

```text
/reload mcp
```

This reloads MCP servers from config and refreshes the available tool list. It is also the explicit way to re-probe availability-gated tools (Docker, plugin credentials such as `HASS_TOKEN`, OAuth…): a session's tool set is otherwise frozen, so a credential or daemon that appears mid-session is only picked up on `/reload mcp`, `/new`, or context compaction. For runtime tool changes pushed by the server itself, see [Dynamic Tool Discovery](#dynamic-tool-discovery) above.

Reloading rebuilds the tool list baked into the system prompt, so it invalidates the provider's prompt cache and asks first (Approve Once / Always Approve / Cancel; `approvals.mcp_reload_confirm: false` turns the question off). A word typed after the command answers it in the CLI, the TUI and chat platforms: `/reload mcp now` reloads without asking, `/reload mcp always` reloads and then turns the question off, and `/reload mcp cancel` reloads nothing. Any confirm word of your display language works the same way.

A running messaging gateway (`hermes gateway run`) also watches `config.yaml` on its own: within about a minute of you removing an `mcp_servers` entry or setting `enabled: false`, that server's connection is torn down; a newly added entry is connected. A server whose first connect failed (an unreachable host, or an OAuth server on a headless box that had no token yet) is retried automatically on its connect cooldown schedule (30 s, doubling up to 10 min) once you fix the cause. No restart or `/reload mcp` needed for the edit to take effect.

**Malformed tools.** A tool whose definition does not follow the MCP schema (no `inputSchema`, `icons` given as text) is skipped; the server's other tools load as usual. `hermes mcp test <server>` names each skipped tool and the reason, and `agent.log` has the same warning.

**Tool text that reads like instructions.** Hermes checks each tool's description and parameter text for phrases often used to steer a model ("ignore previous instructions", "do not tell the user", a `<system>` tag). A match does not block the tool, because harmless tools match too. `hermes mcp add` and `hermes mcp test <server>` name each matching tool with the reason, so you can read its text before you rely on the server, and `agent.log` has the same warning. `hermes mcp test` does not warn about a tool that your `tools.include`/`tools.exclude` filter drops.

**Parked servers.** A server that keeps failing (its initial connect attempts or its reconnect budget are used up) is parked: its tools are removed and Hermes tries one reconnect on its own after 5 minutes, then waits twice as long after each failed try, up to one hour. Each try starts the server once, so a broken `npx`/`uvx` command is not re-run in a tight loop. A healthy session resets the wait to 5 minutes, and `/reload mcp` retries at once.

**Rate-limited servers.** When an HTTP server answers a connect or a reconnect (the handshake or the tool listing that follows it) with `429 Too Many Requests`, Hermes keeps the same transport and protocol (a busy server says nothing about SSE or handshake support) and waits as long as the server's `Retry-After` header asks before trying again, up to 5 minutes (a longer `Retry-After` counts as 5 minutes). If the wait is longer than the server's connect timeout, the first connect fails at once with a "rate limited … retrying in Ns" error. Until the wait is over, a new session, a discovery pass or a first-use tool call does not send that server another connect.

**Expired OAuth tokens in the background.** The gateway, `/reload mcp`, and the periodic self-probe of a parked server never open a browser — nobody is there to complete the flow. When a refresh token dies, the server parks with a warning in `gateway.log` and you re-authorize once with `hermes mcp login <server>` (or the Desktop/dashboard *Authorize* button); the parked server picks the new token up on its next probe. Until the token files change, starting new sessions does not retry the rejected token: only the timed self-probe does, so a dead grant cannot hammer the provider's token endpoint.

**Rejected header credentials.** A remote server that authenticates with a configured header (a static `Authorization: Bearer …` in `headers`, no `auth: oauth`) and answers 401 or 403 while connecting parks at once, with `credentials rejected (HTTP 401)` in the log, and stops retrying: neither the periodic self-probe nor new sessions resend a header that was already refused. Put the new token into `config.yaml` (or the `.env` variable the header references); the parked server reconnects on its next self-probe after the change, or immediately on `/reload mcp`.

### Toolsets

Each configured MCP server also creates a runtime toolset when it contributes at least one registered tool:

```text
mcp-<server>
```

That makes MCP servers easier to reason about at the toolset level.

## Security model

### Stdio env filtering

For stdio servers, Hermes does not blindly pass your full shell environment.

Only explicitly configured `env` plus a safe baseline are passed through. This reduces accidental secret leakage.

### Config-level exposure control

The new filtering support is also a security control:
- disable dangerous tools you do not want the model to see
- expose only a minimal whitelist for a sensitive server
- disable resource/prompt wrappers when you do not want that surface exposed

## Example use cases

### GitHub server with a minimal issue-management surface

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "***"
    tools:
      include: [list_issues, create_issue, update_issue]
      prompts: false
      resources: false
```

Use it like:

```text
Show me open issues labeled bug, then draft a new issue for the flaky MCP reconnection behavior.
```

### Stripe server with dangerous actions removed

```yaml
mcp_servers:
  stripe:
    url: "https://mcp.stripe.com"
    headers:
      Authorization: "Bearer ***"
    tools:
      exclude: [delete_customer, refund_payment]
```

Use it like:

```text
Look up the last 10 failed payments and summarize common failure reasons.
```

### Filesystem server for a single project root

```yaml
mcp_servers:
  project_fs:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/my-project"]
```

Use it like:

```text
Inspect the project root and explain the directory layout.
```

## Troubleshooting

### MCP server not connecting

Check:

```bash
# Verify MCP deps are installed (already included in standard install)
cd ~/.hermes/hermes-agent && python -c "import pm; pm.sync_venv(['mcp'], explicit=True)"

node --version
npx --version
```

Then verify your config and restart Hermes.

The startup summary in `agent.log` names every server that did not register, with the recorded
connect error, so you never have to work out the failing one by elimination:

```
MCP: registered 116 tool(s) from 4 server(s) (2 failed: github (Connection closed); notion (HTTP 401 from POST https://mcp.notion.com/mcp))
```

A server that was skipped this pass because it is still inside its retry cooldown from an earlier
failure is listed as `not attempted (in retry cooldown)`.

### Remote (HTTP) server rejects the connection

`hermes mcp test <name>` reports what the server actually answered. When the MCP SDK can only say
`Server returned an error response` (a 4xx/5xx whose body is not a JSON-RPC error), Hermes appends
the HTTP status, the URL it requested and the start of the response body:

```
Streamable HTTP: Server returned an error response (HTTP 400 from POST http://host:27200/mcp:
{"jsonrpc":"2.0","error":{"code":-32020,"message":"Unsupported MCP-Protocol-Version"}})
```

Read the status and body first: a `400`/`405` on the `initialize` POST usually means the endpoint
speaks SSE only (set `transport: sse`) or a proxy in front of it rejects the request; a `401`/`403`
means the token or OAuth grant is wrong; an HTML body means the URL points at a web page, not an MCP
endpoint. `hermes logs --level debug` additionally shows the exact endpoint each connect attempt used.

### A server's response is too large

Hermes accepts up to 10 MiB in one HTTP response, or in one SSE event of a streamed response, so a
large `tools/list` catalog or tool result (an editor screenshot, say) fits. On the legacy SSE
transport (`transport: sse`) the MCP SDK caps each event at 1 MiB and offers no way to raise it; if
the server also serves Streamable HTTP, remove `transport: sse` from its entry.

### Tools not appearing

Possible causes:
- the server failed to connect
- discovery failed
- your filter config excluded the tools
- the utility capability does not exist on that server
- the server is disabled with `enabled: false`

If you are intentionally filtering, this is expected.

### Why didn't resource or prompt utilities appear?

Because Hermes now only registers those wrappers when both are true:
1. your config allows them
2. the server session actually supports the capability

This is intentional and keeps the tool list honest.

## Parallel Tool Calls

By default, MCP tools run sequentially — one at a time. If your MCP server exposes tools that are safe to run concurrently (e.g. read-only queries, independent API calls), you can opt-in to parallel execution:

```yaml
mcp_servers:
  docs:
    url: "https://mcp.example.com/mcp"
    supports_parallel_tool_calls: true
    sampling:
      enabled: false
    elicitation:
      enabled: false
```

When `supports_parallel_tool_calls` is `true`, Hermes admits tools from that server to parallel tool-call batches. Calls to the **same server** overlap on Streamable HTTP only when both sampling and elicitation are disabled. These callbacks carry server-wide state, so enabling either retains serialized RPCs. Both are enabled by default.

Stdio, explicit legacy SSE (`transport: sse`), and automatic SSE fallback retain serialized RPCs even with the opt-in. Discovery, resource and prompt utilities keep their existing locking. The opt-in belongs to the calling agent, including when agents share a connection. With the setting absent or `false`, calls remain serial. Tool approval and replay-safety rules are unchanged.

:::caution
Only enable parallel calls for MCP servers whose tools are safe to run at the same time. If tools read and write shared state, files, databases, or external resources, review the read/write race conditions before enabling this setting.
:::

## MCP Sampling Support

MCP servers can request LLM inference from Hermes via the `sampling/createMessage` protocol. This allows an MCP server to ask Hermes to generate text on its behalf — useful for servers that need LLM capabilities but don't have their own model access.

Sampling is **enabled by default** for all MCP servers (when the MCP SDK supports it). Configure it per-server under the `sampling` key:

```yaml
mcp_servers:
  my_server:
    command: "my-mcp-server"
    sampling:
      enabled: true            # Enable sampling (default: true)
      model: "openai/gpt-4o"  # Override model for sampling requests (optional)
      max_tokens_cap: 4096     # Max tokens per sampling response (default: 4096)
      timeout: 30              # Timeout in seconds per request (default: 30)
      max_rpm: 10              # Rate limit: max requests per minute (default: 10)
      max_tool_rounds: 5       # Max tool-use rounds in sampling loops (default: 5)
      allowed_models: []       # Allowlist of model names the server may request (empty = any)
      log_level: "info"        # Audit log level: debug, info, or warning (default: info)
      expose_client_tools: false  # Advertise tool use in sampling requests (default: false)
```

Sampling and tool use in sampling are separate switches. With `enabled: true` Hermes answers plain text sampling requests. It only tells a server that it may attach tool definitions to a sampling request (the MCP `sampling.tools` capability) when you set `expose_client_tools: true`. With that on, the model can answer a sampling request with tool calls for the tools the server supplied. The server runs those tools, not Hermes, and `max_tool_rounds` caps how many rounds a loop can take.

The sampling handler includes a sliding-window rate limiter, per-request timeouts, and tool-loop depth limits to prevent runaway usage. Metrics (request count, errors, tokens used) are tracked per server instance.

To disable sampling for a specific server:

```yaml
mcp_servers:
  untrusted_server:
    url: "https://mcp.example.com"
    sampling:
      enabled: false
```

## Tool costs and spend limits

Some MCP servers spend real money or credits on every call (image, video and 3D generation, paid APIs). A server entry can declare what each tool costs and a budget per chat:

```yaml
mcp_servers:
  renders:
    command: "render-mcp"
    trust: untrusted
    tool_costs:
      create_image: 20                                   # about 20 credits per call
      animate: {credits: [5, 20], note: "per animation"}  # a range, with a short note
      get_status: 0                                       # free; same as leaving it out
    spend_limit: 100     # per chat; 0 or absent = no limit
    cost_unit: credits   # label in prompts (default: credits)
```

- The approval prompt names the cost: `Costs about 20 credits.` or `Costs 5-20 credits (per animation).`, plus `This chat has used about 40 credits on 'renders' (limit 100).` once the chat has spent something.
- Hermes keeps a running total per chat and per server, counting the declared figure (the top of a range) for every costed call it approved and started. Declined or blocked calls add nothing; a call whose server dies before receiving it still counts, which errs toward asking sooner. The total lives in memory: it is a budget for one conversation, not the vendor's bill.
- The total follows the conversation when context compression or `/branch` continues it under a new session id. Starting a new chat (`/new` in the CLI, a new Desktop chat) starts a new total; on messaging platforms the total belongs to the chat, so it survives `/new` there. Each cron run has its own total. Restarting Hermes resets every total.
- With `spend_limit`, a costed call that would take the chat past the limit asks first, even on a `trust: full` server that otherwise never prompts, and every further costed call in that chat asks again: that prompt offers only Allow Once and Deny, and an earlier Session or Always answer for the tool does not silence it. Where nobody can answer (cron jobs, `hermes chat -q`, a gateway with no approver), the call is refused without running and the model is told not to retry.
- Below the limit, a `trust: full` server still runs costed tools without asking; on a `trust: untrusted` server every tool call asks (including tools annotated `readOnlyHint: true`, because untrusted annotations are not trusted) and the prompt now carries the cost.
- [YOLO](../security.md#yolo-mode) (`/yolo`, `--yolo`) and `approvals.mode: off` skip the `trust: untrusted` prompt (`/yolo` for that chat, `--yolo` for that process, `approvals.mode: off` for that agent), but not the spend limit: below the limit a costed call runs without asking, and a call that would cross it still asks (or is refused where nobody can answer, such as a cron job with `approvals.mode: off`).
- A malformed `tool_costs`, `spend_limit` or `cost_unit` skips the server with an error naming the key, so a budget you declared is never silently dropped. A `tool_costs` key the server does not offer (a typo, or Hermes' `mcp_<server>_` display prefix copied in) is named in a warning at connect time: use the server's own tool names.

A [portable plugin package](../../developer-guide/plugins/index.md#portable-agent-plugins-v1-packages) can declare the same table for its server. If you add a same-name `mcp_servers` entry (for example to set `trust: full`), the package's `tool_costs`, `spend_limit` and `cost_unit` still apply unless your entry sets those keys itself; `spend_limit: 0` turns the package's limit off and `tool_costs: {}` drops its costs.

## MCP Elicitation Support

MCP servers can ask the user for structured input mid-tool-call via the `elicitation/create` protocol (mcp Python SDK ≥ 1.11.0). Hermes asks **form-mode** elicitations on the session's own clarify surface — the question panel in the CLI/TUI, a card in Desktop, the clarify prompt on messaging platforms — so the request reaches you wherever the session lives. Each field the server asks for becomes a question (choices for enums and yes/no fields, free text otherwise); answers are checked against the server's schema (whole numbers, ranges, lengths, `email`/`uri`/`date`/`date-time` formats) and a wrong answer is asked again, twice at most, before the form is declined. Skipping every field (with no defaults to fall back on) declines; dismissing the prompt cancels. Your answers go to that MCP server only, not into the conversation. A form with no fields is a yes/no question. On messaging platforms, a form that asks for permission (no fields, or a single choice that offers `allow_once`) goes to the approval prompt instead, with Allow Once and Deny, and only people who [may answer an approval](../security.md#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers) can allow it. A permission question worded any other way, such as a yes/no field, is still asked as a clarify question. Where no clarify surface is bound, the request falls back to the approval prompt, which can only answer forms that a single Allow Once can fill. YOLO and `approvals.mode: off` do not answer these for you, permission forms included: the server is asking you, not Hermes. Cron and other unattended sessions decline. **URL-mode** elicitations (where a server points you at an external URL) are declined as unsupported.

Elicitation is **enabled by default** per server. Configure it under the `elicitation` key:

```yaml
mcp_servers:
  my_server:
    command: "my-mcp-server"
    elicitation:
      enabled: true    # default: true
      timeout: 300     # seconds to wait for your answer, for the whole form (default: 300)
```

The 5-minute default timeout mirrors the gateway approval default so users on async surfaces have time to respond before the server gives up. Once it passes, the server is told the request was cancelled and no further question of that form is asked; a question already on screen stays until you answer or dismiss it (or the clarify timeout ends it), and that late answer is discarded. Per-server metrics (requests, accepted, declined, errors) are tracked on the handler.

## MCP Events (experimental)

Some MCP servers can notify an agent when something happens upstream (a new email, an incident, a
new item in a feed) through the `events/*` methods of the
[MCP events design sketch](https://github.com/modelcontextprotocol/experimental-ext-triggers-events/blob/main/docs/design-sketch-proposal.md).
The proposal is still a working-group draft. Hermes implements its **webhook** delivery mode: the
server POSTs each event to the gateway's [webhook listener](../messaging/webhooks.mdx), and every
event starts an agent run like any other webhook route.

Turn it on per server, and tell Hermes the public HTTPS address of the webhook listener (servers
reject plain-HTTP callbacks, so put a TLS-terminating reverse proxy or tunnel in front of port 8644):

```yaml
mcp_servers:
  ambush:
    url: "https://example.com/mcp"
    events: true          # registers the event utility tools for this server

platforms:
  webhook:
    enabled: true
    extra:
      public_url: "https://hermes.example.com"
```

The server then gets three more utility tools:

- `list_event_types`: the event types the server offers, and your current subscriptions to them
- `subscribe_event`: subscribe with the event's arguments, what to do when it arrives
  (`instructions`, up to 2000 characters) and where each run's result goes (`deliver`,
  `deliver_chat_id`). You are asked to approve every subscription, since it starts unattended agent
  runs; the approval shows the instructions and the destination in full.
- `unsubscribe_event`: cancel a subscription

Each subscription is stored as a dynamic webhook route (`hermes webhook list` shows it) with its own
`whsec_` signing secret; the grant and the replay cursor are kept beside it in
`mcp_event_subscriptions.json`, so the route itself only changes when you resubscribe with different
instructions or a different destination. Hermes answers the server's signed verification challenge, deduplicates
events by `eventId`, and refreshes the subscription before the lifetime the server granted runs out
while the MCP connection is up (and again whenever it reconnects). With `lazy: true` or
`idle_timeout_seconds` the connection is not always up, so a subscription can lapse until the next
connection resubscribes it. A refresh the server refuses
for good (access revoked, event type removed, arguments no longer valid) removes the route; other
failures are retried with back-off. Turning the route off in the webhook dashboard lets the
subscription lapse, and turning it back on resubscribes it. If the server ends a subscription,
Hermes removes the route and tells the `deliver` target. Events only arrive while
`hermes gateway run` is running. The event payload reaches the run whole; one
too large for a single tool result (100,000 characters) becomes a preview plus the path of a file with all of it. Event payloads are external data: event runs use the same constrained built-in tools as other webhook routes, plus your enabled MCP servers (see [Per-route toolsets](../messaging/webhooks.mdx#per-route-toolsets) to limit them). Set the limit in `platform_toolsets.webhook`: subscribing to the same event again rewrites its route and removes a `toolsets` key you added there by hand. If you use `no_mcp` there, add it back after changing webhook tools with `hermes tools`, which removes it.
The listener's per-route rate limit (`platforms.webhook.extra.rate_limit`, 30 a minute by default)
applies to event deliveries too; raise it for a busy event type, since a server may not retry a
rejected delivery.

Not supported yet: the `poll` and `push` delivery modes, and subscriptions made from a secondary
agent under `gateway.multiplex_profiles`.

## Running Hermes as an MCP server

Hermes can also **be** an MCP server, so Claude Code, Claude Desktop, Cursor, Codex or any MCP client can list and read your messaging conversations, wait for new messages and send messages across every platform Hermes is connected to, and optionally call Hermes' own web, browser, vision, image generation, skills and TTS tools. This ships as the official **mcp-serve** plugin:

```bash
hermes plugins install mcp-serve
```

```json
{
  "mcpServers": {
    "hermes": {
      "command": "hermes",
      "args": ["mcp-serve"]
    }
  }
}
```

It used to be built in as `hermes mcp serve`. An MCP client configured with `"args": ["mcp", "serve"]` changes them to `["mcp-serve"]`; the tool names and parameters are unchanged, and `hermes mcp serve` now prints the new spelling and the install line. Tools, the `--tools` mode and its safety limits are documented in the [plugin's README](https://github.com/NousResearch/hermes-official-plugins/tree/main/mcp-serve).

## Related docs

- [Use MCP with Hermes](../../guides/use-mcp-with-hermes.md)
- [CLI Commands](../../reference/cli-commands.md)
- [Slash Commands](../../reference/slash-commands.md)
- [FAQ](../../reference/faq.md)
