---
title: "Webapp Authentication"
description: "Configure remote sign-in for the Hermes gateway Webapp and remote Desktop connections — Nous Portal OAuth, username/password, deployment session tokens, and self-hosted OIDC"
---

# Webapp Authentication

When the Hermes gateway serves the [Webapp](../desktop.md#use-the-desktop-workspace-from-a-browser) on loopback (`127.0.0.1`, `::1`, or `localhost`) with no `webapp.public_url`, `hermes webapp` opens it with a private one-use link — no sign-in gate is needed.

The moment you make the Webapp reachable beyond loopback — by setting `webapp.host` to `0.0.0.0`, `::`, or a LAN/Tailscale IP, or by setting `webapp.public_url` for a reverse proxy or tunnel — the gateway engages its **sign-in gate**. Every browser request and WebSocket connection must authenticate against a configured sign-in provider, or the gateway refuses to start the Webapp listener.

Four bundled sign-in providers ship out of the box:

- **[Nous Research (OAuth)](#nous-research)** — recommended for internet-facing hosts, tunnels, and remote Hermes Desktop connections. Every sign-in is verified against your Nous account.
- **[Username and password](#username-password)** — quickest option for a trusted LAN or VPN (no external identity provider). **Not suitable for direct public-internet exposure.**
- **[Self-hosted OIDC](#self-hosted-oidc)** — bring your own OpenID Connect identity provider (Keycloak, Authentik, Zitadel, Authelia, Auth0, Okta, Google, etc.). Suitable for public-internet exposure when fronted by a conformant OIDC server.
- **[Deployment session token](#deployment-session-token)** — for secret-managed, token-only deployments (Nix/agenix, headless remote Desktop connections) using `HERMES_DASHBOARD_SESSION_TOKEN`.

## Quickstarts

### LAN / Tailscale (`0.0.0.0`) with Nous Portal

```bash
hermes auth add nous            # if not already logged into Nous Portal
hermes webapp register --lan
hermes webapp --host 0.0.0.0
```

Running `hermes webapp register` without a target flag also auto-detects the callback URL from `webapp.public_url`, else a specific `webapp.host`, else this machine's LAN IPv4 address and `webapp.port` (default `9120`).

:::caution[What plain HTTP on another host loses]
Browsers disable secure-context APIs on plain `http://` origins other than `localhost` / `127.0.0.1`: the Agent Screen viewer, microphone (dictation, live voice, remote wake word), clipboard reads (terminal paste, pasting images), and system notifications will not work over `http://<lan-ip>:9120`. To keep all features, serve the Webapp over HTTPS using a reverse proxy or tunnel (`webapp.public_url`) or reach `127.0.0.1` over an SSH tunnel.
:::

### Behind an HTTPS reverse proxy or tunnel with Nous Portal

Works with Cloudflare Tunnel, Caddy, nginx, Traefik, or Tailscale Serve:

```bash
hermes webapp register --public-url https://hermes.example.com
hermes webapp --host 0.0.0.0    # or omit --host (keeps 127.0.0.1) if the proxy runs on the same machine
```

If the reverse proxy or tunnel connects from **another container or host** (not loopback), also list its IP or dedicated proxy subnet in `~/.hermes/config.yaml` so `X-Forwarded-Proto: https` and `X-Forwarded-For` are trusted:

```yaml
dashboard:
  trusted_proxies:
    - "172.20.0.5"        # exact proxy IP, or a bounded CIDR such as "172.20.0.0/24"
```

See [Public URL and trusted proxies](#public-url-and-trusted-proxies) and [Docker → Behind a tunnel or reverse proxy](../docker.md#webapp-behind-a-proxy) for details.

### Trusted LAN / VPN with Username and Password

```bash
hermes webapp password --username admin
hermes webapp --host 0.0.0.0
```

Use username/password only on a trusted LAN or behind a VPN such as Tailscale — never expose a password-only Webapp directly to the public internet.

### Self-Hosted OIDC (Keycloak, Authentik, Okta, etc.)

1. Register a **public PKCE (S256)** OIDC client in your identity provider with redirect URI `https://hermes.example.com/auth/callback` (or `http://localhost:9120/auth/callback` for local testing).
2. Configure the issuer, client ID, and Webapp public URL in `~/.hermes/config.yaml`:

```yaml
webapp:
  enabled: true
  host: 0.0.0.0
  port: 9120
  public_url: "https://hermes.example.com"

dashboard:
  oauth:
    provider: self-hosted
    self_hosted:
      issuer: "https://auth.example.com/application/o/hermes/"
      client_id: "hermes-webapp"
```

3. Restart the gateway and open the Webapp:

```bash
hermes webapp --host 0.0.0.0
```

See the full [Keycloak worked example](#worked-example-keycloak) below.

## One owner per Hermes [#one-owner-per-hermes]

Hermes is a personal agent with one owner. Sign-in only decides whether a browser or remote app may open the Webapp; it never creates a second identity. **Everyone who signs in acts as you**: they see and resume the same chats, share the same memory, drive the same agent with the same tools, and get the same terminal on this machine. There are no per-user chat lists, memories, or permissions inside one profile, and none are planned.

To give several people Hermes, give each person their own:

- **[Agent](../profiles.md)**, for people who trust each other on one host: `hermes profile create <name>` gives that person their own config, chats, memory, and skills. Agents multiplexed on the default gateway share its Webapp and sign-in, and anyone signed in can switch between them. To give an agent its own Webapp port and sign-in, mark it `gateway.standalone: true` so it runs its own gateway and configure its own `webapp:` and sign-in settings. Even then, an agent is separate, not a sandbox: agents under one OS user can read each other's files through the terminal and file tools.
- **Instance**, when people must not reach each other's data: a separate OS user, container, VM, or machine running its own Hermes with its own sign-in. This is the boundary [SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md) §2.2 names for keeping people's data apart.

Which sign-in providers can admit more than one account:

| Provider | Accounts it admits |
|----------|--------------------|
| Username/password (`basic`) | One: the configured username |
| Nous Portal (`nous`) | One: the Nous account that registered this Webapp |
| Deployment session token (`session-token`) | One provisioned token |
| Self-hosted OIDC (`self-hosted`) | **Every account your IdP lets into the app**; Hermes cannot tell how many |
| Third-party provider plugin | Unknown, unless the plugin sets `single_account = True` |

When the sign-in gate engages with a provider that can admit more than one account, the gateway logs a warning once at startup, `hermes doctor` shows it under **Dashboard Sign-in**, and Desktop's **Web Access** pane shows it while the Webapp is served. The warning stays even when your IdP app is limited to one account, because Hermes cannot see that setting. Restrict the app to yourself in the IdP, or give each person their own profile or instance.

## When the sign-in gate engages

| Configuration | Sign-in gate | How you open it |
|---------------|--------------|-----------------|
| `webapp.host: 127.0.0.1` / `::1` / `localhost` and no `webapp.public_url` | **OFF** | `hermes webapp` opens a private one-use link |
| `webapp.host: 0.0.0.0`, `::`, or a LAN/Tailscale IP | **ON** | Open the Webapp URL and sign in with a configured provider |
| `webapp.public_url` set to a non-loopback origin (even with `webapp.host: 127.0.0.1`) | **ON** | Open `webapp.public_url` through your proxy/tunnel and sign in |

There is **no `--insecure` or unauthenticated public-bind mode**. Any non-loopback bind or non-loopback `webapp.public_url` always requires at least one configured sign-in provider. If you want auth-free access from another machine, keep `webapp.host: 127.0.0.1` with no `webapp.public_url` and connect over an SSH tunnel.

### Fail-closed semantics

If the sign-in gate would engage but **no** `DashboardAuthProvider` is configured, Hermes **fails closed** — it never serves an unauthenticated remote Webapp:

- When the gateway's Webapp listener is refused, the gateway still runs and serves local native clients (CLI, TUI, local Desktop) on loopback, while keeping the Webapp off. Run `hermes webapp --status` to see the exact reason and fix it, then restart the gateway (`hermes gateway restart`).
- The gateway reads sign-in provider settings from **its own** environment, `~/.hermes/.env`, `~/.hermes/config.yaml`, and `<gateway_home>/webapp/sign-in-registration.json`. Credentials given only to a separate process do not reach the gateway.
- When a sign-in refusal stops a gated listener from starting at all, Hermes prints the exact reason on stderr and exits with:
  - **`78` (`EX_CONFIG`)** when configuration decided the refusal (missing provider settings). Generated systemd units (`RestartPreventExitStatus=78`) and launchd services stop restarting until you fix the config and run `hermes gateway start`.
  - **`1`** when a restart may register a provider (a non-bundled plugin that could register a provider failed to load, or plugin loading had not finished). Generated units retry automatically.

## Nous Research [#nous-research]

The bundled `plugins/dashboard_auth/nous` plugin is **always installed** and auto-loaded. Because every sign-in is verified against Nous Portal and tied to your Nous account, **the Nous provider is the recommended option for exposing the Webapp over the public internet or a tunnel.**

### Registering the Webapp (`hermes webapp register`)

Run `hermes webapp register` on the host where the gateway runs (make sure you are logged into Nous Portal first with `hermes auth add nous` or `hermes setup --portal`). It creates or updates the Webapp's own OAuth client with Nous Portal and stores the registration in `<gateway_home>/webapp/sign-in-registration.json` — it never touches `HERMES_DASHBOARD_OAUTH_CLIENT_ID` in `.env`.

| Flag | Description |
|------|-------------|
| `--lan` | Register for LAN / Tailscale access (`http://<ip>:<port>/auth/callback`). Sets `webapp.enabled: true` and `webapp.host: 0.0.0.0` (preserving an existing specific IP), and clears `webapp.public_url`. |
| `--public-url URL` | Register `<public_url>/auth/callback` for a reverse proxy or tunnel. Sets `webapp.enabled: true` and `webapp.public_url`. |
| `--redirect-uri URI` | Register an explicit `http(s)://.../auth/callback` callback URL. Also sets `webapp.public_url` for non-loopback `https://` callbacks. |
| `--name NAME` | Optional human-readable label in Nous Portal. |
| `--portal-url URL` | Optional Nous Portal base URL override. |
| *(no target flag)* | Auto-detects the callback from `webapp.public_url`, else a specific `webapp.host`, else this machine's LAN IPv4 address + `webapp.port`. |

Examples:

```bash
# Register for LAN / Tailscale access
hermes webapp register --lan
hermes webapp --host 0.0.0.0

# Register behind an HTTPS reverse proxy or Cloudflare Tunnel
hermes webapp register --public-url https://hermes.example.com
hermes webapp --host 0.0.0.0

# Auto-detect from existing webapp.public_url / webapp.host / LAN IP
hermes webapp register
```

Native Hermes Desktop's **Settings → Web Access** writes the same `<gateway_home>/webapp/sign-in-registration.json` file, so registrations created from the CLI and from Desktop stay in sync.

### Managing registrations in Nous Portal

Open [`/local-dashboards`](https://portal.nousresearch.com/local-dashboards) in Nous Portal to view, rename, or revoke registered Webapp OAuth clients from your browser. You can also create a client ID (`agent:{instance_id}`) there manually for hosted or container deployments.

### Config and environment surface (hosted / container deploys)

For hosted, container, Fly, Docker, or Nix provisioning — where you inject credentials declaratively instead of running `hermes webapp register` — the `nous` plugin also reads `dashboard.oauth` in `config.yaml` and the `HERMES_DASHBOARD_OAUTH_CLIENT_ID` environment variable (env wins when non-empty; empty env values are treated as unset):

```yaml
dashboard:
  oauth:
    client_id: "agent:01HXYZ..."         # optional when registered via `hermes webapp register`
    portal_url: ""                       # blank -> default production Portal
    token_leeway: 60                     # optional; seconds of JWT clock-skew tolerance
```

| Env var | Overrides | Format |
|---------|-----------|--------|
| `HERMES_DASHBOARD_OAUTH_CLIENT_ID` | `dashboard.oauth.client_id` | `agent:{instance_id}` |
| `HERMES_DASHBOARD_PORTAL_URL` | `dashboard.oauth.portal_url` | Portal base URL (optional; defaults to production Portal) |

`dashboard.oauth.token_leeway` (`config.yaml` only) sets the clock-skew tolerance in seconds applied to the Portal access token's `exp`/`nbf`/`iat` claims during JWT verification (default `60` per RFC 7519 §4.1.4–4.1.6; `0` enforces strict verification; invalid values fail closed to `0`).

## Username and password [#username-password]

For a self-hosted homelab or VPN setup without an external identity provider, the bundled `plugins/dashboard_auth/basic` plugin registers a `DashboardAuthProvider` named `basic` that authenticates with a **username and password**.

Sessions are HMAC-signed tokens minted by the server itself (no database, no external IdP). Password hashing uses stdlib `scrypt`. The signing key is bound to the configured username and password, so changing either immediately ends every existing session. Logging out revokes that session (and its renewals) via `dashboard_auth/basic-revoked-sessions.json` in the Hermes home.

:::warning[Use on trusted networks only — not the public internet]
Username/password protects a single shared credential with no external identity provider, MFA, or per-user accounts. Use it only on a **trusted LAN** or behind a **VPN** (such as Tailscale). For any internet-facing Webapp, use [Nous Research](#nous-research) or [Self-hosted OIDC](#self-hosted-oidc) instead.
:::

### Setting the password (`hermes webapp password`)

```bash
# Interactive prompt (asks twice, never echoes the password)
hermes webapp password --username admin

# Non-interactive (scripts, containers, secret mounts)
hermes webapp password --username admin --password-stdin < /run/secrets/webapp_password
```

`hermes webapp password` writes `username`, an scrypt `password_hash` (never plaintext), and a signing `secret` (if missing) under `dashboard.basic_auth` in `config.yaml`, and re-enables the bundled `basic` plugin if `plugins.disabled` lists it. Restart the gateway afterward (`hermes gateway restart`) — the gateway reads credentials at startup, and starting with a new password invalidates all earlier sign-ins.

- `--username USERNAME` — username to sign in with (default: existing configured username, else `admin`). Spaces are refused.
- `--password-stdin` — read the password from the first line of stdin (must be a pipe or file, not a terminal; UTF-8, max 1024 bytes, non-empty).
- Add `-p <profile>` to configure a standalone agent's own gateway; agents multiplexed on the default gateway use the default home's sign-in (`hermes -p default webapp password`).

See [CLI Reference → `hermes webapp password`](../../reference/cli-commands.md#hermes-webapp-password) for exit codes and `.env` override behavior.

### Configuration and environment overrides

Like other providers, `basic` reads `config.yaml` (canonical) with non-empty environment variables taking precedence. It activates only when `username` plus either `password_hash` (preferred) or `password` are set.

```yaml
dashboard:
  basic_auth:
    username: admin
    # Preferred — no plaintext at rest. Prefer `hermes webapp password`, or compute with:
    #   python -c "from plugins.dashboard_auth.basic import hash_password; print(hash_password('PW'))"
    password_hash: "scrypt$16384$8$1$...$..."
    # Or plaintext (hashed in-memory at load; less safe at rest):
    # password: "s3cret"
    secret: "<32+ random bytes, base64 or hex>"  # token-signing key
    session_ttl_seconds: 43200                    # optional; access-token lifetime (default 12h)
```

| Env var | Overrides | Notes |
|---------|-----------|-------|
| `HERMES_DASHBOARD_BASIC_AUTH_USERNAME` | `dashboard.basic_auth.username` | Required to activate |
| `HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH` | `dashboard.basic_auth.password_hash` | Preferred (no plaintext at rest) |
| `HERMES_DASHBOARD_BASIC_AUTH_PASSWORD` | `dashboard.basic_auth.password` | Plaintext; **wins over a config `password_hash`** for env rotation |
| `HERMES_DASHBOARD_BASIC_AUTH_SECRET` | `dashboard.basic_auth.secret` | Token-signing key (32+ random bytes) |
| `HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS` | `dashboard.basic_auth.session_ttl_seconds` | Access-token lifetime in seconds |

:::caution[Set an explicit `secret` for stable sessions]
When `secret` is empty, a random per-process key is generated, so **every session is logged out on restart**. `hermes webapp password` generates and saves a persistent `secret` automatically; if configuring via env vars in Docker or systemd, set `HERMES_DASHBOARD_BASIC_AUTH_SECRET` to a real random value (e.g. `openssl rand -base64 32`) — never a literal unexpanded shell string.
:::

The `/auth/password-login` endpoint is rate-limited per client IP (default 10 attempts/minute → HTTP `429`) and returns a single generic `401 Invalid credentials` for both unknown users and wrong passwords, preventing username enumeration.

### Writing your own password provider

Any plugin can register a custom password provider (for LDAP bind, a credentials database, etc.): set `supports_password = True` on a `DashboardAuthProvider` subclass and implement `complete_password_login(*, username, password) -> Session` (raising `InvalidCredentialsError` on rejection or `ProviderError` when the backing store is unreachable). The OAuth `start_login` / `complete_login` methods can raise `NotImplementedError`. The framework handles the login form, cookies, refresh, and audit logging.

## Authenticator code (TOTP) [#authenticator-code-totp]

The bundled `plugins/dashboard_auth/totp` plugin registers a `totp` provider that signs in with a **6-digit authenticator code** (RFC 6238) — no OAuth IdP, no username, no external service. The seed is a base32 string that any authenticator app (1Password, Google Authenticator, Authy, ...) enrols from an `otpauth://` URI or a manual key. A code is accepted within a ±1 step window for clock skew, and a time step that was accepted once is never accepted again, so a code cannot be replayed.

:::warning[Use on trusted networks only — not the public internet]
TOTP sign-in is one shared secret with no per-user accounts. Use it on a **trusted LAN** or behind a **VPN** (such as Tailscale). For any internet-facing Webapp, use [Nous Research](#nous-research) or [Self-hosted OIDC](#self-hosted-oidc) instead.
:::

### Setting it up (`hermes webapp totp`)

```bash
hermes webapp totp               # generates the seed, prints the provisioning URI and manual key
hermes webapp totp --show        # reprint the provisioning URI for the current seed
hermes webapp totp --force       # rotate the seed (every enrolled authenticator must add it again)
hermes webapp totp --disable     # remove dashboard.totp again
```

`hermes webapp totp` writes `secret`, a `signing_secret`, `idle_timeout_seconds` and the authenticator-app labels under `dashboard.totp` in `config.yaml`. Restart the gateway afterwards (`hermes gateway restart`). The login page then asks only for the current code, in a single field that submits itself once the sixth digit is typed. Username/password sign-in stays available while `dashboard.basic_auth` is also configured — remove that section for a code-only login page.

### Sliding idle timeout and remembered devices

A session does not last forever: after `idle_timeout_seconds` (default 1800) without real user interaction it must sign in again, even if the tab stays open. Real interaction is a pointer, keyboard, wheel or touch event — the dashboard and the Webapp attach `X-Hermes-User-Active` to API requests made within a minute of one, and only a request carrying the header moves the deadline. Background polling never carries it, so an idle browser times out even though its polls keep flowing. The timeout is enforced server-side and its activity record is persisted, so it survives a restart.

A browser that signs in repeatedly is remembered longer. Each sign-in is attributed to the browser through the random `hermes_device` cookie the login route sets (it authenticates nothing by itself — a code is still required), and a device earns a trust tier by signing in often enough. The default ladder is 2 sign-ins within a day → 3 days, 3 within 5 days → a week, 5 within a month → 3 months, each counted from the latest sign-in. A remembered session neither goes idle before its deadline nor outlives its refresh token: the refresh cookie lasts as long as the trust window.

### Configuration and environment overrides

```yaml
dashboard:
  totp:
    secret: "<base32 seed, as printed by hermes webapp totp>"   # set → provider active
    signing_secret: "<16+ random bytes, base64 or hex>"         # signs the session tokens
    idle_timeout_seconds: 1800                                  # optional (default 1800)
    issuer: Hermes                    # authenticator-app label
    account: dashboard
    trust_enabled: true               # false turns remembered devices off
    trust_tiers: [[2, 86400, 259200], [3, 432000, 604800], [5, 2592000, 7776000]]
```

| Env var | Overrides | Notes |
|---------|-----------|-------|
| `HERMES_DASHBOARD_TOTP_SECRET` | `dashboard.totp.secret` | The base32 seed; activates the provider |
| `HERMES_DASHBOARD_TOTP_SIGNING_SECRET` | `dashboard.totp.signing_secret` | Token-signing key (16+ bytes); random per-process when unset |

Only those two secrets may come from the environment; the idle timeout and the trust ladder are config-only.

:::caution[Set a `signing_secret` for stable sessions]
When `signing_secret` is empty a random per-process key signs the tokens, so **every session is logged out on restart**. `hermes webapp totp` generates and saves one automatically.
:::

`/auth/password-login` is rate-limited per client IP like every provider, and a wrong code answers the same generic `401 Invalid credentials`.

## Deployment session token [#deployment-session-token]

The bundled `plugins/dashboard_auth/session_token` plugin makes `HERMES_DASHBOARD_SESSION_TOKEN` a first-class gated-mode credential for secret-managed, token-only deployments (such as Nix/agenix provisioning `HERMES_DASHBOARD_SESSION_TOKEN=file:<path>` and Hermes Desktop remote connections configured with **Session token** auth).

When `HERMES_DASHBOARD_SESSION_TOKEN` is provisioned, the provider registers automatically and constant-time-compares presented credentials on both REST (`X-Hermes-Session-Token` or `Authorization: Bearer`, with Bearer winning if both are sent; only this provider accepts `X-Hermes-Session-Token`) and WebSockets (`/api/ws?token=`). There is **no browser login flow**: `/login` displays a note explaining the token channel instead of sign-in buttons, and the provider is excluded from auto-SSO redirects.

:::warning[Treat the token like a password]
The provisioned token grants full access to whoever holds it. Provision it from a secret manager (never a Nix store path) and rotate by redeploying the secret. There is no per-user identity behind it — for browser access or internet-facing hosts, prefer [Nous Research](#nous-research) or [Self-hosted OIDC](#self-hosted-oidc).
:::

To disable the session-token provider while keeping the env var internal-only (for example when authenticating the gate with OAuth or basic auth instead):

```yaml
dashboard:
  session_token_auth:
    enabled: false
```

Verify a token-gated Webapp:

```bash
curl -s http://<host>:9120/api/status | jq '.auth_required, .auth_providers'
# true
# ["session-token"]

curl -s -o /dev/null -w '%{http_code}\n' \
  -H "Authorization: Bearer $TOKEN" http://<host>:9120/api/auth/me
# 200
```

## Self-hosted OIDC [#self-hosted-oidc]

The bundled `plugins/dashboard_auth/self_hosted` plugin authenticates the Webapp against any conformant OpenID Connect identity provider — no per-IdP code and no Nous Portal involved:

> **Authentik · Keycloak · Zitadel · Authelia · Auth0 · Okta · Google · …**

Like the Nous provider, it auto-loads and registers itself only once configured.

### Configuration

Configure an **issuer** and a **client_id**. The plugin discovers `authorization_endpoint`, `token_endpoint`, and `jwks_uri` from `{issuer}/.well-known/openid-configuration`. Both **public PKCE clients** (no secret) and **confidential clients** (with `client_secret` layered on top of PKCE) are supported.

**`config.yaml`** (canonical):

```yaml
dashboard:
  oauth:
    provider: self-hosted
    self_hosted:
      issuer: "https://auth.example.com/application/o/hermes/"   # required
      client_id: "hermes-webapp"                                 # required
      scopes: "openid profile email"                             # optional (default)
      # client_secret: ""                                        # optional; prefer HERMES_DASHBOARD_OIDC_CLIENT_SECRET in .env
      id_token_leeway: 60                                        # optional; seconds of clock-skew tolerance
```

**Environment overrides** (non-empty env wins over `config.yaml`):

| Env var | Overrides | Notes |
|---------|-----------|-------|
| `HERMES_DASHBOARD_OIDC_ISSUER` | `dashboard.oauth.self_hosted.issuer` | OIDC issuer URL (required) |
| `HERMES_DASHBOARD_OIDC_CLIENT_ID` | `dashboard.oauth.self_hosted.client_id` | OIDC client ID (required) |
| `HERMES_DASHBOARD_OIDC_CLIENT_SECRET` | `dashboard.oauth.self_hosted.client_secret` | Optional secret for confidential clients (always layered on top of PKCE; keep in `.env` or secret store rather than `config.yaml`) |
| `HERMES_DASHBOARD_OIDC_SCOPES` | `dashboard.oauth.self_hosted.scopes` | Default: `openid profile email` |

In your IdP, register an Authorization Code + PKCE (`S256`) client and add `<webapp.public_url>/auth/callback` (or `http://<host>:<port>/auth/callback`) as an allowed redirect URI. Leave `client_secret` blank for a public client; when set, Hermes authenticates at the token endpoint using `client_secret_post` if the IdP advertises it exclusively, otherwise HTTP Basic (RFC 6749 §2.3.1), while still sending PKCE.

### Claims verification

Every account your IdP admits acts as the machine owner ([one owner per Hermes](#one-owner-per-hermes)). Restrict the application to your own account in the IdP (for example Okta app assignment, Microsoft Entra "Assignment required", or a single-user Google Workspace assignment). Hermes warns at startup and in `hermes doctor` whenever `self-hosted` is configured because it cannot inspect your IdP's assignment rules.

The plugin verifies the OIDC **ID token** (`RS256` / `ES256`) against the discovered `jwks_uri`, pinning `iss` and `aud` to your configured `issuer` and `client_id`. Time claims (`exp`/`nbf`/`iat`) allow `id_token_leeway` seconds of clock skew (default `60`; `0` for strict verification; invalid values fail closed to `0`). Claims map onto the session as:

| Session field | OIDC claim(s) |
|---------------|---------------|
| `user_id` | `sub` (required) |
| `email` | `email` |
| `display_name` | `name` → `preferred_username` → `nickname` → `email` |
| `org_id` | `org_id` / `organization`, else joined `groups` |

The access token is treated as opaque. Endpoint URLs must be HTTPS (loopback `http://` is permitted for local development IdPs), and the discovery document's `issuer` must match your configured issuer (a trailing-slash difference is tolerated). Refresh tokens, when issued by the IdP, drive silent re-auth via `refresh_token`, and logout calls RFC 7009 `revocation_endpoint` when advertised.

### Worked example: Keycloak

[Keycloak](https://www.keycloak.org/) runs as a single dev container with standard OIDC discovery, making it quick to test end-to-end with `hermes webapp` on port `9120`.

**1. Start Keycloak with a pre-configured realm.** Save `realm-hermes.json`:

```json
{
  "realm": "hermes",
  "enabled": true,
  "clients": [
    {
      "clientId": "hermes-webapp",
      "name": "Hermes Agent Webapp",
      "enabled": true,
      "publicClient": true,
      "standardFlowEnabled": true,
      "protocol": "openid-connect",
      "redirectUris": ["http://localhost:9120/auth/callback"],
      "webOrigins": ["http://localhost:9120"],
      "attributes": { "pkce.code.challenge.method": "S256" }
    }
  ],
  "users": [
    {
      "username": "testuser",
      "enabled": true,
      "emailVerified": true,
      "email": "testuser@example.com",
      "firstName": "Test",
      "lastName": "User",
      "credentials": [
        { "type": "password", "value": "testpassword", "temporary": false }
      ]
    }
  ]
}
```

Start Keycloak 26+ importing that realm:

```bash
docker run --rm -p 8080:8080 \
  -e KC_BOOTSTRAP_ADMIN_USERNAME=admin \
  -e KC_BOOTSTRAP_ADMIN_PASSWORD=admin \
  -v "$PWD/realm-hermes.json:/opt/keycloak/data/import/realm-hermes.json:ro" \
  quay.io/keycloak/keycloak:26.0 \
  start-dev --import-realm
```

Discovery is now live at `http://localhost:8080/realms/hermes/.well-known/openid-configuration`.

**2. Configure the Webapp and start the gateway.** Loopback `http://` issuers are allowed for local testing (HTTPS is required for non-loopback issuers):

```bash
hermes config set webapp.public_url http://localhost:9120
hermes config set dashboard.oauth.provider self-hosted
hermes config set dashboard.oauth.self_hosted.issuer http://localhost:8080/realms/hermes
hermes config set dashboard.oauth.self_hosted.client_id hermes-webapp
hermes webapp --host 0.0.0.0 --port 9120 --no-open
```

`webapp.public_url` tells the Webapp its callback URL is `http://localhost:9120/auth/callback` — matching the Keycloak client above — and `--host 0.0.0.0` restarts the gateway with the sign-in gate engaged.

**3. Sign in.** Open `http://localhost:9120/`, click **Sign in with Self-Hosted OIDC**, authenticate at Keycloak as `testuser` / `testpassword`, and return to the authenticated Webapp. `GET /api/auth/me` returns the verified session (`provider: self-hosted`, `email: testuser@example.com`).

> If you expose the Webapp on a different origin (e.g. `https://hermes.example.com`), update `webapp.public_url` and add `https://hermes.example.com/auth/callback` to **Valid redirect URIs** in Keycloak.

## Public URL and trusted proxies [#public-url-and-trusted-proxies]

:::important[Use `webapp.public_url` — not `HERMES_DASHBOARD_PUBLIC_URL`]
The gateway Webapp reads **`webapp.public_url`** in `config.yaml`. It **never** reads `dashboard.public_url` or `HERMES_DASHBOARD_PUBLIC_URL` — those legacy settings apply only to the deprecated standalone `hermes dashboard` / `hermes serve` process. If you are moving behind a reverse proxy or tunnel, set `webapp.public_url` (or run `hermes webapp register --public-url https://...`, which sets it for you).
:::

When `webapp.public_url` is set:

- **Callback URL:** OAuth redirects use `<webapp.public_url>/auth/callback` verbatim (ignoring `X-Forwarded-Prefix`, so path prefixes baked into `webapp.public_url` are never doubled).
- **Host / Origin guard:** The exact hostname (and port, if non-default) in `webapp.public_url` is added to the HTTP `Host` and WebSocket `Origin` allowlist. Wildcards and suffix matches are never accepted, preserving DNS-rebinding protection.
- **Auth gate always engages for non-loopback public hosts:** Even when `webapp.host` stays on `127.0.0.1` (for a reverse proxy on the same machine), a non-loopback `webapp.public_url` turns on the sign-in gate and refuses to start without a configured auth provider.
- **Canonical host redirect:** If a user begins `/auth/login` or `/auth/native/authorize` on an alias hostname, Hermes redirects to the same sign-in path on the `webapp.public_url` host so cookies land on the callback host.
- **Validation:** `webapp.public_url` must be a valid `http://` or `https://` URL with no embedded credentials, query string, or fragment; invalid values keep the Webapp listener off.

### `dashboard.trusted_proxies`

The Webapp listener reads `dashboard.trusted_proxies` in `config.yaml`:

```yaml
webapp:
  enabled: true
  host: 0.0.0.0
  port: 9120
  public_url: "https://hermes.example.com"

dashboard:
  trusted_proxies:
    - "172.20.0.5"        # exact proxy IP
    # Or a bounded CIDR for a dedicated proxy-only network:
    # - "172.20.0.0/24"
```

- **Loopback proxies are trusted automatically.** If nginx, Caddy, or Tailscale Serve runs on the same machine and proxies to `http://127.0.0.1:9120`, you do not need to list `127.0.0.1` in `trusted_proxies`.
- **Proxies in another container or host** must be listed explicitly by exact IP or a bounded CIDR for a dedicated proxy network. Hermes rejects `*`, `0.0.0.0/0`, and `::/0`.
- Only trusted peers may supply `X-Forwarded-Proto` (which controls the `Secure` flag on session and PKCE cookies) and `X-Forwarded-For` (used for password-login rate limits, native sign-in caps, and auth audit log IPs). Without a trusted-proxy entry, clients behind that proxy share the proxy's rate-limit bucket and audit entries log the proxy IP.

### Example: Tailscale Serve

Tailscale Serve terminates tailnet-only HTTPS on `https://<machine>.<tailnet>.ts.net` while forwarding to loopback `127.0.0.1:9120`:

```bash
hermes webapp register --public-url https://<machine>.<tailnet>.ts.net
hermes webapp --host 127.0.0.1 --port 9120 --no-open
tailscale serve --bg http://127.0.0.1:9120
```

Because `webapp.public_url` is a non-loopback HTTPS origin, the sign-in gate engages automatically while `webapp.host` stays private on `127.0.0.1`.

## OAuth flow

The Nous provider implements the [Nous Portal OAuth contract v1](https://github.com/NousResearch/nous-account-service/blob/main/docs/agent-dashboard-oauth-contract.md) — authorization-code grant with PKCE (`S256`):

1. Browser requests `/` without a session cookie → gate redirects to `/login`.
2. Login page renders **Continue with Nous Research** → `/auth/login?provider=nous`.
3. Server stashes PKCE state in a short-lived cookie and redirects to `https://portal.nousresearch.com/oauth/authorize?...`.
4. User authenticates at Nous Portal and returns to `/auth/callback?code=...&state=...`.
5. Server exchanges the code at `POST /api/oauth/token`, verifies the JWT signature against the Portal's JWKS (`/.well-known/jwks.json`), and sets the `hermes_session_at` cookie.
6. Browser is redirected to `/` (or the original deep-link path via `next=`).

Access tokens have a 15-minute TTL. When a token expires (and no refresh token is issued), the Webapp detects the `401` response and redirects to `/login` to re-authenticate.

## Cookies set

| Name | Lifetime | Notes |
|------|----------|-------|
| `hermes_session_at` | Token TTL (15 min for Nous, 12h default for basic) | `HttpOnly`, `SameSite=Lax`, `Secure` when HTTPS |
| `hermes_session_pkce` | 10 min | `HttpOnly`; holds PKCE verifier and provider hint during login round trip. `SameSite=None; Secure` over HTTPS (required to survive cross-site IdP redirects in Chromium); `SameSite=Lax` on loopback HTTP |
| `hermes_session_rt` | Refresh token TTL | `HttpOnly`, `SameSite=Lax`, `Secure` when HTTPS; omitted when the provider does not issue a refresh token |

All cookies use `Path=/`. The `Secure` flag is enabled whenever the Webapp is reached over HTTPS (including `X-Forwarded-Proto: https` from a loopback or `trusted_proxies` TLS terminator).

## Logout

- **Single browser:** sign out from the Webapp UI (`POST /auth/logout`), which clears the session cookies and redirects to `/login` (and calls the provider's revocation hook when supported).
- **Every browser at once:** run `hermes webapp --sign-out` on the host. It closes active Webapp sockets (including Agent Screen viewers), revokes one-use loopback links, and forces every browser logged in through the sign-in gate to sign in again. Native Hermes apps (Desktop / mobile) that signed in on their own stay signed in.

## Audit log

Every login start, success, failure, session-verify failure, and `peer_control` action is written as a JSON line to `$HERMES_HOME/logs/dashboard-auth.log`. Sensitive fields (`access_token`, `refresh_token`, `code`, `code_verifier`, `state`, `Authorization` header) are redacted before writing.

## Custom providers [#custom-providers]

To plug in a custom OAuth, OIDC, or password identity provider, write a Hermes plugin that registers a `DashboardAuthProvider`:

```python
# ~/.hermes/plugins/dashboard-auth-myidp/__init__.py
from hermes_cli.dashboard_auth import DashboardAuthProvider, Session, LoginStart

class MyIdPProvider(DashboardAuthProvider):
    name = "myidp"
    display_name = "My Identity Provider"

    def start_login(self, *, redirect_uri): ...
    def complete_login(self, *, code, state, code_verifier, redirect_uri): ...
    def verify_session(self, *, access_token): ...
    def refresh_session(self, *, refresh_token): ...
    def revoke_session(self, *, refresh_token): ...

def register(ctx):
    ctx.register_dashboard_auth_provider(MyIdPProvider())
```

Multiple providers can be registered side by side; `/login` lists all of them so the user can choose.

Important provider hooks and flags:

- **Logout & refresh replay:** Override `revoke_access_session(access_token=...)` when access tokens can outlive refresh tokens (logout passes the access-token cookie too). Set `refresh_reuse_detection = False` when a used refresh token stays valid, so the gate's 30-second refresh replay cache never serves a rotation revoked by logout.
- **Native-app bearer isolation:** Behind the Webapp sign-in gate, a standalone bearer token (`Authorization: Bearer` or WebSocket `?token=`) is accepted only when no browser login on that listener could hold it, preventing cookie tokens from bypassing `hermes webapp --sign-out`. Three classes qualify: tokens minted by that listener's `/auth/native/*` flow, the deployment session token (`HERMES_DASHBOARD_SESSION_TOKEN` while `session-token` is enabled), and tokens issued directly by an IdP to a native app. For the last case, override `issued_to_native_app(token=...) -> bool` (only that same provider's `verify_session` may then accept the token; `/auth/native/refresh` refuses it; exceptions fail closed to `False`). The bundled Nous provider returns `True` for Portal machine passes (`hdk_` Desktop, `hmb_` mobile, or `act` claim derived from a Hermes install login) matching its portal URL and `client_id`, and `False` for browser (`acg_`) tokens.
- **Single-account declaration:** Set `single_account = True` only when the provider itself can never admit more than one account. Left unset, Hermes surfaces the multi-account owner warning at startup, in `hermes doctor`, and in Desktop's **Web Access** pane ([one owner per Hermes](#one-owner-per-hermes)).

## Non-interactive (bearer-token) auth

Alongside interactive login, `DashboardAuthProvider` supports **non-interactive, service-to-service** endpoints via `supports_token = True` and `verify_token(token=...)`. On a valid `Authorization: Bearer <token>`, a `TokenPrincipal` is attached at `request.state.token_principal` for the endpoints that provider marks token-authable — no cookie, redirect, or refresh.

The bundled **drain** provider (`plugins/dashboard_auth/drain`) uses this mechanism: `HERMES_DASHBOARD_DRAIN_SECRET` enables constant-time bearer auth for `/api/gateway/drain`. It fails closed if the secret is shorter than the entropy minimum (< 256 bits) and is a no-op when unset. Tuning knobs (`scope`, `min_secret_chars`) live under `dashboard.drain_auth` in `config.yaml`.

## Peer passes (`/api/peer`)

A provider can accept **peer passes** (`supports_peer_pass = True` + `verify_peer_pass(token=...)`): short-lived tokens minted for one agent that let another Hermes agent call this agent's API server through the gateway listener without holding `API_SERVER_KEY`:

- `/api/peer/<path>` forwards to the gateway API server on loopback and attaches the API server key; `/api/peer/p/<profile>/<path>` targets a specific agent (matching the API server's `/p/<profile>/` naming, where `hermes` is the default agent unless an agent has that name).
- Permissions are scoped per route:
  - `agents:message` covers what `hermes peer` uses in the agent's Bot Chat only (health, capabilities, finding/creating/reading Bot Chat, plain/streaming turns, and runs). Turns execute with the agent's tools (terminal included), so a messaging pass lets its holder ask the agent to perform tasks, while overriding model, system prompt, or history requires `agents:control`.
  - `agents:control` includes messaging in any session plus run approvals, clarify/steer/resolve-unknown, session listing/fork/messages/model/rename/delete, scheduled jobs (which keep running after the pass expires), models/skills/toolsets, and chat completions/responses. Only `agents:control` may set or receive `X-Hermes-Session-Key`.
- Every chat turn and run is attributed to the verified pass holder regardless of the request body.
- Non-allowlisted paths (including `/api/cron/fire`, platform event intake, RoomLink grants, and `/health/detailed`) are never forwarded.
- A sleeping or restarting gateway returns `503` with `Retry-After`; a request dropped after receipt returns `502 peer_gateway_dropped` with no retry hint.
- Peer passes are verified independently of `verify_token` and interactive sessions: a peer pass never authorizes other token routes or opens a Webapp session.
- `GET /api/status` advertises `peer_access` (`1` when a registered provider accepts peer passes, else `0`). Issuers should mint passes only for agents reporting `peer_access >= 1`.
- Control actions log `peer_control` events to `logs/dashboard-auth.log` and record `peer_principal` on created jobs.

The bundled Nous provider verifies peer passes against the same Portal JWKS and audience, separating scopes cleanly: interactive sign-in requires `agent_dashboard:access` (a Portal token without it, or with no `scope` claim, never opens a Webapp session), while peer passes carry only peer permissions.

## Verifying the gate

Check the running gateway and Webapp listener status:

```bash
hermes webapp --status
```

Probe the public `/api/status` endpoint from any reachable machine to confirm the gate is active and lists the expected provider(s):

```bash
curl -s http://<host>:9120/api/status | jq '.auth_required, .auth_providers'
# true
# ["nous"]      # or ["basic"], ["self-hosted"], ["session-token"], ["totp"]
```

- `auth_required: true` and your provider in `auth_providers` → the gate is active and ready.
- `auth_required: false` → the Webapp is bound to loopback with no `webapp.public_url`.
- `hermes webapp --status` reports the Webapp is off → read the printed reason (missing auth provider, invalid `webapp.public_url`, or port conflict), fix it, and run `hermes gateway restart`.

After signing in through the browser (or with a token), `GET /api/auth/me` returns the verified session identity and provider name.
