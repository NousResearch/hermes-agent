---
sidebar_position: 18
title: "Desktop Native Sign-In (RFC 8252)"
description: "How the Hermes Desktop app signs in to a gated gateway using your system browser and PKCE, and how Hermes Cloud accounts and machines are signed in"
---

# Desktop Native Sign-In (RFC 8252)

When the Hermes Desktop app connects to a **gated gateway** (a hosted or
self-hosted dashboard that sits behind an OAuth provider), it can sign in two
ways:

1. **Native sign-in (RFC 8252)** — the app opens your **real system browser**,
   you approve in the browser you already trust, and the app receives tokens it
   stores as owner-only files in its user-data directory (optionally encrypted
   with your OS keychain — Settings → Gateway). **No embedded webview, no
   browser session cookies.** This is the default whenever the gateway
   supports it.
2. **Embedded sign-in (legacy fallback)** — the app opens a small in-app
   browser window and captures the gateway's session cookie. Used automatically
   when the gateway is an older build that doesn't advertise native sign-in.

You don't choose between these — the app detects what the gateway supports and
picks the best one. This page explains what happens and why.

## Why native sign-in

Embedding a browser inside a native app for OAuth has well-known downsides:
the login page can't see your existing browser session (so you re-type
credentials and re-do MFA), password managers and passkeys often don't work,
and the app relies on reading a session cookie out of a private webview. RFC
8252 ("OAuth 2.0 for Native Apps") is the industry best practice that avoids
all of that: **do the authorization in the system browser and hand the app its
own tokens.**

For Hermes specifically, native sign-in means:

- **No embedded webview.** The authorization happens in Safari / Chrome /
  Firefox / Edge — whatever you use — with your logins, extensions, and
  passkeys intact.
- **No session cookies.** The app holds an OAuth **access token** (short-lived)
  and **refresh token**, stored as owner-only files — encrypted at rest via
  your OS keychain (Electron `safeStorage`) when the opt-in keychain toggle in
  Settings → Gateway is on. REST calls and WebSocket tickets are authenticated
  with an `Authorization: Bearer` header, not a cookie jar.

## How it works

```
Desktop app                Gateway (/auth/native/*)          Nous Portal (IDP)
   │ 1. open loopback 127.0.0.1:<random port>
   │ 2. system browser ─►  /auth/native/authorize
   │    (PKCE challenge)    (starts the normal PKCE login) ─► /oauth/authorize
   │                        ◄──── code ──── /auth/callback ◄──┘
   │                        3. mint one-time gateway code
   │ ◄─ 302 127.0.0.1/cb?code=… ─┘
   │ 4. POST /auth/native/token (code + PKCE verifier)
   │ ◄─ 5. { access_token, refresh_token, expires_at } ───────┘
   │ 6. store in local token store; use Bearer for REST + WS tickets
```

The gateway **brokers** the flow: it is the authorization server *to the
desktop app* and an OAuth client *to the upstream identity provider* (Nous
Portal). This is required because the upstream `client_id` and permitted
redirect URIs are bound to the gateway's own origin — a desktop app can't be a
direct client of the Portal. The desktop still gets the full RFC 8252
experience: its own PKCE pair, its own loopback redirect, and tokens it owns.

**PKCE (RFC 7636)** protects the loopback hop: the one-time gateway code is
useless without the code verifier, which never leaves the app. The code is
single-use and short-lived.

## Capability detection & fallback

The desktop reads the gateway's public `/api/status` endpoint, which advertises
an `auth_flows` array:

| `auth_flows` value | Meaning |
|--------------------|---------|
| `["cookie", "native_pkce"]` | Gateway supports native sign-in → the app uses it when at least one advertised provider is not password-only |
| `["cookie"]` | Gateway supports only the legacy flow → the app uses the embedded webview |
| *(field absent)* | Older gateway → the app uses the embedded webview |

If native sign-in is advertised but fails for a local reason — e.g. a security
tool blocks the loopback listener, or you close the browser tab — the app
reports the error instead of opening a second, embedded sign-in window; one
sign-in click opens at most one window.

## Token lifecycle

- **Access token**: short-lived (minutes). Sent as `Authorization: Bearer` on
  every REST call and when minting a WebSocket ticket.
- **Refresh token**: longer-lived, rotating. When the access token is near
  expiry the app calls `/auth/native/refresh` to rotate both tokens, then
  updates its token store.
- **Terminal expiry**: if the refresh token is dead (expired / revoked /
  reuse-detected), the app clears its stored tokens and prompts a fresh
  sign-in.
- **Sign out**: clears both the stored native tokens and any legacy session
  cookie for that gateway.

## Hermes Cloud

Hermes Cloud machines live on **Settings → Machines → Hermes Cloud**. That page
looks and works the same in the Desktop app and in the
[Webapp](../user-guide/features/web-dashboard.md) (the same app served by a
Hermes gateway to a browser on another computer), because the Nous accounts are
held by **Hermes itself**, not by the app window:

- In the Desktop app, the accounts belong to this computer's Hermes (the local
  gateway). With no local gateway running, the page uses the gateway of the
  connection the window is on, and says so plainly when neither answers.
- In the Webapp, the accounts belong to the Hermes serving the page.

### Accounts

- **This Hermes's own Nous sign-in.** When Hermes is signed in to Nous in any
  way (`hermes auth login nous`, the setup wizard, or the Providers page), every
  machine on that account is listed without any extra step. That account is
  removed only with `hermes auth logout nous`. To open, create and start
  machines, that login needs the `cloud_agents:manage` permission, which Hermes
  asks for when you sign in (the Nous Connect screen names it). A login made
  before that permission existed shows **Sign in again** on its account: that
  runs the code sign-in below for the same account and leaves your model login
  untouched (or run `hermes auth login nous`). Hermes running **on** a Hermes
  Cloud machine never asks for it, so a Cloud machine does not reach its
  teammates' machines by default.
- **Add another account** signs in an extra person or team with a code on
  screen: the app shows a short code and an **Open sign-in page** link; approve
  the code in any browser, on any device. This works the same in the Webapp,
  where a browser tab has no way to receive a sign-in redirect. Each added
  sign-in is pinned to one team; signing in again to the same person and team
  replaces that account's sign-in. Added accounts are kept in
  `cloud_accounts.json` in the root Hermes home (owner-only) and never change the
  model provider login. They always ask for `cloud_agents:manage`, even on a
  Hermes Cloud machine, because adding one is you asking to manage machines.
- **Added accounts belong to the person who added them.** When the Webapp is
  behind a sign-in (a Hermes Cloud machine's Webapp shared with teammates), an
  added account is listed, used, relayed to and signed out only for the
  signed-in person who added it; everyone else does not see it at all. The
  connections Hermes saves for that account's machines are that person's too:
  they are absent from everyone else's connections list, and opening one by its
  address answers like a connection that does not exist. A person has at most
  three account sign-ins open at a time; a sign-in is forgotten once it has
  finished or its code has expired. Without
  a dashboard sign-in (the Desktop app's own gateway, a loopback Webapp) there is
  one user and every added account is theirs. This Hermes's own Nous sign-in is
  the install's, shared by everyone who can use this Hermes.
- **Sign out** on an added account forgets it and removes the connections Hermes
  saved for it automatically; connections you saved by hand stay. Signing this
  Hermes out of Nous, or into another account, does the same for its own
  account, and a machine the next account can see is linked to it again.

### Machines

- **Saved automatically.** Every machine on a signed-in account that has a
  dashboard is saved as a connection, so its agents appear in the sidebar. A
  machine that is no longer listed is shown as missing, never deleted for you.
- **Sleeping machines** are shown as **Sleeping**. Hermes never wakes one in the
  background: it does not poll a sleeping machine's agents, and shows the last
  agents it knew. **Use machine** on a sleeping machine starts it first, then
  switches to it.
- **Create machine** picks a size (with its price) and a model, then shows setup
  progress until the machine is running and saved.
- **This device.** When the Webapp is served by a Hermes Cloud machine, that
  machine is shown as **This device** and is never saved as a second connection
  to itself.
- **Connecting needs no second sign-in.** Hermes trades the account's sign-in
  for a short-lived pass scoped to that one machine and renews it as needed, so
  the machine never shows its own login page.

## For gateway operators

Native sign-in is available automatically on any gated gateway with an
interactive session provider registered. No configuration is required — the
`/auth/native/*` routes and the `auth_flows` advertisement are part of the
dashboard-auth subsystem. OAuth providers (e.g. the bundled **Nous** provider)
broker the upstream IDP redirect; password providers (e.g. the bundled
**basic-auth** plugin) can land a native client's system browser on the
gateway's `/login` credential form instead, where OS password managers (macOS
Passwords, etc.) can autofill it. Hermes Desktop itself currently chooses its
embedded login window when every advertised provider is password-only (see
below). Token-only credentials (e.g. drain) are not interactive sign-ins and do
not advertise `native_pkce`.

From the desktop app, the sign-in button on a Remote gateway form
(**Sign in with `<provider>`**, or the generic **Sign in** on a password-only
gateway) picks the flow by capability probe: a gateway that advertises
`native_pkce` **and** offers a non-password provider runs this system-browser
PKCE flow, while for a password-only backend Desktop chooses its embedded login
window rendering the same `/login` form. See [Connecting to a remote
backend](../user-guide/desktop.md#connecting-to-a-remote-backend).

The relevant endpoints (all public, pre-auth bootstrap, same as the existing
`/auth/*` OAuth routes):

- `GET /auth/native/authorize` — starts the brokered PKCE login
- `POST /auth/native/token` — exchanges the loopback code + verifier for tokens
- `POST /auth/native/refresh` — rotates tokens from the app's refresh token

## See also

- [OAuth over SSH / Remote Hosts](./oauth-over-ssh.md) — the loopback-callback
  pattern for provider/MCP OAuth on remote machines.
- [Run Hermes with Nous Portal](./run-hermes-with-nous-portal.md)
- [Hermes Desktop](../user-guide/desktop.md) — connection modes, including
  Hermes Cloud.
