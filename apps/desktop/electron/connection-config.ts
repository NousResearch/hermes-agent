/**
 * connection-config.ts
 *
 * Pure, electron-free helpers for the desktop's remote-gateway connection
 * config: URL normalization, WS-URL construction (token vs OAuth ticket),
 * auth-mode classification, and the auth-mode coercion rules.
 *
 * Kept standalone (no `import 'electron'`) so it can be unit-tested with
 * `node --test` — same pattern as backend-probes.ts / bootstrap-platform.ts.
 * main.ts requires these and wires them into the electron-coupled IPC layer.
 *
 * Background on the two auth models a remote gateway can use:
 *   - 'token': legacy static dashboard session token. REST uses an
 *     `X-Hermes-Session-Token` header; WS uses `?token=`.
 *   - 'oauth': hosted gateways gate behind an OAuth provider. REST is authed
 *     by an HttpOnly session cookie; WS upgrades require a single-use
 *     `?ticket=` minted at POST /api/auth/ws-ticket. The gateway advertises
 *     this via the public `/api/status` field `auth_required: true`.
 */

import { type HermesIpcResult, ipcOk } from '../../shared/src/cloud-signin-ipc'
import { PROFILE_ID_ARG_RE } from '../../shared/src/profile-id'

// Bare + prefixed variants of the session cookies the gateway may set,
// depending on its deploy shape (HTTPS direct → __Host-, behind a path prefix
// → __Secure-, loopback HTTP → bare). Mirrors
// hermes_cli/dashboard_auth/cookies.py.
//
// Two cookies are in play (see that module):
//   - hermes_session_at: the OAuth access token. Short-lived (~15 min); its
//     Max-Age tracks the access-token TTL, so the cookie jar drops it the
//     instant the AT expires.
//   - hermes_session_rt: the OAuth refresh token. Long-lived (24h rotating,
//     reuse-detected — Portal NAS #293 / hermes #37247). When the AT cookie
//     has lapsed but the RT cookie is still present, the gateway middleware
//     transparently rotates a fresh AT on the next authenticated request
//     (POST /api/auth/ws-ticket), so the session is still LIVE even with no
//     AT cookie. A liveness check that looked only at the AT cookie would
//     force a needless full re-login every ~15 min — hence cookiesHaveLiveSession.
import { readJsonErrorBody, readStatusCode } from './api-transport'
import { cloudSignInIpcSentinelOf } from './cloud-auth-errors'
import { sharesHostBackend } from './host-backend-singleton'
import { namesCatalogCopy, profileCollectionRoute, profileRouteSuffix } from './profile-routes'
import { shellMessages } from './shell-wording'

const AT_COOKIE_VARIANTS = ['__Host-hermes_session_at', '__Secure-hermes_session_at', 'hermes_session_at']
const RT_COOKIE_VARIANTS = ['__Host-hermes_session_rt', '__Secure-hermes_session_rt', 'hermes_session_rt']
// A gateway's Webapp follows each name with its gateway (`hermes_session_at_<16 hex digits>`), since
// cookies are not scoped to a port; the dashboard keeps the bare names.
const GATEWAY_COOKIE_SUFFIX = /_[0-9a-f]{16}$/

function isCookieVariant(name: unknown, variants: string[]): boolean {
  return typeof name === 'string' && (variants.includes(name) || variants.includes(name.replace(GATEWAY_COOKIE_SUFFIX, '')))
}

/** A session access- or refresh-token cookie name: any prefix variant, with or without the gateway suffix. */
function isSessionTokenCookieName(name: unknown): boolean {
  return isCookieVariant(name, AT_COOKIE_VARIANTS) || isCookieVariant(name, RT_COOKIE_VARIANTS)
}

// Keep this aligned with hermes_cli.profiles.validate_profile_name(). `default`
// is the built-in root alias; these names cannot be created as profiles.
const RESERVED_REMOTE_PROFILES = new Set(['hermes', 'test', 'tmp', 'root', 'sudo'])

function normalizeRemoteBaseUrl(rawUrl) {
  let value = String(rawUrl || '').trim()

  if (!value) {
    throw new Error('Remote gateway URL is required.')
  }

  // Users routinely paste scheme-less "host:port" (a Tailscale IP, a LAN
  // hostname). Without this, `new URL('100.64.0.1:9119')` either throws or —
  // worse — parses `host:` as the protocol and produces a baffling
  // "must be http:// or https://, got myhost:" error. Only a real
  // `scheme://` prefix opts out, so explicit non-http schemes (ftp://,
  // file://) still reach the protocol check below and get rejected.
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(value)) {
    value = `http://${value}`
  }

  let parsed

  try {
    parsed = new URL(value)
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error)
    throw new Error(`Remote gateway URL is not valid: ${msg}`)
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Remote gateway URL must be http:// or https://, got ${parsed.protocol}`)
  }

  parsed.hash = ''
  parsed.search = ''
  parsed.pathname = parsed.pathname.replace(/\/+$/, '')

  return parsed.toString().replace(/\/+$/, '')
}

function buildGatewayWsUrl(baseUrl, token) {
  const parsed = new URL(baseUrl)
  const wsScheme = parsed.protocol === 'https:' ? 'wss' : 'ws'
  const prefix = parsed.pathname.replace(/\/+$/, '')

  return `${wsScheme}://${parsed.host}${prefix}/api/ws?token=${encodeURIComponent(token)}`
}

function buildGatewayWsUrlWithTicket(baseUrl, ticket) {
  const parsed = new URL(baseUrl)
  const wsScheme = parsed.protocol === 'https:' ? 'wss' : 'ws'
  const prefix = parsed.pathname.replace(/\/+$/, '')

  return `${wsScheme}://${parsed.host}${prefix}/api/ws?ticket=${encodeURIComponent(ticket)}`
}

/** True only when a gateway explicitly rejected the current OAuth session. */
function isGatewayAuthRejection(error) {
  if (error && typeof error === 'object' && (error as any).needsOauthLogin === true) {
    return true
  }

  const statusCode = readStatusCode(error)

  return statusCode === 401 || statusCode === 403
}

/** True when the rejected credential is the app's saved bearer, not the server session. */
function isStaleAppTokenRejection(error: unknown) {
  return Boolean(error && typeof error === 'object' && (error as any).appTokenRejected === true)
}

/**
 * User-facing copy for a ticket mint that failed as a TRANSPORT fault (the
 * gateway never answered with a usable HTTP status — timeout, refused
 * connection, DNS). Distinguishing these lets the user act on the real
 * problem instead of a blanket "could not reach" (#98647's diagnostic-cost
 * complaint): a timeout suggests a network/VPN path issue, a refused
 * connection a stopped gateway, DNS a wrong hostname.
 */
export function gatewayTicketTransportMessage(error: unknown): string {
  const code =
    error && typeof error === 'object' && typeof (error as { code?: unknown }).code === 'string'
      ? (error as { code: string }).code
      : ''

  if (['ETIMEDOUT', 'ETIMEOUT', 'ENETUNREACH', 'EHOSTUNREACH', 'EAI_AGAIN', 'ENOTFOUND'].includes(code)) {
    return (
      'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket: ' +
      'the connection timed out or the host could not be resolved. ' +
      'Check your network/VPN path and the gateway URL, then reconnect.'
    )
  }

  if (code === 'ECONNREFUSED') {
    return (
      'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket: ' +
      'the connection was refused. The gateway process is likely down or listening on another port. ' +
      'Start the gateway (or fix its URL), then reconnect.'
    )
  }

  return 'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket. Try reconnecting.'
}

const RETRYABLE_4XX_STATUS_CODES = new Set([408, 425, 429])
const MAX_GATEWAY_ERROR_DETAIL_CHARS = 200

/**
 * Non-auth 4xx responses (excluding retryable 408/425/429) are deterministic
 * rejections from the gateway rather than transport blips.
 */
function isGatewayTerminalRejection(error: unknown): boolean {
  if (isGatewayAuthRejection(error)) {
    return false
  }

  const status = readStatusCode(error)

  return Number.isInteger(status) && status >= 400 && status < 500 && !RETRYABLE_4XX_STATUS_CODES.has(status)
}

function capGatewayErrorDetail(detail: string): string {
  const trimmed = detail.trim()

  if (!trimmed) {
    return ''
  }

  return trimmed.length > MAX_GATEWAY_ERROR_DETAIL_CHARS
    ? `${trimmed.slice(0, MAX_GATEWAY_ERROR_DETAIL_CHARS)}…`
    : trimmed
}

/**
 * Extract a bounded human-readable explanation from a gateway HTTP error
 * (structured JSON `detail` / `error` / `message` or raw response body).
 */
function gatewayErrorDetail(error: unknown): string {
  const parsed = readJsonErrorBody(error)

  if (parsed) {
    const candidate = parsed.detail ?? parsed.error ?? parsed.message

    if (typeof candidate === 'string') {
      return capGatewayErrorDetail(candidate)
    }

    if (candidate !== undefined && candidate !== null) {
      try {
        return capGatewayErrorDetail(JSON.stringify(candidate))
      } catch {
        // Fall through to raw message extraction.
      }
    }
  }

  const rawMessage = error instanceof Error ? error.message : ''
  const stripped = rawMessage.replace(/^\d{3}\s*:\s*/, '')

  return capGatewayErrorDetail(stripped)
}

function gatewayTicketFailure(error, authMessage, transportMessage) {
  const needsOauthLogin = isGatewayAuthRejection(error)

  const isTerminalRejection = !needsOauthLogin && isGatewayTerminalRejection(error)
  const terminalStatus = isTerminalRejection ? readStatusCode(error) : NaN
  const terminalDetail = isTerminalRejection ? gatewayErrorDetail(error) : ''

  const message = needsOauthLogin
    ? isStaleAppTokenRejection(error)
      ? 'Reached the gateway over HTTP, but the app token is invalid. ' +
        "The app's saved gateway bearer is no longer valid. Sign out in the app and sign in again to replace it."
      : authMessage
    : isTerminalRejection
      ? terminalDetail
        ? `Remote gateway rejected the request (HTTP ${terminalStatus}): ${terminalDetail}`
        : `Remote gateway rejected the request (HTTP ${terminalStatus}).`
      : transportMessage

  const err = new Error(message)

  if (needsOauthLogin) {
    ;(err as any).needsOauthLogin = true
    // A rejected ticket mint is a CONFIRMED reauth failure, not a hint. The
    // cookie path only sees a 401/403 after the gateway's transparent AT/RT
    // rotation has already failed, and the native-bearer path only after
    // mintGatewayWsTicket's forced /auth/native/refresh has. Nothing will
    // change until the user signs in, so tag it the way startHermes latches
    // (isReauthRequiredError): the boot is marked non-retryable and the
    // overlay's Sign in button stops flickering away under the renderer's
    // transient-boot retry loop (#95701).
    ;(err as any).isReauthRequired = true
  }

  // Preserve structured HTTP context when the source error carried an integer
  // statusCode (the fetch layer attaches err.statusCode). Downstream Cloud
  // classification (isServerSideHttpError / makeNousCloudBackendDownError) and
  // the renderer overlay depend on it surviving the ticket-error wrapper. Auth
  // semantics are unchanged: 401/403 route to reauth, 5xx stays a transport
  // failure, everything else keeps current behavior.
  const sourceStatus = readStatusCode(error)

  if (Number.isInteger(sourceStatus)) {
    ;(err as any).statusCode = sourceStatus
  }

  err.cause = error

  return err
}

/**
 * Retry a one-shot mint/fetch that can flap on brief network blips.
 * Auth rejections (401/403 / needsOauthLogin) fail immediately — retrying those
 * just hammers a dead session. Transport/server failures retry with short delays.
 */
async function withTransientRetries(run, options: any = {}) {
  const attempts = Number.isInteger(options.attempts) && options.attempts > 0 ? options.attempts : 3
  const delaysMs = Array.isArray(options.delaysMs) && options.delaysMs.length > 0 ? options.delaysMs : [250, 750]

  const sleep =
    typeof options.sleep === 'function'
      ? options.sleep
      : (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

  const isRetryable =
    typeof options.isRetryable === 'function' ? options.isRetryable : (error: unknown) => !isGatewayAuthRejection(error)

  let lastError: unknown

  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await run()
    } catch (error) {
      lastError = error

      if (!isRetryable(error) || attempt >= attempts - 1) {
        throw error
      }

      const delay = delaysMs[Math.min(attempt, delaysMs.length - 1)]
      await sleep(delay)
    }
  }

  throw lastError
}

/** Serialize a fresh-WS-URL attempt across Electron's IPC boundary, as main's envelope
 *  (apps/shared/src/cloud-signin-ipc.ts): a refused Nous login is its sentinel, never a value. */
async function gatewayWsUrlIpcResult(
  resolveWsUrl: () => Promise<string>
): Promise<HermesIpcResult<{ error: string; needsOauthLogin?: true; ok: false } | { ok: true; wsUrl: string }>> {
  try {
    return ipcOk({ ok: true as const, wsUrl: await resolveWsUrl() })
  } catch (error) {
    const refusal = cloudSignInIpcSentinelOf(error)

    if (refusal) {
      return refusal
    }

    return ipcOk({
      error: error instanceof Error ? error.message : String(error),
      ...(isGatewayAuthRejection(error) ? { needsOauthLogin: true as const } : {}),
      ok: false as const
    })
  }
}

/**
 * Build the WS URL the renderer would connect with, so the connection test can
 * exercise the same transport the app actually uses.
 *
 * The OAuth ticket-minter is injected (`mintTicket(baseUrl) -> Promise<ticket>`)
 * so this stays electron-free and unit-testable; main.ts passes the real
 * `mintGatewayWsTicket`.
 *
 * Return semantics:
 *   - token mode + token   → ws(s)://…/api/ws?token=…
 *   - token mode, no token → null  (genuine skip; nothing to authenticate with)
 *   - oauth, mint ok       → ws(s)://…/api/ws?ticket=…
 *   - oauth, mint fails    → THROWS  (NOT a skip)
 *
 * The oauth-mint-failure throw is the important case: swallowing it here would
 * re-introduce the exact false-positive this test exists to catch. An explicit
 * 401/403 asks for sign-in; transport and server failures remain connectivity
 * errors so a temporary outage is not mislabeled as an expired session.
 *
 * @param {string} baseUrl
 * @param {'token'|'oauth'} authMode
 * @param {string|null} token
 * @param {{ mintTicket: (baseUrl: string) => Promise<string> }} deps
 * @returns {Promise<string|null>}
 */
async function resolveTestWsUrl(baseUrl, authMode, token, deps: any = {}) {
  if (authMode === 'oauth') {
    const mintTicket = deps.mintTicket

    if (typeof mintTicket !== 'function') {
      throw new Error('resolveTestWsUrl: a mintTicket function is required in OAuth mode.')
    }

    let ticket

    try {
      ticket = await mintTicket(baseUrl)
    } catch (error) {
      // Untagged 401s keep the server OAuth-session wording. A stale app
      // bearer is named inside gatewayTicketFailure.
      throw gatewayTicketFailure(
        error,
        shellMessages.ticketSessionRejected(),
        'Reached the gateway over HTTP, but could not mint a WebSocket ticket. Check the remote gateway connection and try again.'
      )
    }

    return buildGatewayWsUrlWithTicket(baseUrl, ticket)
  }

  if (!token) {
    return null
  }

  return buildGatewayWsUrl(baseUrl, token)
}

// Normalize a profile name to a connection scope key, or null for the global
// (default) connection. Shared by the resolver and the IPC layer.
function connectionScopeKey(profile) {
  return String(profile ?? '').trim() || null
}

// SSH tunnel / ownership scope for a profile: its connection scope key, '' for the global connection.
function sshScopeKey(profile) {
  return connectionScopeKey(profile) || ''
}

/** Which Hermes profile the remote SSH dashboard should actually run as.
 *  Registry pool keys (`conn:mac-mini::default`) are desktop routing labels —
 *  they must never be sent to the remote as a profile name. `default` and
 *  empty mean the remote root home. */
function resolveRemoteSshDashboardProfile(configuredRemoteProfile, poolOrProfileKey) {
  const configured = String(configuredRemoteProfile || '').trim()

  if (configured) {
    return configured === 'default' ? '' : configured
  }

  const key = String(poolOrProfileKey || '').trim()
  const requested = key.startsWith('conn:') ? key.split('::').pop() || '' : key

  if (!requested || requested === 'default') {
    return ''
  }

  return requested
}

// Coerce a remote auth mode to one of the two supported values ('token' default).
function normAuthMode(mode): 'oauth' | 'token' {
  return mode === 'oauth' ? 'oauth' : 'token'
}

const REMOTE_HEADER_NAME_RE = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/

const FORBIDDEN_REMOTE_HEADER_NAMES = new Set([
  'authorization',
  'connection',
  'content-length',
  'content-type',
  'cookie',
  'host',
  'origin',
  'referer',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
  'x-hermes-session-token'
])

/**
 * Strip CR/LF from a header VALUE. Clipboard pastes of access-proxy service
 * tokens routinely carry a trailing newline, and a bare CR/LF inside a header
 * value is a request-splitting vector once it reaches setHeader/extraHeaders.
 * Header NAMES are already constrained by REMOTE_HEADER_NAME_RE above, which
 * admits no whitespace, so values are the only gap.
 *
 * Applied at BOTH ends because a safeStorage envelope stores ciphertext: this
 * call sanitizes plaintext on the way in, and decryptRemoteHeaders sanitizes
 * again on the way out so encrypted-at-rest values get the same treatment.
 */
function sanitizeRemoteHeaderValue(value) {
  return String(value || '')
    .replace(/[\r\n]+/g, '')
    .trim()
}

function normalizeRemoteHeaders(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {}
  }

  const out = {}

  for (const [name, secret] of Object.entries(raw)) {
    const headerName = String(name || '').trim()
    const lower = headerName.toLowerCase()

    if (!headerName || !REMOTE_HEADER_NAME_RE.test(headerName) || FORBIDDEN_REMOTE_HEADER_NAMES.has(lower)) {
      continue
    }

    if (typeof secret === 'string') {
      const value = sanitizeRemoteHeaderValue(secret)

      if (value) {
        out[headerName] = { encoding: 'plain', value }
      }

      continue
    }

    if (secret && typeof secret === 'object') {
      const encoding = String((secret as any).encoding || '')
      const value = String((secret as any).value || '')

      if (value && (encoding === 'safeStorage' || encoding === 'plain' || !encoding)) {
        out[headerName] = { encoding: encoding || 'plain', value }
      }
    }
  }

  return out
}

function remoteRequestMatchesBaseUrl(requestUrl, baseUrl) {
  try {
    const request = new URL(requestUrl)
    const base = new URL(baseUrl)
    const basePath = base.pathname.replace(/\/+$/, '')

    const requestProtocol =
      request.protocol === 'ws:' ? 'http:' : request.protocol === 'wss:' ? 'https:' : request.protocol

    const baseProtocol = base.protocol === 'ws:' ? 'http:' : base.protocol === 'wss:' ? 'https:' : base.protocol

    if (requestProtocol !== baseProtocol || request.host !== base.host) {
      return false
    }

    return !basePath || request.pathname === basePath || request.pathname.startsWith(`${basePath}/`)
  } catch {
    return false
  }
}

// True for connection modes that resolve to a REMOTE backend. 'cloud' is a
// Hermes Cloud connection (cloud-auto-discovery Q3/Q6): it carries a
// remote-shaped block and reuses the entire remote connect/probe/reconnect
// path, so every resolution site treats it exactly like 'remote'. The only
// places that distinguish cloud from remote are the settings UI (which card to
// show) and config persistence (remembering the provenance). Centralized here
// so no resolution site forgets the third arm.
function modeIsRemoteLike(mode) {
  return mode === 'remote' || mode === 'cloud'
}

function normalizeSshConfig(entry) {
  if (!entry || typeof entry !== 'object' || entry.mode !== 'ssh') {
    return null
  }

  let host = String(entry.host || '').trim()

  // Tolerate a pasted command: "ssh root@box" → "root@box".
  host = host.replace(/^ssh\s+/i, '').trim()

  if (!host) {
    return null
  }

  let parsedUser
  let parsedPort
  const at = host.indexOf('@')

  if (at > 0) {
    parsedUser = host.slice(0, at)
    host = host.slice(at + 1)
  }

  const bracketed = /^\[([^\]]+)](?::(\d+))?$/.exec(host)

  if (bracketed) {
    host = bracketed[1]

    if (bracketed[2]) {
      parsedPort = Number(bracketed[2])
    }
  } else if ((host.match(/:/g) || []).length === 1) {
    const [name, rawPort] = host.split(':')

    if (/^\d+$/.test(rawPort)) {
      host = name
      parsedPort = Number(rawPort)
    }
  }

  if (!host) {
    return null
  }

  const out: any = { mode: 'ssh', host }
  const user = String(entry.user || '').trim() || parsedUser || ''

  if (user) {
    out.user = user
  }

  const rawExplicitPort = String(entry.port ?? '').trim()
  const explicitPort = /^\d+$/.test(rawExplicitPort) ? Number(rawExplicitPort) : null
  const port = explicitPort ?? parsedPort

  if (Number.isInteger(port) && port > 0 && port <= 65535 && port !== 22) {
    out.port = port
  }

  const keyPath = String(entry.keyPath || '').trim()

  if (keyPath) {
    out.keyPath = keyPath
  }

  const remoteHermesPath = String(entry.remoteHermesPath || '').trim()

  if (remoteHermesPath) {
    out.remoteHermesPath = remoteHermesPath
  }

  // A Desktop profile can be a local routing label rather than the profile
  // name used by the remote Hermes installation. Preserve an explicit mapping
  // when it is a valid Hermes profile identifier; otherwise fall back to the
  // historical same-name behavior in the caller.
  Object.assign(out, normalizeRemoteProfileName(entry.remoteProfile))

  return out
}

function profileSshOverride(config, profile) {
  const key = connectionScopeKey(profile)
  const entry = key ? config?.profiles?.[key] : null

  return normalizeSshConfig(entry)
}

function savedProfileSsh(config, profile) {
  const key = connectionScopeKey(profile)
  const entry = key ? config?.profiles?.[key] : null

  if (!entry || entry.mode !== 'local') {
    return null
  }

  return normalizeSshConfig(entry.savedSsh)
}

function profileHasRemoteConnection(config, profile) {
  return Boolean(profileRemoteOverride(config, profile) || profileSshOverride(config, profile))
}

// Plugin ids follow the profile id grammar (`hermes_constants.PROFILE_ID_RE`).
const LAUNCHER_PLUGIN_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/

/**
 * The launcher marker on a per-profile remote entry: `{ plugin }` names the
 * desktop plugin whose host-side launcher runs this profile's backend (a
 * sandbox behind a loopback reverse proxy). Null for anything else. The entry
 * keeps `mode: 'remote'` because an unknown mode normalizes to local, which
 * would start the profile unsandboxed on this host.
 */
function normalizeProfileLauncher(value): null | { plugin: string } {
  const plugin = String(value && typeof value === 'object' ? value.plugin || '' : '').trim()

  return LAUNCHER_PLUGIN_RE.test(plugin) ? { plugin } : null
}

/** The profile's launcher marker, or null when a plugin does not run it. */
function profileLauncher(config, profile): null | { plugin: string } {
  return profileRemoteOverride(config, profile)?.launcher ?? null
}

/** True when a desktop plugin's launcher runs this profile's backend. */
function profileIsLaunched(config, profile): boolean {
  return Boolean(profileLauncher(config, profile))
}

/** The `launcher` field a stored per-profile entry keeps: only on a URL-remote entry. */
function profileLauncherField(mode, value): { launcher?: { plugin: string } } {
  const launcher = mode === 'remote' ? normalizeProfileLauncher(value) : null

  return launcher ? { launcher } : {}
}

/**
 * Validate a launcher URL a plugin hands over: http(s) on a loopback address
 * only. A launcher is a host process; anything else would route a profile to
 * another machine under the plugin's say-so. Returns the normalized base URL.
 */
function normalizeLauncherUrl(rawUrl): string {
  const baseUrl = normalizeRemoteBaseUrl(rawUrl)
  const { hostname } = new URL(baseUrl)
  const host = hostname.replace(/^\[|\]$/g, '').toLowerCase()

  if (host !== 'localhost' && host !== '::1' && !/^127(?:\.\d{1,3}){3}$/.test(host)) {
    throw new Error(`A profile backend must be on this computer (127.0.0.1 or localhost), got ${hostname}.`)
  }

  return baseUrl
}

function localProfileEntry(existing) {
  const ssh = normalizeSshConfig(existing) || normalizeSshConfig(existing?.savedSsh)

  return ssh ? { mode: 'local', savedSsh: ssh } : null
}

function hostLabelFromBaseUrl(baseUrl) {
  const raw = String(baseUrl || '').trim()

  if (!raw) {
    return null
  }

  try {
    const parsed = new URL(raw)

    if (!parsed.hostname) {
      return null
    }

    return parsed.port && parsed.port !== '80' && parsed.port !== '443'
      ? `${parsed.hostname}:${parsed.port}`
      : parsed.hostname
  } catch {
    return null
  }
}

/**
 * Select a profile's explicit remote override from a connection config, or null
 * when it has none (so the caller falls back to env → global remote → local).
 *
 * The config may carry a `profiles` map keyed by name; an entry counts as an
 * override only with a remote-like `mode` (remote or cloud) and a non-empty
 * `url`. Pure: `token` and `headers` are raw stored secrets; main.ts decrypts
 * them. Returns `{ url, authMode, token, headers, launcher? } | null`, where
 * `launcher` marks an entry a desktop plugin's host launcher serves.
 */
function profileRemoteOverride(config, profile) {
  const key = connectionScopeKey(profile)
  const entry = key ? config?.profiles?.[key] : null

  if (!entry || typeof entry !== 'object' || !modeIsRemoteLike(entry.mode)) {
    return null
  }

  const url = String(entry.url || '').trim()

  if (!url) {
    return null
  }

  const headers = normalizeRemoteHeaders(entry.headers)

  return {
    url,
    authMode: normAuthMode(entry.authMode),
    token: entry.token,
    ...(Object.keys(headers).length > 0 ? { headers } : {}),
    ...profileLauncherField(entry.mode, entry.launcher),
    // A URL-remote/cloud host serves every profile via ?profile=, so a Desktop
    // profile that is only a routing label (e.g. `gris` for the backend's
    // `main-gris`) can map its explicit self-profile scope into the backend's
    // namespace — same contract as the managed-SSH `remoteProfile`.
    ...(normalizeRemoteProfileName(entry.remoteProfile) ?? {})
  }
}

// Validate a remote profile mapping the same way the SSH path does (a valid
// Hermes profile identifier, never a reserved alias). Invalid/blank → no
// mapping, so callers fall back to the historical same-name behavior.
function normalizeRemoteProfileName(value) {
  const remoteProfile = String(value || '').trim()

  if (PROFILE_ID_ARG_RE.test(remoteProfile) && !RESERVED_REMOTE_PROFILES.has(remoteProfile)) {
    return { remoteProfile }
  }

  return null
}

export interface ProfileRouteOptions {
  /** Profile name on a separately-scoped backend when it differs from the
   * desktop's local routing label (managed SSH `remoteProfile`). */
  backendProfile?: null | string
  globalRemote?: boolean
  primaryProfile?: null | string
  /** A named primary can itself be served by the root multiplexer. */
  localPrimaryOwner?: null | string
  profileRemoteOverride?: boolean
  /** That override is a URL/cloud gateway (`isUrlOverrideBackend`), not SSH or a plugin's launcher. */
  profileUrlOverride?: boolean
  /** That override is a managed SSH connection (a plugin's launcher or a URL gateway is not). */
  profileSshOverride?: boolean
  /** The primary profile's own backend resolves to a remote host. */
  primaryRemoteActive?: boolean
  /** A desktop plugin's launcher runs the primary profile (a sandbox serving
   *  only that profile's home), so it cannot host any other profile. */
  primaryLaunched?: boolean
  /** A stored per-profile entry exists for this profile (local or remote). */
  ownEntry?: boolean
  /** `HERMES_DESKTOP_ISOLATED_BACKEND=1`: opt out of the host singleton. */
  isolatedBackend?: boolean
  requestBody?: unknown
  requestMethod?: null | string
  requestPath?: null | string
}

export interface ProfileBackendRoute {
  /** Which backend serves this profile: the window backend, or a pooled one. */
  backend: 'pool' | 'primary'
  /**
   * Profile to tag on the returned descriptor when the backend is shared and
   * therefore not itself scoped to that profile. Null when the backend already
   * belongs to the profile.
   */
  descriptorProfile: null | string
  /** Whether REST paths on this route must carry `?profile=` to be scoped. */
  scopePath: boolean
}

const LOCAL_PRIMARY_SCOPED_ROUTES = new Set([
  'GET /api/config',
  'PUT /api/config',
  'GET /api/config/raw',
  'PUT /api/config/raw',
  'GET /api/config/schema',
  'DELETE /api/env',
  'GET /api/env',
  'PUT /api/env',
  'POST /api/env/reveal',
  'GET /api/model/auxiliary',
  'GET /api/model/info',
  'GET /api/model/moa',
  'PUT /api/model/moa',
  'GET /api/model/options',
  'POST /api/model/set',
  'GET /api/skills',
  'GET /api/skills/content',
  'PUT /api/skills/toggle',
  'POST /api/skills/hub/install',
  'GET /api/skills/hub/official',
  'GET /api/skills/hub/preview',
  'POST /api/skills/hub/review',
  'POST /api/skills/hub/confirm',
  'GET /api/skills/hub/scan',
  'GET /api/skills/hub/search',
  'GET /api/skills/hub/sources',
  'POST /api/skills/hub/uninstall',
  'POST /api/skills/hub/update',
  'POST /api/skills/hub/update-one',
  // Gateway lifecycle: the handlers take `?profile=` and already decide, per
  // profile, whether X has its own gateway or is served by the default
  // multiplexer (409 / restart the multiplexer). Spawning from the primary keeps
  // the action on the backend the status poll asks AND outside the pooled
  // backend's own shutdown, which SIGTERMs its gateway-restart child.
  'POST /api/gateway/restart',
  'POST /api/gateway/start',
  'POST /api/gateway/stop',
  // Profile-owned state that used to ride a per-profile backend: with one backend
  // per host these handlers take `?profile=` and resolve the home per request.
  // Destructive ones (memory reset, curator run, hook delete, checkpoint prune,
  // import) REFUSE an unnamed profile while several are served, so the query is
  // not optional here.
  'GET /api/memory',
  'GET /api/memory/pending',
  'PUT /api/memory/provider',
  'POST /api/memory/reset',
  'GET /api/curator',
  'PUT /api/curator/paused',
  'POST /api/curator/run',
  'GET /api/logs',
  'GET /api/portal',
  'GET /api/hermes/update/check',
  'POST /api/local-models/activate',
  'GET /api/dashboard/themes',
  'PUT /api/dashboard/theme',
  'GET /api/dashboard/font',
  'PUT /api/dashboard/font',
  'GET /api/dashboard/plugins',
  // Web Access: each handler takes `?profile=` and acts on the gateway serving it.
  'GET /api/webapp-access/status',
  'POST /api/webapp-access/start',
  'POST /api/webapp-access/stop',
  'POST /api/webapp-access/restart',
  // GitHub PR link previews: the lookup runs in the named profile's secret scope (its own tokens).
  'GET /api/git/github-pr',
  // Linear issue link previews: same, with the profile's own Linear credentials.
  'GET /api/linear/issue'
])

const LOCAL_PRIMARY_SCOPED_PATTERNS: ReadonlyArray<RegExp> = [
  /^POST \/api\/memory\/pending\/[^/]+\/(?:approve|discard)$/
]

function isLocalPrimaryScopedRoute(method: string, pathname: string): boolean {
  const key = `${method} ${pathname}`

  return LOCAL_PRIMARY_SCOPED_ROUTES.has(key) || LOCAL_PRIMARY_SCOPED_PATTERNS.some(pattern => pattern.test(key))
}

function localPrimaryRequestScope(opts: ProfileRouteOptions): boolean | null {
  const rawPath = String(opts.requestPath || '')

  if (!rawPath) {
    return null
  }

  let pathname

  try {
    pathname = new URL(rawPath, 'https://example.invalid').pathname
  } catch {
    return null
  }

  const method = String(opts.requestMethod || 'GET').toUpperCase()

  if (isLocalPrimaryScopedRoute(method, pathname)) {
    return true
  }
  // Action-status polls MUST land on the same backend as the endpoints that
  // spawned them: `_spawn_hermes_action` registers the (often dynamic, e.g.
  // `skills-install-<slug>-<hash>`) action name only in the spawning
  // process's memory. Every action-spawning route above scopes to the
  // primary, so the poll family follows — a pooled-backend poll 404s with
  // "Unknown action" even though the install itself succeeded (#89xxx).
  if (pathname.startsWith('/api/actions/')) {
    return true
  }

  // Session reads already accept `profile` and open that profile's state.db
  // read-only. Keep ownership probes and transcript reads on the shared primary
  // instead of spawning one local backend per profile. Writes remain pooled so
  // their process-level profile scope and side effects are unchanged.
  if (method === 'GET' && (pathname === '/api/sessions' || pathname.startsWith('/api/sessions/'))) {
    return true
  }

  // Every current /api/tools handler accepts `profile`; every /api/profiles
  // handler either aggregates profiles or names its target in the path/body.
  // These are the only whole families safe to route through the primary.
  // A launched profile's listing never reaches here: the host answers it
  // first (launched-profile-host.ts).
  if (pathname === '/api/tools' || pathname.startsWith('/api/tools/')) {
    return true
  }

  if (pathname === '/api/profiles' || pathname.startsWith('/api/profiles/')) {
    return false
  }

  // Whole families whose every handler now takes `?profile=` and resolves the
  // profile's home per request: webhook subscriptions (`{name}` in the path) and
  // the /api/ops maintenance routes (doctor, backup/import, hooks, checkpoints,
  // diagnostics). Their action spawns pass `-p <profile>` to the child, and the
  // /api/actions poll family above already pins to this same backend.
  if (pathname === '/api/webhooks' || pathname.startsWith('/api/webhooks/')) {
    return true
  }

  if (pathname.startsWith('/api/ops/')) {
    return true
  }

  // Session WRITES are scoped by `body.profile` (`rename_session_endpoint` ->
  // `_with_db(body.profile, ...)`), not by the query. They ARE scopable — just
  // not through the URL — so they belong on the shared backend with the path
  // left alone; `apps/desktop/src/api/sessions.ts` always names the owner in
  // the body. Returning `true` here would append a `?profile=` the handler
  // ignores and advertise a scope that is not doing the work.
  if (method !== 'GET' && (pathname === '/api/sessions' || pathname.startsWith('/api/sessions/'))) {
    return false
  }

  return null
}

const SAFE_REQUEST_METHODS = new Set(['GET', 'HEAD', 'OPTIONS'])

/**
 * True when this is a REST request that CHANGES something and the server cannot
 * vouch for its profile scope (`localPrimaryRequestScope` → null: no
 * `?profile=`, no `body.profile`, no target named in the path).
 *
 * Such a route has exactly one scope left — the backend process's own
 * `HERMES_HOME` — so it keeps a pooled, profile-scoped backend even though every
 * other local request now shares the host one. Mechanical on purpose: the day a
 * handler learns to read `profile` it joins `LOCAL_PRIMARY_SCOPED_ROUTES` (or a
 * family above), `localPrimaryRequestScope` stops returning null, and this
 * predicate stops seeing it — there is no second list to keep in sync.
 *
 * A call with no `requestPath` is a BACKEND/descriptor resolution (WebSocket
 * dial, pool bookkeeping), not a REST call, and is never held back.
 */
export function unscopableMutatingRequest(opts: ProfileRouteOptions = {}): boolean {
  if (!String(opts.requestPath || '')) {
    return false
  }

  if (SAFE_REQUEST_METHODS.has(String(opts.requestMethod || 'GET').toUpperCase())) {
    return false
  }

  return localPrimaryRequestScope(opts) === null
}

/**
 * The one place that answers "which backend serves profile P, and does its
 * REST path need a profile scope?". Six routes, in precedence order:
 *
 *  1. The primary profile owns a local/window backend outright; on a global
 *     remote its label is still carried per request because launch home can
 *     differ from the selected profile.
 *  2. A profile with its own remote override gets a pooled descriptor for that
 *     host, which is already scoped to it.
 *  3. A profile inheriting the app-global remote shares the primary backend —
 *     one host serves every profile — so it is scoped per request instead.
 *  4. An unknown profile under a remote primary shares that remote backend.
 *     A stored local profile keeps its own pooled backend instead.
 *  5. A local profile REST request the primary backend can scope reuses that
 *     backend, with `?profile=` when the handler reads the query (handlers that
 *     name their target in the path or `body.profile` get no query).
 *  6. Every other LOCAL profile also shares the one host backend
 *     (multiplex-only: one `hermes serve` per HOST). The descriptor carries
 *     `sharedPrimary: true`, and the renderer honours it on BOTH request paths
 *     (`requestGatewayForProfile` and the session-owner
 *     `requestGatewayForAgent` family): the profile's calls ride the primary
 *     socket with a `profile` param, never a second socket to the same
 *     process (#120005). The two ways out are
 *     `HERMES_DESKTOP_ISOLATED_BACKEND=1`, which gives this app a private
 *     backend, and a MUTATING request the server cannot scope at all — that
 *     one keeps a pooled backend whose HERMES_HOME does the scoping, so a
 *     destructive call can never fall through to the primary's home.
 *
 * A launched primary (a plugin's sandbox) serves only its own home, so under
 * one every other local profile takes the pooled route of cases 5 and 6.
 *
 * Routing used to be spread across three overlapping predicates that each
 * re-derived part of this table, which is how case 3 ended up registering
 * reapable pool entries for backends it never owned.
 */
function resolveProfileBackendRoute(profile, opts: ProfileRouteOptions = {}): ProfileBackendRoute {
  const scopedProfile = connectionScopeKey(profile)
  const primaryProfile = connectionScopeKey(opts.primaryProfile) || 'default'

  if (!scopedProfile) {
    return { backend: 'primary', descriptorProfile: null, scopePath: false }
  }

  if (scopedProfile === primaryProfile) {
    // A global remote is a multi-profile dashboard, not a backend process
    // launched for this Desktop label. Even its "primary" label must travel on
    // the wire: the dashboard's process HERMES_HOME can belong to a different
    // launch profile, so a bare request silently reads that profile instead.
    if (opts.globalRemote) {
      return { backend: 'primary', descriptorProfile: scopedProfile, scopePath: true }
    }

    // The same holds for the LOCAL host backend: with one `hermes serve` per
    // host the app attaches to whatever backend is running, and that process
    // was launched under some OTHER profile's home whenever another app (or an
    // earlier boot) registered it. A bare request the server can scope then
    // resolves to that launch home, not this primary — the Settings → Models
    // write that landed on the wrong profile's config.yaml (#118431/#118432).
    // Naming the primary on a scopable route is a no-op for a backend that
    // did launch as it (current-profile semantics server-side).
    return localPrimaryRequestScope(opts) === true
      ? { backend: 'primary', descriptorProfile: scopedProfile, scopePath: true }
      : { backend: 'primary', descriptorProfile: null, scopePath: false }
  }

  if (opts.profileRemoteOverride) {
    return { backend: 'pool', descriptorProfile: null, scopePath: false }
  }

  if (opts.globalRemote) {
    return { backend: 'primary', descriptorProfile: scopedProfile, scopePath: true }
  }

  // A launched primary serves only its own home, though it resolves remote:
  // every other local profile gets this host's own backend, the pooled route
  // HERMES_DESKTOP_ISOLATED_BACKEND also takes.
  if (opts.primaryLaunched) {
    return { backend: 'pool', descriptorProfile: null, scopePath: false }
  }

  if (opts.primaryRemoteActive) {
    if (!opts.ownEntry) {
      // The primary profile's own backend is a remote gateway (per-profile
      // override or env) and this sub-profile has no stored entry of its own.
      // Route through that gateway with profile scoping instead of spawning a
      // fresh local backend that shares nothing but the name (#88296).
      return { backend: 'primary', descriptorProfile: scopedProfile, scopePath: true }
    }

    // A stored local profile must not be redirected into the remote primary,
    // even when its REST endpoint supports profile scoping.
    return { backend: 'pool', descriptorProfile: null, scopePath: false }
  }

  // Only the root can multiplex. A named profile owning its own socket cannot
  // issue tickets for the root. Resolve default through its canonical gateway
  // even for scopable reads, keeping the shared path for a root-owned primary.
  if (scopedProfile === 'default' && opts.localPrimaryOwner && opts.localPrimaryOwner !== 'default') {
    return { backend: 'pool', descriptorProfile: null, scopePath: false }
  }

  const localScope = localPrimaryRequestScope(opts)

  if (localScope !== null) {
    return {
      backend: 'primary',
      descriptorProfile: localScope ? scopedProfile : null,
      scopePath: localScope
    }
  }

  // 6. Multiplex-only: every other LOCAL profile shares the one host backend
  //    too, carrying `?profile=` / the `profile` RPC param instead of getting
  //    a `hermes serve` child of its own — UNLESS this request mutates state
  //    the server cannot scope, in which case the pooled backend's own
  //    HERMES_HOME is the only scope left and it keeps one.
  if (sharesHostBackend({ isolated: opts.isolatedBackend, unscopableRequest: unscopableMutatingRequest(opts) })) {
    return { backend: 'primary', descriptorProfile: scopedProfile, scopePath: true }
  }

  return { backend: 'pool', descriptorProfile: null, scopePath: false }
}

/**
 * Reconcile the renderer's desktop-facing profile label with the backend's
 * profile namespace, then add `request.profile` when a shared backend needs it.
 *
 * A managed SSH override can deliberately map local `mara` to remote `default`.
 * Endpoint-level filters (cron list / blueprint instantiate) arrive as an
 * explicit `?profile=mara`; translate only that self-scope. Cross-profile
 * selectors such as `all` or another concrete profile retain their meaning.
 */
function pathWithGlobalRemoteProfile(path, profile, opts: ProfileRouteOptions = {}) {
  const translated = translateSelfProfileQuery(path, profile, opts.backendProfile)

  if (translated !== path) {
    return translated
  }

  // A v1 per-profile SSH override runs one serve, but a host with several
  // profiles still activates multi-profile hosting: the same routes need its
  // remote profile named, not the local alias.
  if (opts.profileSshOverride && needsExplicitProfileScope(translated, opts.requestMethod)) {
    return pathWithProfileScope(
      translated,
      connectionScopeKey(opts.backendProfile) || connectionScopeKey(profile) || 'default',
      opts.requestMethod || undefined
    )
  }

  if (!resolveProfileBackendRoute(profile, opts).scopePath) {
    return opts.profileUrlOverride ? pathNamingChatProfile(path, opts.backendProfile || profile, opts.requestBody) : path
  }

  // The setup collection only names a copy on POST (or a GET with ?name=).
  // Keep the historical method-less handling for all other remote paths.
  const method = profileCollectionRoute(String(path).split('?', 1)[0]) === 'catalog/setup' ? opts.requestMethod : undefined

  return pathWithProfileScope(path, profile, method || undefined)
}

/** Extra profile-valued query keys, beyond `profile`, that name the same
 *  self-scope on a given path. The sidebar batches recents/cron/messaging
 *  behind `recents_profile` instead of `profile`, so an SSH alias rewrite
 *  that only looks at `?profile=` leaves those reads on the remote default. */
const SELF_PROFILE_QUERY_KEYS_BY_PATH: Record<string, string[]> = {
  '/api/profiles/sessions/sidebar': ['recents_profile']
}

/**
 * Translate an explicit self-profile query from a Desktop routing alias to the
 * backend's own profile namespace (a managed SSH `remoteProfile` can map local
 * `mara` to remote `default`). Only endpoint-declared profile-valued params
 * equal to the alias itself are rewritten; cross-profile selectors (`all`,
 * another concrete profile) and unfiltered paths pass through untouched. Used
 * by the v1 profile route above and by the registry SSH branch of the
 * `hermes:api` handler — both routes reach a backend whose namespace is the
 * remote profile, not the alias. `exact_profile=true` says the name came from
 * the backend's own list, so it is never an alias.
 */
function translateSelfProfileQuery(path, profile, backendProfile) {
  const scopedProfile = connectionScopeKey(profile)
  const backend = connectionScopeKey(backendProfile)

  if (!scopedProfile || !backend || backend === scopedProfile) {
    return path
  }

  const rawPath = String(path || '')

  if (!rawPath) {
    return path
  }

  let parsed

  try {
    parsed = new URL(rawPath, 'http://hermes.local')
  } catch {
    return path
  }

  if (parsed.searchParams.get('exact_profile') === 'true') {
    return path
  }

  const profileQueryKeys = ['profile', ...(SELF_PROFILE_QUERY_KEYS_BY_PATH[parsed.pathname] || [])]
  let changed = false

  for (const key of profileQueryKeys) {
    if (connectionScopeKey(parsed.searchParams.get(key)) !== scopedProfile) {
      continue
    }

    parsed.searchParams.set(key, backend)
    changed = true
  }

  if (!changed) {
    return path
  }

  return `${parsed.pathname}${parsed.search}${parsed.hash}`
}

/**
 * Unconditionally scope a REST path to a profile via `?profile=`. Used by the
 * global-remote route above and by registry `sharedRemote` connections (one
 * gateway host serving every profile, scoped per request). An explicit
 * `?profile=` already on the path wins; an empty profile is a no-op.
 */
function pathWithProfileScope(path, profile, method?: string) {
  const scopedProfile = connectionScopeKey(profile)

  if (!scopedProfile) {
    return path
  }

  const rawPath = String(path || '')

  if (!rawPath) {
    return path
  }

  let parsed

  try {
    parsed = new URL(rawPath, 'http://hermes.local')
  } catch {
    return path
  }

  // A path that already names its profile never also carries the ambient one: the two disagree
  // whenever the sidebar is on another profile or "All profiles", and the gateway refuses the pair.
  if (parsed.searchParams.has('profile') || namesCatalogCopy(parsed, method)
      || (profileRouteSuffix(parsed.pathname) && !profileCollectionRoute(parsed.pathname, method))) {
    return path
  }

  parsed.searchParams.set('profile', scopedProfile)

  return `${parsed.pathname}${parsed.search}${parsed.hash}`
}

export interface RegistryBackendRequestScope {
  launcher?: unknown
  mode?: string
  /** Desktop routing label stamped on a reused/backed descriptor. */
  profile?: null | string
  remoteKind?: string
  remoteProfile?: null | string
  sharedPrimary?: boolean
  sharedRemote?: boolean
  source?: string
  /** The live SSH config a dialled or reused primary descriptor carries. */
  ssh?: { remoteProfile?: null | string }
}

/**
 * Whether a backend is one profile's own URL/cloud override. Its gateway may serve several profiles.
 * An SSH override runs as the profile, and a plugin's launcher refuses a request that names it.
 */
function isUrlOverrideBackend(backend: RegistryBackendRequestScope): boolean {
  return backend.source === 'profile' && backend.remoteKind !== 'ssh' && !backend.launcher
}

/**
 * A file request naming a chat (`session_id`, in the query or the body) names the chat's profile too: the gateway
 * looks the chat up there, and refuses it in its own default profile (#174620). Requests naming no chat stay unscoped.
 */
function pathNamingChatProfile(path, profile, body?: unknown) {
  const requestPath = String(path || '')
  const chatInBody = Boolean((body as null | undefined | { session_id?: unknown })?.session_id)

  return /^\/api\/(?:files|fs)\//.test(requestPath) && (chatInBody || /\?(?:.*&)?session_id=./.test(requestPath))
    ? pathWithProfileScope(path, profile)
    : path
}

/**
 * Query-scoped routes that refuse an unnamed profile when the backend serves
 * several (`destructive_profile` in `hermes_cli/web_routers/_common.py`). A
 * private SSH serve is spawned for one profile, but a host with several
 * profiles still activates multi-profile hosting at boot, so the handler
 * rejects the request unless the path names its profile. Routes whose profile
 * only arrives in the body are out of reach here.
 */
const SSH_EXPLICIT_PROFILE_PATTERNS: ReadonlyArray<RegExp> = [
  /^GET \/api\/memory\/pending$/,
  /^POST \/api\/memory\/pending\/[^/]+\/(?:approve|discard)$/,
  /^POST \/api\/memory\/reset$/,
  /^POST \/api\/curator\/run$/,
  /^DELETE \/api\/webhooks\/[^/]+$/,
  /^POST \/api\/webapp-access\/(?:start|stop|restart)$/,
  /^DELETE \/api\/providers\/oauth\/[^/]+\/accounts\/[^/]+$/,
  /^POST \/api\/ops\/transfer\/(?:chunk|restore|profiles\/undo|profiles)$/,
  /^POST \/api\/ops\/(?:import-upload|import|hooks|checkpoints\/prune)$/,
  /^DELETE \/api\/ops\/hooks$/,
  /^DELETE \/api\/credentials\/pool\/[^/]+\/[^/]+$/,
  /^DELETE \/api\/sessions\/empty$/,
  /^POST \/api\/skills\/hub\/(?:review|confirm|install|uninstall|update|update-one)$/
]

function needsExplicitProfileScope(path, method?: string | null): boolean {
  let pathname

  try {
    pathname = new URL(String(path || ''), 'http://hermes.local').pathname
  } catch {
    return false
  }

  const route = `${String(method || 'GET').toUpperCase()} ${pathname}`

  return SSH_EXPLICIT_PROFILE_PATTERNS.some(pattern => pattern.test(route))
}

/**
 * Scope a REST path for a resolved registry backend. Local host backends and
 * shared remotes need an explicit profile query, including the primary profile
 * when Desktop attaches to a process launched under a different home.
 * Isolated SSH backends own one profile but may translate a Desktop alias in
 * an existing self-profile filter, and still name that profile on the routes
 * above: the serve can host several profiles even when Desktop dialled one.
 */
function pathForRegistryBackendRequest(
  path,
  profile,
  backend: RegistryBackendRequestScope,
  method?: string,
  body?: unknown
) {
  if (backend.sharedRemote || backend.sharedPrimary || backend.mode === 'local') {
    return pathWithProfileScope(path, profile, method)
  }

  // A reused primary SSH backend carries the alias only on its live `ssh` block.
  const remoteProfile = connectionScopeKey(backend.remoteProfile) || connectionScopeKey(backend.ssh?.remoteProfile)
  const translated = translateSelfProfileQuery(path, profile, remoteProfile)
  const scoped =
    (backend.remoteKind === 'ssh' || backend.mode === 'ssh') && needsExplicitProfileScope(translated, method)
      ? pathWithProfileScope(
          translated,
          remoteProfile || connectionScopeKey(profile) || connectionScopeKey(backend.profile) || 'default',
          method
        )
      : translated

  return isUrlOverrideBackend(backend) ? pathNamingChatProfile(scoped, remoteProfile || profile, body) : scoped
}

/**
 * Registry connection a REST request is explicitly pinned to, or null for the
 * legacy profile-routed path. An explicit `local` id must stay registry-scoped:
 * when the v1 route is remote, only the registry resolver can force the request
 * back to this device. Single-source users omit the id and keep the
 * byte-identical v1 route.
 */
function apiRequestRegistryConnectionId(request): null | string {
  const raw = request && typeof request === 'object' ? (request as { connectionId?: unknown }).connectionId : ''
  const id = String(raw ?? '').trim()

  if (!id) {
    return null
  }

  return id
}

export interface ProfileApiRequestRoute {
  /** Profile passed to ensureBackend; null selects the primary backend. */
  backendProfile: null | string
  requestPath: string
}

/**
 * Resolve the two decisions made by the `hermes:api` IPC handler from the same
 * routing table: which backend serves the request, and whether its URL needs a
 * profile query scope.
 */
function resolveProfileApiRequest(profile, path, opts: ProfileRouteOptions = {}): ProfileApiRequestRoute {
  const scopedProfile = connectionScopeKey(profile)
  const requestPath = String(path || '')
  const routeOpts = { ...opts, requestPath }
  const route = resolveProfileBackendRoute(scopedProfile, routeOpts)

  return {
    backendProfile: route.backend === 'pool' ? scopedProfile : null,
    requestPath: pathWithGlobalRemoteProfile(requestPath, scopedProfile, routeOpts)
  }
}

function tokenPreview(value) {
  const raw = String(value || '')

  if (!raw) {
    return null
  }

  return raw.length <= 8 ? 'set' : `...${raw.slice(-6)}`
}

/**
 * Classify a gateway's auth mode from its public /api/status body.
 * `auth_required: true` → sign-in gate engaged; otherwise legacy token auth.
 * A gate that lists `session-token` and no `native_pkce` flow has no sign-in to
 * offer, only the provisioned token (#167625). Both are checked because v0.19.1
 * to v0.20.1 also omit `native_pkce` for username/password gateways.
 * Returns 'oauth' | 'token'.
 */
function authModeFromStatus(statusBody) {
  if (!statusBody?.auth_required) {
    return 'token'
  }

  const { auth_flows: flows, auth_providers: providers } = statusBody

  const tokenOnly =
    Array.isArray(flows) &&
    !flows.includes('native_pkce') &&
    Array.isArray(providers) &&
    providers.includes('session-token')

  return tokenOnly ? 'token' : 'oauth'
}

/**
 * Resolve the effective auth mode for a coerce/save operation.
 * Explicit input wins; otherwise inherit the saved value; default 'token'.
 * Returns 'oauth' | 'token'.
 */
function resolveAuthMode(inputAuthMode, existingAuthMode) {
  if (inputAuthMode === 'oauth') {
    return 'oauth'
  }

  if (inputAuthMode === 'token') {
    return 'token'
  }

  if (existingAuthMode === 'oauth') {
    return 'oauth'
  }

  return 'token'
}

/**
 * True if any cookie in `cookies` is a hermes session ACCESS-token cookie
 * with a non-empty value. `cookies` is an array of {name, value} (the shape
 * Electron's session.cookies.get returns).
 *
 * Note: this is AT-only. A session whose AT cookie has lapsed but whose RT
 * cookie is still alive is STILL connectable (the gateway refreshes the AT on
 * the next request) — use `cookiesHaveLiveSession` for a connectivity/display
 * check. `cookiesHaveSession` remains exported for callers that specifically
 * need to know whether an unexpired access token is present right now.
 */
function cookiesHaveSession(cookies) {
  return sessionCookieValues(cookies).length > 0
}

/** The access-token values in `cookies`: a renewal tells the new session from the refused one by them. */
function sessionCookieValues(cookies): string[] {
  return Array.isArray(cookies)
    ? cookies.filter(c => c && isCookieVariant(c.name, AT_COOKIE_VARIANTS) && c.value).map(c => c.value)
    : []
}

/**
 * True if the cookie jar holds a credential that can yield an authenticated
 * request — EITHER a live access-token cookie OR a refresh-token cookie. The
 * RT cookie outlives the AT cookie (24h vs ~15min), and the gateway middleware
 * transparently rotates a fresh AT from the RT on the next authenticated
 * request. Gating connectivity on the AT alone would force a full IDP
 * re-login every ~15 min even though a valid 24h RT is sitting in the jar.
 *
 * This answers "should we even attempt to connect / show as signed in?", not
 * "is the access token unexpired?". The authoritative liveness check is still
 * the actual ws-ticket mint at connect time (which surfaces a true 401 when
 * the RT is also dead/revoked).
 */
function cookiesHaveLiveSession(cookies) {
  if (!Array.isArray(cookies)) {
    return false
  }

  return cookies.some(
    c => c && c.value && (isCookieVariant(c.name, AT_COOKIE_VARIANTS) || isCookieVariant(c.name, RT_COOKIE_VARIANTS))
  )
}

export {
  apiRequestRegistryConnectionId,
  AT_COOKIE_VARIANTS,
  authModeFromStatus,
  buildGatewayWsUrl,
  buildGatewayWsUrlWithTicket,
  connectionScopeKey,
  cookiesHaveLiveSession,
  cookiesHaveSession,
  gatewayErrorDetail,
  gatewayTicketFailure,
  gatewayWsUrlIpcResult,
  hostLabelFromBaseUrl,
  isGatewayAuthRejection,
  isGatewayTerminalRejection,
  isSessionTokenCookieName,
  isUrlOverrideBackend,
  localProfileEntry,
  modeIsRemoteLike,
  normalizeLauncherUrl,
  normalizeProfileLauncher,
  normalizeRemoteBaseUrl,
  normalizeRemoteHeaders,
  normalizeRemoteProfileName,
  normalizeSshConfig,
  normAuthMode,
  pathForRegistryBackendRequest,
  pathWithGlobalRemoteProfile,
  pathWithProfileScope,
  profileHasRemoteConnection,
  profileIsLaunched,
  profileLauncher,
  profileLauncherField,
  profileRemoteOverride,
  profileSshOverride,
  remoteRequestMatchesBaseUrl,
  resolveAuthMode,
  resolveProfileApiRequest,
  resolveProfileBackendRoute,
  resolveRemoteSshDashboardProfile,
  resolveTestWsUrl,
  RT_COOKIE_VARIANTS,
  sanitizeRemoteHeaderValue,
  savedProfileSsh,
  sessionCookieValues,
  sshScopeKey,
  tokenPreview,
  translateSelfProfileQuery,
  withTransientRetries
}
