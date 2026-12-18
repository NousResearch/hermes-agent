import { isStableOpen, pluginSocketPathFor, reconnectBackoffDelayMs } from '@hermes/shared'
import type { ReadableAtom } from 'nanostores'

import type { HermesConnection } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import { RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'

import {
  $apiRequestScope,
  getApiRequestConnection,
  getApiRequestProfile,
  hermesApi,
  type OwnerScope,
  profileScoped
} from './client'

/** The (connection, profile) a plugin's backend call goes to. */
interface PluginRequestScope {
  connectionId: null | string
  profile: null | string
}

// The agent a plugin is used for (`$focusedAgentOwner`), pushed from store/focused-agent — the same
// no-store-import seam as setSessionOwnerResolver. Unset (no store loaded), calls ride the ambient scope.
let $pluginOwner: null | ReadableAtom<null | OwnerScope> = null

export function setPluginRequestOwner(owner: null | ReadableAtom<null | OwnerScope>): void {
  $pluginOwner = owner
}

/** The agent the plugin is used for when known, else the window's ambient scope. */
function pluginRequestScope(): PluginRequestScope {
  const owner = $pluginOwner?.get()

  return {
    connectionId: owner?.connectionId || getApiRequestConnection(),
    profile: owner?.profile || getApiRequestProfile()
  }
}

/** Resolve the ACTIVE backend's connection descriptor, (connectionId,
 *  profile)-scoped — mirroring how store/profile resolves $connection: a
 *  registry agent's descriptor comes from getConnectionFor (its SOURCE
 *  connection), everything else from the profile-keyed local pool. The
 *  getConnectionFor bridge is optional (older Desktop mains); without it the
 *  profile-scoped pool lookup is the best available answer.
 *
 *  Both branches are IPC round-trips into the main process with no timeout of
 *  their own (#93454) — a wedged main-process round-trip otherwise hangs
 *  pluginSocket's connect() forever instead of falling back to the polling
 *  fallback every consumer already has. Bound the same way store/gateway's
 *  openSecondary bounds the same *For/plain pair.
 *
 *  Exported for tests. */
export async function activeConnection(scope: PluginRequestScope = pluginRequestScope()): Promise<HermesConnection> {
  const getConnectionFor = window.hermesDesktop.getConnectionFor
  const { connectionId, profile } = scope

  if (connectionId && getConnectionFor) {
    return withTimeout(
      getConnectionFor({ connectionId, profile }),
      RECONNECT_ATTEMPT_TIMEOUT_MS,
      `Timed out connecting to profile "${profile}"`
    )
  }

  return withTimeout(
    window.hermesDesktop.getConnection(profile),
    RECONNECT_ATTEMPT_TIMEOUT_MS,
    `Timed out connecting to profile "${profile}"`
  )
}

/** Options for a plugin REST call — mirrors the app's own `hermesDesktop.api`
 *  shape, minus the path (which is namespace-derived). */
export interface PluginRestOptions {
  method?: string
  body?: unknown
  /** Single-file multipart upload (see HermesApiRequest.upload). */
  upload?: { filename: string; contentType?: string; bytes: ArrayBuffer }
  timeoutMs?: number
}

// Normalize `path` to a leading-slash suffix relative to `/api/plugins/<id>`.
// The namespace is the boundary — reject `..` so a relative segment can't
// normalize out into another plugin's API or a core route. Check the path
// portion only (before any query/hash).
function pluginPathSuffix(caller: string, path: string): string {
  const suffix = path.startsWith('/') ? path : `/${path}`

  if (suffix.split(/[?#]/, 1)[0].split('/').includes('..')) {
    throw new Error(`${caller}: illegal path traversal in "${path}"`)
  }

  return suffix
}

/** The scheme Electron's main process serves a plugin's own backend document
 *  (its panel) and that document's relative assets under. Main resolves
 *  `hermes-plugin://<id>/<path>` to `/api/plugins/<id>/<path>` and attaches
 *  the native grant to the upstream call itself — no credential, token or
 *  sensitive header ever appears in the URL or in the served page. */
export const PLUGIN_FRAME_SCHEME = 'hermes-plugin'

/** Plugin ids that can be a URL host. Lower-case only: a host is case-folded
 *  on the wire, so an upper-case id would be requested as its lower-case twin
 *  and miss the namespace. `..` is excluded even though dots are legal, so no
 *  id can read as a traversal segment. */
const PLUGIN_FRAME_ID = /^[a-z0-9][a-z0-9_.-]{0,127}$/

/** Absolute `hermes-plugin://<pluginId>/<path>` URL for a plugin document or
 *  one of its relative assets — the value `SandboxedFrame` accepts as `src`
 *  (`ctx.frameUrl` is the plugin-facing door; this is its builder).
 *
 *  `path` is relative to the plugin's own namespace: `/panel` is the document
 *  (`.../panel` → `/api/plugins/<id>/panel`) and `assets/xterm.js` resolves
 *  against that document's directory to `.../assets/xterm.js`, so a panel that
 *  references its assets relatively keeps working inside the frame.
 *
 *  The boundary rules are the same ones main re-applies through `pluginWsPath`
 *  before dialing a backend — no traversal raw (`..`) or percent-encoded
 *  (`%2e%2e`, `..%2f`), no backslash, no path that escapes the host into
 *  another scheme or namespace, id/path length capped. It throws rather than
 *  returning a URL the main-side gate would refuse. */
export function pluginFrameUrl(pluginId: string, path: string): string {
  if (!PLUGIN_FRAME_ID.test(pluginId) || pluginId.includes('..')) {
    throw new Error(`pluginFrameUrl: invalid plugin id ${JSON.stringify(pluginId)}`)
  }

  assertNamespaceRelativePath(path)

  // The author's path BEFORE the URL parser normalizes `.`/`..` (and their
  // percent-encoded forms) away: a traversal that would silently collapse
  // into an innocent-looking path is still a refusal — main's gate refuses
  // the same raw form, and no plugin needs one. Query and fragment are not
  // path: they never reach the backend gate.
  const suffix = path.startsWith('/') ? path : `/${path}`
  assertNoIllegalSegments(suffix.split(/[?#]/, 1)[0], path)

  // The fragment (hash routing) stays with the guest document; only the
  // pathname + search ever reach main.
  let url: URL

  try {
    url = new URL(suffix, `${PLUGIN_FRAME_SCHEME}://${pluginId}`)
  } catch {
    throw new Error(`pluginFrameUrl: invalid path ${JSON.stringify(path)}`)
  }

  assertPluginFrameUrl(url, pluginId, path)
  assertNoIllegalSegments(url.pathname, path)

  if (url.pathname.length > 2048) {
    throw new Error('pluginFrameUrl: path too long')
  }

  return url.href
}

function assertNamespaceRelativePath(path: string): void {
  // A path is namespace-relative: an absolute URL (any scheme, including
  // another plugin's or this one's) is a caller mistake, not a path — refuse
  // it loudly instead of burying it as a literal segment that 404s later.
  try {
    new URL(path)
    throw new Error(`pluginFrameUrl: path must be relative, got ${JSON.stringify(path)}`)
  } catch (error) {
    if (error instanceof Error && error.message.startsWith('pluginFrameUrl:')) {
      throw error
    }
    // No scheme — the expected namespace-relative path.
  }
}

function assertNoIllegalSegments(rawPath: string, originalPath: string): void {
  for (const segment of rawPath.split('/')) {
    let decoded: string

    try {
      decoded = decodeURIComponent(segment)
    } catch {
      throw new Error(`pluginFrameUrl: illegal percent-encoding in ${JSON.stringify(originalPath)}`)
    }

    if (decoded === '.' || decoded === '..' || /[/\\%]/.test(decoded)) {
      throw new Error(`pluginFrameUrl: illegal path segment in ${JSON.stringify(originalPath)}`)
    }
  }
}

function assertPluginFrameUrl(url: URL, pluginId: string, path: string): void {
  if (url.protocol !== `${PLUGIN_FRAME_SCHEME}:` || url.host !== pluginId) {
    throw new Error(`pluginFrameUrl: path leaves the "${pluginId}" namespace`)
  }

  void path
}

/** The plugin REST door. Every call is scoped BY CONSTRUCTION to the plugin's
 *  own backend namespace — `path` is relative to `/api/plugins/<pluginId>`
 *  ('/board' → `/api/plugins/kanban/board`), so a plugin can't address another
 *  plugin's API or a core route through it. It goes to the backend of the agent
 *  the plugin is used for (ENGINEERING.md § Plugin scoping), else the ambient
 *  profile like every desktop REST call. Broader reach (core endpoints, another
 *  namespace) is the future declared-capability seam; today the namespace IS
 *  the boundary. */
export async function pluginRest<T>(pluginId: string, path: string, opts: PluginRestOptions = {}): Promise<T> {
  if (!window.hermesDesktop?.api) {
    throw new Error('Hermes desktop bridge unavailable')
  }

  const suffix = pluginPathSuffix('pluginRest', path)
  const owner = $pluginOwner?.get()

  return hermesApi<T>({
    path: `/api/plugins/${pluginId}${suffix}`,
    method: opts.method,
    body: opts.body,
    upload: opts.upload,
    timeoutMs: opts.timeoutMs,
    ...profileScoped(),
    ...(owner?.profile ? { profile: owner.profile } : {}),
    ...(owner?.connectionId ? { connectionId: owner.connectionId } : {})
  })
}

/** Refusals in a row that do not clear by themselves before the socket stops for its current
 *  (connection, profile) scope. Every attempt is gateway traffic that keeps an idle-exit gateway awake. */
const MAX_REFUSED_PLUGIN_DIALS = 5

/** What a plugin socket dials: a URL, a subprotocol-authenticated dial, null to stay on polling,
 *  or main's named refusal. */
type PluginSocketTarget = null | string | { protocols: string[]; url: string } | { refused: 'permission' }

/** The target a plugin socket dials, or null to stay on polling. A local Electron gateway
 *  (`authMode: 'native'`) mints a one-use URL whose native grant rides a header; the browser
 *  Webapp (`!hostHas('urlTokenAuth')`) mints a single-use scoped ticket carried via subprotocol
 *  (never in the URL); OAuth remotes in native Electron resolve null (polling fallback). */
async function pluginSocketUrl(
  connection: HermesConnection,
  pluginId: string,
  suffix: string,
  scope: PluginRequestScope
): Promise<PluginSocketTarget> {
  if (connection.authMode === 'native' || !hostHas('urlTokenAuth')) {
    const mint = window.hermesDesktop.getPluginWsUrl

    // An IPC round-trip (Electron) or same-origin ticket mint (Webapp) with no deadline of its
    // own, bounded like activeConnection().
    return mint
      ? withTimeout(
          mint({ connectionId: scope.connectionId, path: suffix, pluginId, profile: scope.profile }),
          RECONNECT_ATTEMPT_TIMEOUT_MS,
          `Timed out preparing plugin socket "${pluginId}"`
        )
      : null
  }

  if (connection.authMode === 'oauth') {
    return null
  }

  // The agent rides as `?profile=` like every other plugin socket's: a token remote serving several
  // agents otherwise opens this one on its launch profile while `ctx.rest` reaches the focused one.
  const url = new URL(
    `${connection.baseUrl.replace(/^http/, 'ws')}${pluginSocketPathFor(`/api/plugins/${pluginId}${suffix}`, scope.profile)}`
  )

  url.searchParams.set('token', connection.token)

  return url.toString()
}

const scopeKey = (scope: PluginRequestScope) => `${scope.connectionId ?? ''}\n${scope.profile ?? ''}`

/** The plugin WebSocket door — the live twin of `pluginRest`, scoped the same
 *  way: `path` is relative to `/api/plugins/<pluginId>` ('/events' → the
 *  plugin's own event stream). Token-mode backends auth via the same query
 *  credential the app's own sockets use, a local gateway via the native grant
 *  its REST twin uses; OAuth remotes resolve null (callers keep their polling
 *  fallback — every consumer must have one anyway, since a socket can drop).
 *
 *  Auto-reconnects with capped backoff until disposed. A dial that never opens,
 *  or a connection descriptor or grant that can't be resolved yet, keeps
 *  retrying: the browser cannot tell a refused upgrade from a gateway that is
 *  restarting, draining or being re-ensured. It stops after
 *  MAX_REFUSED_PLUGIN_DIALS refusals in a row that do not clear by themselves:
 *  main refusing the grant mint for a permission reason, or a server that
 *  accepts and closes at once. A connection or profile change drops a dial
 *  still resolving for the old scope, closes a socket bound to it, resets the
 *  count and dials for the new scope. */
export function pluginSocket(pluginId: string, path: string, onMessage: (data: unknown) => void): () => void {
  const suffix = pluginPathSuffix('pluginSocket', path)
  const $owner = $pluginOwner

  let socket: null | WebSocket = null
  let disposed = false
  let attempt = 0
  let refused = 0
  let scope = scopeKey(pluginRequestScope())
  // Bumped on every connection or profile change. A lookup, backoff timer or socket started under an
  // older generation belongs to another scope: its result is dropped and never counts as a refusal.
  let generation = 0

  const retry = (dial: number, refusal: boolean) => {
    if (disposed || dial !== generation) {
      return
    }

    refused = refusal ? refused + 1 : refused

    if (refused >= MAX_REFUSED_PLUGIN_DIALS) {
      return
    }

    // Full-jitter exponential backoff: same rationale as the gateway
    // socket reconnect loops — an immediate-retry loop across many
    // desktop clients floods the gateway with connection attempts
    // during a restart.
    window.setTimeout(() => {
      if (dial === generation) {
        void connect()
      }
    }, reconnectBackoffDelayMs(attempt, { baseDelayMs: 500, capMs: 30_000 }))
    attempt += 1
  }

  const connect = async () => {
    const dial = generation
    const stale = () => disposed || dial !== generation

    // No bridge: stay on the polling fallback.
    if (!window.hermesDesktop?.getConnection) {
      return
    }

    const dialScope = pluginRequestScope()
    let connection: HermesConnection

    try {
      connection = await activeConnection(dialScope)
    } catch {
      // The descriptor can't be resolved yet or the lookup timed out (gateway starting, draining,
      // or re-ensured after a stale ticket): a connection failure, like a dial that never opened.
      return retry(dial, false)
    }

    if (stale() || !connection) {
      return
    }

    let target: PluginSocketTarget

    try {
      target = await pluginSocketUrl(connection, pluginId, suffix, dialScope)
    } catch {
      // The local mint or ticket request failed or timed out (owner away, re-ensuring): a connection failure.
      return retry(dial, false)
    }

    if (stale() || !target) {
      return
    }

    if (typeof target === 'object' && 'refused' in target) {
      return retry(dial, true)
    }

    const current = typeof target === 'string' ? new WebSocket(target) : new WebSocket(target.url, target.protocols)
    socket = current
    let openedAt: null | number = null

    current.onopen = () => {
      openedAt = Date.now()
    }

    current.onmessage = event => {
      if (stale()) {
        return
      }

      attempt = 0

      try {
        onMessage(JSON.parse(String(event.data)))
      } catch {
        // Non-JSON frame — plugin streams are JSON by contract; skip it.
      }
    }

    current.onclose = () => {
      if (socket === current) {
        socket = null
      }

      if (stale()) {
        return
      }

      // Only a socket that stayed up resets the ladder. An accept-then-close server
      // (Kanban on an archived board) is up and answering, so it counts as a refusal.
      if (isStableOpen(openedAt)) {
        attempt = 0
        refused = 0
      }

      retry(dial, openedAt !== null && !isStableOpen(openedAt))
    }
  }

  // Another connection or profile is another gateway or another consent. A socket bound to the
  // old scope would show that profile's stream in this view: close it, and dial for the new scope
  // with a fresh count.
  const rescope = () => {
    const next = scopeKey(pluginRequestScope())

    if (next === scope || disposed) {
      return
    }

    scope = next
    generation += 1
    attempt = 0
    refused = 0
    const old = socket
    socket = null
    old?.close()
    void connect()
  }

  const unlisten = [$apiRequestScope.listen(rescope), ...($owner ? [$owner.listen(rescope)] : [])]

  void connect()

  return () => {
    disposed = true
    unlisten.forEach(stop => stop())
    socket?.close()
  }
}
