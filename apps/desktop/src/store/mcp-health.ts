/**
 * Background MCP health checker. On gateway connect — and every 30 minutes
 * after — read the ACTIVE profile's MCP runtime state and nudge the user when
 * a server needs re-authentication (expired OAuth token) or a REMOTE server is
 * failing: on the transition, then at most once a day while it stays broken,
 * with a one-click path to the MCP page and a Disable button for servers the
 * user no longer wants.
 *
 * The sweep never connects to anything. It reads `mcp.servers.status`, the
 * backend's cached view of the connections its agents actually use. A probe of
 * its own (a fresh connect + list_tools) raced the backend's startup connects
 * into false failures (#133155), evicted single-session hosts' live session
 * (#89576) and could open an OAuth consent tab unattended (#142406).
 *
 * Local servers (stdio, or a loopback URL) are never nagged about. They are
 * usually hosted by an app that comes and goes (an editor's built-in MCP
 * server only answers while the editor runs), and the backend re-probes a
 * parked server on its own, so tools come back once the app is open again.
 * Their state stays visible on the MCP page.
 */

import type { McpServersStatusResult } from '@hermes/shared'

import { $apiRequestScope } from '@/api/client'
import { getHermesConfigRecord, setMcpServerEnabled } from '@/hermes'
import { translateNow } from '@/i18n'
import { isLoopbackPreviewUrl } from '@/lib/local-preview'
import { getServers, type McpServerEntry, serverEnabled } from '@/lib/mcp-servers'
import { persistString, storedString } from '@/lib/storage'
import { requestGatewayForAgent } from '@/store/gateway'
import {
  getMcpServerLogosForOwner,
  type McpServerLogoInfo,
  mcpServerLogoKey,
  mcpServerLogoOwnerKey,
  setMcpServerLogosForOwner
} from '@/store/mcp-server-logos'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $gatewayState } from '@/store/session'

// A constant, not a config knob: the sweep is one cached-state read, and the
// notification is transition-gated below, so there is nothing to tune.
const CHECK_INTERVAL_MS = 30 * 60_000
const STATUS_TIMEOUT_MS = 15_000
const SETTLE_RETRY_MS = 3_000
const MAX_SETTLE_RETRIES = 4

/** `offline` = a local server that is not answering; it never notifies. */
export type McpHealthStatus = 'error' | 'needs-auth' | 'offline' | 'ok'

/**
 * The notify decision, as a pure state machine: nudge on a TRANSITION into a
 * bad state — never for ok. An unknown previous state (first sweep of the
 * session) notifies only when its persisted cooldown is absent or elapsed,
 * so an expired token discovered at launch is still surfaced without
 * re-notifying after a renderer restart.
 *
 * A server that STAYS broken is nudged again once the daily snooze lapses:
 * a dead OAuth token is a standing problem the user has to act on (sign in
 * again, or disable the server), and a one-shot toast they closed on Monday
 * is forgotten by Wednesday. `snoozedUntil` is the persisted per-server
 * cooldown (set when a toast is shown); the recheck path re-nudges only past
 * it, so an unchanged bad state costs at most one toast per day.
 */
export function shouldNotify(
  previous: McpHealthStatus | null,
  next: McpHealthStatus,
  snoozedUntil: number,
  now: number
): boolean {
  if (next !== 'error' && next !== 'needs-auth') {
    return false
  }

  // A renderer restart clears transition memory but not the per-server
  // cooldown. Treat that first sweep as a recheck: an active persisted snooze
  // must still suppress the toast, while an unset or elapsed snooze may nudge.
  if (previous === null) {
    return now >= snoozedUntil
  }

  return previous !== next || now >= snoozedUntil
}

/** Local = runs next to the backend: a spawned command or a loopback URL. */
export const isLocalMcpServer = (server: McpServerEntry): boolean =>
  typeof server.url !== 'string' || isLoopbackPreviewUrl(server.url)

type RuntimeRow = McpServersStatusResult['servers'][number]

/** One status row → health. Only a FAILED connect is unhealthy; connecting,
 *  lazy and never-tried servers have nothing to report yet. */
export function healthOf(row: RuntimeRow, server: McpServerEntry): McpHealthStatus {
  if (row.needs_auth) {
    return 'needs-auth'
  }

  if (row.status !== 'failed') {
    return 'ok'
  }

  return isLocalMcpServer(server) ? 'offline' : 'error'
}

// Same time-based snooze the update/skew toasts use (store/updates.ts): a
// shown toast arms a 24h cooldown for that (profile, server), persisted so an
// app restart does not re-nudge before the day is up.
const SNOOZE_KEY_PREFIX = 'hermes:mcp-health-snooze-until:'
const SNOOZE_MS = 24 * 60 * 60 * 1000

function snoozedUntil(key: string): number {
  const until = Number(storedString(SNOOZE_KEY_PREFIX + key) || 0)

  return Number.isFinite(until) ? until : 0
}

function snooze(key: string): void {
  persistString(SNOOZE_KEY_PREFIX + key, String(Date.now() + SNOOZE_MS))
}

// Last-known status per (source, server) — the transition memory. Keyed by
// connection + profile so one backend's broken server can't mute or trigger
// another's (AGENTS.md scope-in-key).
const lastStatus = new Map<string, McpHealthStatus>()

let started = false
let timer: ReturnType<typeof setInterval> | null = null
let settleTimer: ReturnType<typeof setTimeout> | null = null
let settleRetries = 0
// Bumped on a profile or connection switch; in-flight sweeps compare and bail
// so a slow read from source A can't record (or notify) into source B's state.
let sweepEpoch = 0
// At most one sweep runs and one follow-up is remembered. Reconnect storms
// still request a fresh pass, but cannot append an unbounded backlog.
let sweepInFlight: Promise<void> | null = null
let sweepQueued = false
let offGatewayState: (() => void) | null = null
let offProfile: (() => void) | null = null
let offConnection: (() => void) | null = null

function openMcpServerPage(name: string): void {
  window.location.hash = `#/capabilities?tab=connectors&server=${encodeURIComponent(name)}`
}

// "Disable" from the toast: `enabled: false` in config.yaml (the server stays
// listed on the MCP page for a later re-enable). The backend follows the edit
// on its own — the gateway's config reconcile and the serve backend's next
// reload both drop a disabled server — so no reload RPC is issued here.
async function disableServer(sourceKey: string, name: string): Promise<void> {
  try {
    await setMcpServerEnabled(name, false)
    lastStatus.delete(`${sourceKey}::${name}`)
    notify({
      kind: 'success',
      message: translateNow('notifications.mcp.disabledMessage', name)
    })
  } catch (err) {
    notifyError(err, translateNow('notifications.mcp.disableFailed', name))
  }
}

function recordResult(sourceKey: string, name: string, status: McpHealthStatus): void {
  const key = `${sourceKey}::${name}`
  const previous = lastStatus.get(key) ?? null
  lastStatus.set(key, status)

  if (!shouldNotify(previous, status, snoozedUntil(key), Date.now())) {
    return
  }

  snooze(key)

  const needsAuth = status === 'needs-auth'

  notify({
    action: {
      label: translateNow(needsAuth ? 'notifications.mcp.signIn' : 'notifications.mcp.view'),
      onClick: () => openMcpServerPage(name)
    },
    id: `mcp-health-${key}`,
    kind: 'warning',
    message: translateNow(needsAuth ? 'notifications.mcp.needsAuthMessage' : 'notifications.mcp.errorMessage', name),
    secondaryAction: {
      label: translateNow('notifications.mcp.disable'),
      onClick: () => void disableServer(sourceKey, name)
    },
    title: translateNow(needsAuth ? 'notifications.mcp.needsAuthTitle' : 'notifications.mcp.errorTitle')
  })
}

function trimNonEmpty(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

function indexLogosByKey(byName: ReadonlyMap<string, McpServerLogoInfo>): Record<string, McpServerLogoInfo> {
  const next: Record<string, McpServerLogoInfo> = {}
  const seenKeys = new Map<string, string>()
  const collidingKeys = new Set<string>()

  for (const [name, entry] of byName) {
    const key = mcpServerLogoKey(name)

    if (!key) {
      continue
    }

    const prevName = seenKeys.get(key)

    if (prevName && prevName !== name) {
      collidingKeys.add(key)
      delete next[key]

      continue
    }

    seenKeys.set(key, name)

    if (!collidingKeys.has(key) && (entry.url || entry.iconUrl || entry.iconUrlDark)) {
      next[key] = entry
    }
  }

  return next
}

function buildServerLogoMap(
  servers: Readonly<Record<string, { url?: unknown }>>,
  rows?: readonly RuntimeRow[],
  existing?: Readonly<Record<string, McpServerLogoInfo>>
): Record<string, McpServerLogoInfo> {
  const byName = new Map<string, McpServerLogoInfo>()

  for (const [name, server] of Object.entries(servers)) {
    const url = trimNonEmpty(server.url)
    const prev = !rows ? existing?.[mcpServerLogoKey(name)] : undefined
    const kept = prev && prev.url === url ? prev : undefined

    byName.set(name, {
      ...(kept?.iconUrl ? { iconUrl: kept.iconUrl } : {}),
      ...(kept?.iconUrlDark ? { iconUrlDark: kept.iconUrlDark } : {}),
      ...(url ? { url } : {})
    })
  }

  for (const row of rows ?? []) {
    const iconUrl = trimNonEmpty(row.icon_url)
    const iconUrlDark = trimNonEmpty(row.icon_url_dark)

    if (iconUrl || iconUrlDark) {
      byName.set(row.name, { ...byName.get(row.name), iconUrl, iconUrlDark })
    }
  }

  const indexed = indexLogosByKey(byName)

  if (!rows && existing) {
    // Preserve runtime/plugin-only advertised icons (entries with no native config URL)
    // when `mcp.servers.status` fails or native config is saved without a fresh status read.
    for (const [key, prev] of Object.entries(existing)) {
      if (!(key in indexed) && !prev.url && (prev.iconUrl || prev.iconUrlDark)) {
        indexed[key] = prev
      }
    }
  }

  return indexed
}

function clearSettleTimer(): void {
  settleRetries = 0

  if (settleTimer !== null) {
    clearTimeout(settleTimer)
    settleTimer = null
  }
}

function scheduleSettleRetry(epoch: number, hasPendingDiscovery: boolean): void {
  if (!hasPendingDiscovery) {
    settleRetries = 0

    return
  }

  if (settleRetries >= MAX_SETTLE_RETRIES || settleTimer !== null) {
    return
  }

  settleRetries += 1
  settleTimer = setTimeout(() => {
    settleTimer = null

    if (epoch === sweepEpoch && $gatewayState.get() === 'open') {
      queueSweep()
    }
  }, SETTLE_RETRY_MS)
}
async function sweep(): Promise<void> {
  const epoch = sweepEpoch
  // Both reads go to ONE source: the config and the runtime status must come
  // from the same (connection, profile), or a same-named profile on another
  // gateway answers for this one.
  const connectionId = $apiRequestScope.get().connectionId
  const profileKey = normalizeProfileKey($activeGatewayProfile.get())
  // The local pool keeps the bare profile key, so existing snoozes still apply.
  const sourceKey = connectionId ? `${connectionId}::${profileKey}` : profileKey

  const [configResult, statusResult] = await Promise.allSettled([
    getHermesConfigRecord(connectionId ? { connectionId, profile: profileKey } : undefined),
    requestGatewayForAgent<McpServersStatusResult>(
      connectionId,
      profileKey,
      'mcp.servers.status',
      {},
      STATUS_TIMEOUT_MS
    )
  ])

  if (epoch !== sweepEpoch || $gatewayState.get() !== 'open') {
    return
  }

  if (configResult.status !== 'fulfilled') {
    return
  }

  // getServers drops non-object entries (a bare `name:` in config.yaml parses
  // as `null`), so the lookups below never read off a null entry.
  const servers = getServers(configResult.value)
  const logoMap =
    statusResult.status === 'fulfilled'
      ? buildServerLogoMap(servers, statusResult.value.servers)
      : buildServerLogoMap(servers, undefined, getMcpServerLogosForOwner(sourceKey))

  setMcpServerLogosForOwner(sourceKey, logoMap)

  if (statusResult.status !== 'fulfilled') {
    // Backend too old to report MCP runtime state, or status RPC timed out —
    // configured URLs and previously accepted icons are preserved above; health
    // checks retry next tick.
    return
  }

  let hasPendingDiscovery = false

  for (const row of statusResult.value.servers) {
    const pending = !row.disabled && (row.status === 'connecting' || row.status === 'configured')

    if (pending) {
      hasPendingDiscovery = true
    }

    const server = servers[row.name]

    if (server && serverEnabled(server)) {
      // Pending discovery is not a settled healthy result — recording `ok` here
      // would turn a snoozed broken server into a false `ok -> error` transition
      // when the 3s settle retry sees `failed`.
      if (!pending || row.needs_auth) {
        recordResult(sourceKey, row.name, healthOf(row, server))
      }
    }
  }

  // Boot MCP discovery can still be connecting when the first sweep runs; a
  // short bounded follow-up picks up newly-connected servers' advertised icons
  // and health without waiting for the 30-minute timer.
  scheduleSettleRetry(epoch, hasPendingDiscovery)
}

/** Update cached MCP logo URLs immediately after a settings save so chat rows
 *  reflect edited/removed servers without waiting for the 30-minute timer. */
export function syncMcpServerConfigLogos(
  servers: Readonly<Record<string, { url?: unknown }>>,
  scope?: null | string | { connectionId?: null | string; profile?: null | string }
): void {
  const scopedConnection = typeof scope === 'object' && scope ? scope.connectionId : undefined
  const scopedProfile = typeof scope === 'string' ? scope : scope?.profile
  const connectionId = scopedConnection !== undefined ? scopedConnection : $apiRequestScope.get().connectionId
  const profileKey = normalizeProfileKey(scopedProfile ?? $activeGatewayProfile.get())
  const ownerKey = mcpServerLogoOwnerKey(connectionId, profileKey)

  sweepEpoch += 1
  clearSettleTimer()
  setMcpServerLogosForOwner(ownerKey, buildServerLogoMap(servers, undefined, getMcpServerLogosForOwner(ownerKey)))
}

/** Trigger an immediate background sweep when the gateway is open (e.g. after MCP reload). */
export function refreshMcpHealth(): void {
  if ($gatewayState.get() === 'open') {
    queueSweep()
  }
}

function queueSweep(): void {
  if (sweepInFlight) {
    sweepQueued = true

    return
  }

  sweepInFlight = sweep()

  const settled = () => {
    sweepInFlight = null

    if (sweepQueued) {
      sweepQueued = false
      queueSweep()
    }
  }

  sweepInFlight.then(settled, settled)
}

function arm(): void {
  if (timer !== null) {
    return
  }

  queueSweep()
  timer = setInterval(queueSweep, CHECK_INTERVAL_MS)
}

function disarm(): void {
  sweepQueued = false
  settleRetries = 0

  if (settleTimer !== null) {
    clearTimeout(settleTimer)
    settleTimer = null
  }

  if (timer !== null) {
    clearInterval(timer)
    timer = null
  }
}

/** Wire the background checker to gateway/profile state. Idempotent. */
export function startMcpHealthChecker(): void {
  if (started || typeof window === 'undefined') {
    return
  }

  started = true

  // Never check while the gateway is disconnected: the timer only exists
  // while the active socket is open, and rearms on reconnect.
  offGatewayState = $gatewayState.subscribe((state: string) => {
    if (state === 'open') {
      arm()
    } else {
      disarm()
    }
  })

  // Profile switch: invalidate in-flight sweeps, drop the timer, and re-arm
  // for the new profile (fresh immediate sweep + fresh interval) if its
  // gateway is connected. lastStatus and the snooze keys are profile-keyed,
  // so no wipe is needed — profile A's transition memory stays intact for
  // when the user switches back.
  const rearm = () => {
    sweepEpoch += 1
    disarm()

    if ($gatewayState.get() === 'open') {
      arm()
    }
  }

  offProfile = $activeGatewayProfile.listen(rearm)
  let observedConnection = $apiRequestScope.get().connectionId

  offConnection = $apiRequestScope.listen(({ connectionId }) => {
    if (connectionId !== observedConnection) {
      observedConnection = connectionId
      rearm()
    }
  })
}

export function stopMcpHealthChecker(): void {
  disarm()
  sweepEpoch += 1
  offGatewayState?.()
  offGatewayState = null
  offProfile?.()
  offProfile = null
  offConnection?.()
  offConnection = null
  started = false
}
