import type { AwarenessAccountStatus, AwarenessPerson, AwarenessStatusResult } from '@hermes/shared'
import { map } from 'nanostores'

import type { ProfileScope } from '@/hermes'
import { activeGatewayConnectionId } from '@/store/gateway'
import { normalizeProfileKey } from '@/store/profile'

import type { ConnectorCardModel, ConnectorWayHosted } from '../types'

import { awarenessStatus, ConnectorRpcError, setAwarenessWatch } from './rpc'

/**
 * Awareness for one profile: which accounts Hermes may watch (the switch on each app's page) and
 * what watching did (the Awareness panel). Every value is the backend's own answer — the CLI's
 * consent path and `hermes awareness status` — re-read after each write, never a local guess.
 */
export interface AwarenessState {
  error: null | string
  loading: boolean
  /** Watch targets whose switch write is in flight. */
  pending: readonly string[]
  status: AwarenessStatusResult | null
  /**
   * What the Portal answered this window's own stops, by watch target: `cleanup_pending` (it ended
   * the watch, the app's cleanup still runs) is told once and kept nowhere else. A later watch on
   * the same target clears it.
   */
  stops: Readonly<Record<string, 'cleanup_pending'>>
}

export type AwarenessWrite = { ok: false; message: string } | { ok: true; warning: null | string }

const EMPTY: AwarenessState = { error: null, loading: false, pending: [], status: null, stops: {} }

export const $awareness = map<Record<string, AwarenessState>>({})

// A bare profile name rides the active connection, like every other connector read.
export function awarenessKey(scope: ProfileScope): string {
  if (scope instanceof Object) {
    return `${(scope.connectionId ?? '').trim() || 'local'}::${normalizeProfileKey(scope.profile)}`
  }

  return `${activeGatewayConnectionId() ?? 'local'}::${normalizeProfileKey(scope)}`
}

export const awarenessFor = (all: Readonly<Record<string, AwarenessState>>, scope: ProfileScope): AwarenessState =>
  all[awarenessKey(scope)] ?? EMPTY

function patch(scope: ProfileScope, change: Partial<AwarenessState>): void {
  const key = awarenessKey(scope)

  $awareness.setKey(key, { ...($awareness.get()[key] ?? EMPTY), ...change })
}

const messageOf = (cause: unknown): string => (cause instanceof Error ? cause.message : String(cause))

/** A backend without watching (one that predates it) answers the method as unknown. */
const isUnknownMethod = (cause: unknown) => cause instanceof ConnectorRpcError && cause.code === -32601

/** Only a reply shaped like `awareness.status` drives the switch and the panel; anything else hides them. */
function asStatus(reply: unknown): AwarenessStatusResult | null {
  const status = reply as Partial<AwarenessStatusResult> | null

  return status &&
    Array.isArray(status.accounts) &&
    typeof status.quiet_start === 'string' &&
    typeof status.quiet_end === 'string' &&
    typeof status.digest_at === 'string'
    ? (status as AwarenessStatusResult)
    : null
}

export async function refreshAwareness(scope: ProfileScope): Promise<void> {
  patch(scope, { loading: true })

  try {
    patch(scope, { error: null, loading: false, status: asStatus(await awarenessStatus(scope)) })
  } catch (cause) {
    patch(
      scope,
      isUnknownMethod(cause)
        ? { error: null, loading: false, status: null }
        : { error: messageOf(cause), loading: false }
    )
  }
}

/** How often the Awareness panel re-reads status while it is on screen. */
export const AWARENESS_POLL_MS = 30_000

/**
 * Keeps `scope`'s numbers current while the page is visible: the watchers and the awareness tick run
 * in the background and the gateway emits no event for them, so the panel polls. Stops while the
 * window is hidden and re-reads at once when it comes back. Returns the stop function.
 */
export function pollAwareness(
  scope: ProfileScope,
  doc: Document = window.document,
  intervalMs = AWARENESS_POLL_MS
): () => void {
  let timer: null | ReturnType<typeof setInterval> = null

  const stop = () => {
    if (timer !== null) {
      clearInterval(timer)
      timer = null
    }
  }

  const start = () => {
    timer ??= setInterval(() => void refreshAwareness(scope), intervalMs)
  }

  const onVisibility = () => {
    if (doc.hidden) {
      stop()

      return
    }

    void refreshAwareness(scope)
    start()
  }

  doc.addEventListener('visibilitychange', onVisibility)

  if (!doc.hidden) {
    start()
  }

  return () => {
    stop()
    doc.removeEventListener('visibilitychange', onVisibility)
  }
}

/** Turns watching of `target` (an `awareness.watch.set` account spelling) on or off, then re-reads. */
export async function setWatching(scope: ProfileScope, target: string, on: boolean): Promise<AwarenessWrite> {
  const pending = awarenessFor($awareness.get(), scope).pending

  if (pending.includes(target)) {
    return { message: 'busy', ok: false }
  }

  patch(scope, { pending: [...pending, target] })

  try {
    const result = await setAwarenessWatch(scope, target, on)
    const { [target]: _cleared, ...stops } = awarenessFor($awareness.get(), scope).stops

    patch(scope, {
      stops: !on && result.portal === 'cleanup_pending' ? { ...stops, [target]: 'cleanup_pending' } : stops
    })

    return { ok: true, warning: result.warning ?? null }
  } catch (cause) {
    return { message: messageOf(cause), ok: false }
  } finally {
    patch(scope, { pending: awarenessFor($awareness.get(), scope).pending.filter(item => item !== target) })
    await refreshAwareness(scope)
  }
}

/** One account the switch can watch: a hosted account by its connection, or a local MCP server. */
export type WatchTarget =
  | { alias: null | string; app: string; connectionId: string; kind: 'hosted'; name: string }
  | { kind: 'mcp'; name: string; server: string }

/** The account spelling `awareness.watch.set` takes to turn this target on. */
export const watchOnSpelling = (target: WatchTarget): string =>
  target.kind === 'mcp' ? `mcp:${target.server}` : `${target.app}@${target.connectionId}`

/**
 * The watched entry that covers `target`, matched the way `hermes connectors accounts` marks a
 * row watched: an id-keyed entry by its connection only, a name-keyed one by its name (or the app
 * alone, for an app's only account).
 */
export function watchedEntry(
  status: AwarenessStatusResult | null,
  target: WatchTarget
): AwarenessAccountStatus | undefined {
  const entries = status?.accounts ?? []

  if (target.kind === 'mcp') {
    return entries.find(entry => entry.key === `mcp:${target.server}`)
  }

  return (
    entries.find(entry => entry.connection_id === target.connectionId) ??
    entries.find(
      entry =>
        !entry.connection_id &&
        entry.app === target.app &&
        (entry.label === target.app || (target.alias !== null && entry.label === `${target.app}/${target.alias}`))
    )
  )
}

/**
 * Whether a watched hosted sign-in is gone: its app is no longer connected, or the app's loaded
 * accounts no longer include its connection (a reconnect minted a new id). Unknown (accounts not
 * loaded yet) reads as not stale, so nothing is claimed before the list is known.
 */
export function isStaleSignIn(entry: AwarenessAccountStatus, cards: readonly ConnectorCardModel[]): boolean {
  return staleAgainst(entry, cards.find(card => card.slug === entry.app)?.ways.hosted)
}

/** `isStaleSignIn` against one app's hosted way (its connection and the accounts it lists). */
export function staleAgainst(
  entry: AwarenessAccountStatus,
  hosted: null | Pick<ConnectorWayHosted, 'accounts' | 'connected'> | undefined
): boolean {
  if (!entry.connection_id || !entry.app || !hosted) {
    return false
  }

  if (hosted.connected === false) {
    return true
  }

  const live = hosted.accounts.filter(account => !account.disabled)

  return live.length > 0 && !live.some(account => account.connection_id === entry.connection_id)
}

/** What the user calls a watched account: its app's name as the Connections page shows it, never the raw key. */
export function watchedDisplayName(entry: AwarenessAccountStatus, cards: readonly ConnectorCardModel[]): string {
  if (entry.mcp_server) {
    return (
      cards.find(card => card.plugin === undefined && card.ways.local?.serverName === entry.mcp_server)?.name ??
      entry.mcp_server
    )
  }

  const app = cards.find(card => card.slug === entry.app)?.name ?? entry.app ?? entry.label
  const alias = entry.label.includes('/') ? entry.label.slice(entry.label.indexOf('/') + 1) : null

  return alias ? `${app} (${alias})` : app
}

const DOLLARS = new Intl.NumberFormat('en-US', {
  currency: 'USD',
  maximumFractionDigits: 2,
  minimumFractionDigits: 2,
  style: 'currency'
})

/** Today's cost: two decimals, or `underCent` for a positive amount below one cent. */
export const formatCostToday = (usd: number, underCent: string): string =>
  usd > 0 && usd < 0.01 ? underCent : DOLLARS.format(usd)

/** ``HH:MM`` as the locale writes a time of day, minutes only when they are not zero ("11pm", "23:00"). */
export function formatClock(hhmm: string, locale: string): string {
  const [hours, minutes] = hhmm.split(':').map(Number)
  const at = new Date(2000, 0, 1, hours, minutes)

  return new Intl.DateTimeFormat(locale, { hour: 'numeric', minute: minutes ? '2-digit' : undefined }).format(at)
}

/** Why Hermes treats ``person`` as important, in the user's language (backend codes, else its English). */
export function personReason(
  person: AwarenessPerson,
  copy: { joinReasons: (first: string, second?: string) => string; reasons: Record<string, (sent: number) => string> }
): string {
  const known = (person.reasons ?? []).flatMap(code =>
    copy.reasons[code] ? [copy.reasons[code](person.sent ?? 0)] : []
  )

  return known.length > 0 ? copy.joinReasons(known[0], known[1]) : person.reason
}
