/**
 * Inbox: finished scheduled-job (cron) runs, newest first, with a backend read
 * state. The gateway is the authority (`inbox.list` / `inbox.read`, profile
 * scoped); these atoms are a cache of the ACTIVE profile's inbox on the active
 * connection.
 *
 * Read state is the backend session-unread watermark, so opening the run
 * anywhere (sidebar, another surface) clears it too; the next refresh shows
 * that. `markInboxItemRead` is the explicit write from the Inbox view:
 * optimistic, rolled back on failure, and a list page that lands mid-write
 * cannot repaint the old value over it.
 *
 * New-result notifications fire only for runs that FINISH after the first list
 * in a scope (the baseline): a run first seen while still running notifies
 * when it completes; nothing replays on launch, reconnect or profile switch.
 */
import { atom } from 'nanostores'

import { INBOX_ROUTE } from '@/app/routes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { changeNoticeOwnerKey, normalizeChangeProfile } from '@/store/change-notice-keys'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { recordIaAction } from '@/store/ia-metrics'
import {
  $changeEventsAvailable,
  $sessionsChangeTick,
  type SessionsChangeNotice,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState, $messagingSessions, $sessions, sessionMatchesStoredId } from '@/store/session'
import { tombstoneRowIds } from '@/store/session-removal'

export interface InboxItem {
  session_id: string
  job_id: string
  job_name: string
  /** Unix seconds. */
  delivered_at: number
  preview: string
  unread: boolean
  running: boolean
}

interface InboxListResponse {
  items: InboxItem[]
  unread_count: number
}

interface InboxReadResponse {
  session_id: string
  unread: boolean
}

// The whole server window: `inbox.list` reads only the newest 200
// runs (`LIST_MAX`, gateway/session_inbox.py) and counts `unread_count` over that same
// window, so asking for all of it keeps every counted unread run listed.
const INBOX_LIST_LIMIT = 200
// A cron run's finish moves state.db several times in a row; one list read
// after the burst settles is enough.
const TICK_COALESCE_MS = 1_500
// Cap back-to-back tick-driven inbox reads during sustained bursts (e.g. many
// unknown subagent ids), while keeping the first cron finish at TICK_COALESCE_MS.
export const INBOX_TICK_MIN_GAP_MS = 5_000
const INBOX_FOCUS_MIN_GAP_MS = 5_000
// Older backends broadcast no change events: poll slowly instead.
const BACKSTOP_POLL_MS = 60_000

export const $inboxItems = atom<InboxItem[]>([])
export const $inboxUnreadCount = atom(0)
/** False until a backend answers `inbox.list`; false again on -32601 (older
 *  backend). Hides the sidebar entry rather than showing a dead page. */
export const $inboxAvailable = atom(false)
/** True once the current scope's first list landed (the page's loading gate). */
export const $inboxLoaded = atom(false)
/** True when the current scope's first list failed (nothing to show yet), so
 *  the page offers Retry instead of loading forever. Cleared by a landed list. */
export const $inboxLoadError = atom(false)

interface ScopeState {
  scope: string
  /** Runs already seen FINISHED in this scope. Null = no baseline yet. */
  settled: null | Set<string>
  /** session_id -> unread value we wrote and have not seen confirmed. */
  pendingWrites: Map<string, boolean>
}

let state: ScopeState = { scope: '', settled: null, pendingWrites: new Map() }
// Only one window per app raises new-result alerts; peers just mirror the list.
let announces = true
let inFlight: null | Promise<void> = null
let rerunRequested = false

interface InboxScope {
  connectionId: null | string
  profile: string
  scope: string
}

function currentScope(): InboxScope {
  const connectionId = $activeConnectionId.get() ?? null
  const profile = $activeGatewayProfile.get()

  return { connectionId, profile, scope: `${connectionId ?? ''}\u0000${profile}` }
}

/** A reply belongs on screen only while its scope is both the cached one and
 *  the one the window is on NOW (a switch may not have re-entered yet). */
function isLive(scope: string): boolean {
  return state.scope === scope && currentScope().scope === scope
}

function enterScope(scope: string): void {
  if (state.scope === scope) {
    return
  }

  state = { scope, settled: null, pendingWrites: new Map() }
  $inboxItems.set([])
  $inboxUnreadCount.set(0)
  $inboxLoaded.set(false)
  $inboxLoadError.set(false)
}

function announce(fresh: InboxItem[]): void {
  if (!announces || !fresh.length) {
    return
  }

  const [first] = fresh
  const single = fresh.length === 1
  const title = single ? first.job_name : translateNow('inbox.newResultsTitle', fresh.length)
  const body = single ? first.preview || translateNow('inbox.noPreview') : translateNow('inbox.newResultsBody')

  notify({ icon: 'inbox', kind: 'info', message: body, title })
  // Global: a cron result belongs to no open chat. Fires only while Hermes is
  // in the background; a click lands on the Inbox page via the activate path.
  dispatchNativeNotification({
    activate: INBOX_ROUTE,
    body,
    global: true,
    kind: 'inbox',
    tag: single ? `inbox:${first.session_id}` : 'inbox',
    title
  })
}

function commit(response: InboxListResponse): void {
  const items = (response.items ?? []).map(item => {
    const written = state.pendingWrites.get(item.session_id)

    if (written === undefined) {
      return item
    }

    if (written === item.unread) {
      state.pendingWrites.delete(item.session_id)
    }

    return { ...item, unread: written }
  })

  let unreadCount = response.unread_count ?? items.filter(item => item.unread).length

  for (const [id, written] of state.pendingWrites) {
    const listed = response.items.find(item => item.session_id === id)

    if (listed && listed.unread !== written) {
      unreadCount += written ? 1 : -1
    }
  }

  const finished = items.filter(item => !item.running)

  if (state.settled) {
    const settled = state.settled

    // The first routine result to land in an Inbox that had none (one alerting window counts it).
    if (announces && settled.size === 0 && finished.length > 0) {
      recordIaAction('ia.first_result.proactive', 'state')
    }

    announce(finished.filter(item => item.unread && !settled.has(item.session_id)))
  }

  state.settled = new Set([...(state.settled ?? []), ...finished.map(item => item.session_id)])
  $inboxItems.set(items)
  $inboxUnreadCount.set(Math.max(0, unreadCount))
  $inboxAvailable.set(true)
  $inboxLoaded.set(true)
  $inboxLoadError.set(false)
}

async function fetchOnce(): Promise<void> {
  const { connectionId, profile, scope } = currentScope()

  enterScope(scope)

  try {
    const response = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
      limit: INBOX_LIST_LIMIT
    })

    if (isLive(scope)) {
      commit(response)
    }
  } catch (error) {
    if (!isLive(scope)) {
      return
    }

    if (isMissingRpcMethod(error)) {
      $inboxAvailable.set(false)
      $inboxItems.set([])
      $inboxUnreadCount.set(0)
    } else if (!$inboxLoaded.get()) {
      $inboxLoadError.set(true)
    }
    // After a landed list a failure is transient: keep it; the next tick retries.
  }
}

/** Fetch the active scope's inbox. Coalesced: calls during an in-flight fetch
 *  collapse into ONE follow-up fetch, so a burst of change ticks costs two
 *  requests at most. */
export function refreshInbox(): Promise<void> {
  if (inFlight) {
    rerunRequested = true

    return inFlight
  }

  inFlight = (async () => {
    try {
      do {
        rerunRequested = false
        await fetchOnce()
      } while (rerunRequested)
    } finally {
      inFlight = null
    }
  })()

  return inFlight
}

function paintUnread(sessionId: string, unread: boolean): boolean {
  const items = $inboxItems.get()
  const index = items.findIndex(item => item.session_id === sessionId)

  if (index === -1 || items[index].unread === unread) {
    return false
  }

  $inboxItems.set(items.map((item, i) => (i === index ? { ...item, unread } : item)))
  $inboxUnreadCount.set(Math.max(0, $inboxUnreadCount.get() + (unread ? 1 : -1)))

  return true
}

/** Mark one run read (or unread): paint now, write `inbox.read`, roll back if
 *  the backend refuses. No-op when the row is unknown or already in that state. */
export async function markInboxItemRead(sessionId: string, read = true): Promise<void> {
  const { connectionId, profile, scope } = currentScope()

  if (state.scope !== scope || !paintUnread(sessionId, !read)) {
    return
  }

  state.pendingWrites.set(sessionId, !read)

  try {
    await requestGatewayForAgent<InboxReadResponse>(connectionId, profile, 'inbox.read', {
      read,
      session_id: sessionId
    })
  } catch (error) {
    if (!isLive(scope)) {
      return
    }

    state.pendingWrites.delete(sessionId)
    paintUnread(sessionId, read)
    throw error
  }
}

/** True unless every changed/deleted session id in a scoped notice is already
 *  known to be a non-cron chat outside `$inboxItems`. Inbox only tracks cron
 *  runs (`gateway/session_inbox.py`), so routine chat/subagent activity need
 *  not call `inbox.list`. Unknown ids, missing `source` (older backends), and
 *  unscoped/full-refresh notices conservatively return `true`. */
const MAX_RECENT_NON_CRON_IDS = 1024
const RECENT_NON_CRON_TTL_MS = 120_000
// Session IDs recently observed to be non-cron (e.g. hidden internal subagents
// or chats optimistically dropped from $sessions right before a delete/archive
// sessions.changed notice arrives). Keeps `noticeMayAffectInbox` from calling
// `inbox.list` on their deletion or repeat subagent bursts. `inboxIds.has(id)`
// still runs first so any active inbox row always triggers a refresh.
const recentNonCronIds = new Map<string, number>()

interface NonCronSessionOwner {
  connectionId?: null | string
  profile?: null | string
}

function recentNonCronKey(owner: NonCronSessionOwner, id: string): string {
  return `${changeNoticeOwnerKey(owner.connectionId, owner.profile || 'default')}\u0000${id}`
}

export function rememberNonCronSessionIds(ids: Iterable<string>, owner: NonCronSessionOwner): void {
  const expiresAt = Date.now() + RECENT_NON_CRON_TTL_MS

  for (const raw of ids) {
    const id = raw?.trim()

    if (!id) {
      continue
    }

    const key = recentNonCronKey(owner, id)
    recentNonCronIds.delete(key)
    recentNonCronIds.set(key, expiresAt)

    if (recentNonCronIds.size > MAX_RECENT_NON_CRON_IDS) {
      const oldest = recentNonCronIds.keys().next().value

      if (oldest !== undefined) {
        recentNonCronIds.delete(oldest)
      }
    }
  }
}

function isRecentNonCronId(id: string, owner: NonCronSessionOwner): boolean {
  const key = recentNonCronKey(owner, id)
  const expiresAt = recentNonCronIds.get(key)

  if (expiresAt === undefined) {
    return false
  }

  if (expiresAt <= Date.now()) {
    recentNonCronIds.delete(key)

    return false
  }

  return true
}

function noticeMayAffectInbox(notice: SessionsChangeNotice, scope: InboxScope): boolean {
  if (notice.fullRefresh || !notice.changes || notice.changes.length === 0) {
    return true
  }

  const targetProfile = normalizeChangeProfile(scope.profile)
  const matching = notice.changes.filter(
    entry =>
      targetProfile === 'all' || targetProfile === '__all__' || normalizeChangeProfile(entry.profile) === targetProfile
  )

  if (matching.length === 0 || matching.some(entry => entry.fullRefresh)) {
    return true
  }

  const candidates = matching.flatMap(entry => {
    const owner: NonCronSessionOwner = {
      connectionId: notice.connectionId ?? scope.connectionId,
      profile: entry.profile
    }

    return [...(entry.sessionIds ?? []), ...(entry.deletedIds ?? [])]
      .filter(Boolean)
      .map(id => ({ id, owner }))
  })

  if (candidates.length === 0) {
    return true
  }

  const inboxIds = new Set($inboxItems.get().map(entry => entry.session_id))
  const knownRows = [...$sessions.get(), ...$messagingSessions.get()]

  for (const { id, owner } of candidates) {
    if (inboxIds.has(id)) {
      return true
    }

    const row = knownRows.find(candidate => sessionMatchesStoredId(candidate, id))

    if (!row) {
      if (isRecentNonCronId(id, owner)) {
        continue
      }

      return true
    }

    if (!row.source || row.source.trim().toLowerCase() === 'cron') {
      return true
    }
  }

  return false
}

/** Keep the inbox live for the window's life: refetch on gateway open and on
 *  scope change, on each (coalesced) `sessions.changed` tick that could touch
 *  an inbox run, and on a slow poll only while the backend cannot push change
 *  events. Call once at boot from each full-shell window; `announce` only in
 *  the one that owns alerts. */
export function watchInbox({ announce: raiseAlerts = true }: { announce?: boolean } = {}): () => void {
  announces = raiseAlerts
  let tickTimer: null | ReturnType<typeof setTimeout> = null
  let pollTimer: null | ReturnType<typeof setInterval> = null
  let lastTickRefreshAt = -Infinity
  let lastReturnRefreshAt = -Infinity

  const open = () => $gatewayState.get() === 'open'

  const refreshIfOpen = () => {
    if (open()) {
      void refreshInbox()
    }
  }

  const syncPoll = () => {
    if (pollTimer !== null) {
      clearInterval(pollTimer)
      pollTimer = null
    }

    if (open() && !$changeEventsAvailable.get()) {
      pollTimer = setInterval(refreshIfOpen, BACKSTOP_POLL_MS)
    }
  }

  const onTick = (tick: number) => {
    const scope = currentScope()
    const notice = sessionsChangeNoticeForTick(tick)

    if (!sessionsNoticeMatchesOwner(notice, scope.connectionId, scope.profile)) {
      return
    }

    if (!noticeMayAffectInbox(notice, scope)) {
      return
    }

    if (tickTimer === null) {
      const since = Date.now() - lastTickRefreshAt
      const delay = Math.max(TICK_COALESCE_MS, INBOX_TICK_MIN_GAP_MS - since)
      tickTimer = setTimeout(() => {
        tickTimer = null
        lastTickRefreshAt = Date.now()
        refreshIfOpen()
      }, delay)
    }
  }

  const onScopeOrState = () => {
    // Drop the old scope's cache now, socket open or not: an in-flight reply
    // for it then fails the scope check instead of painting or announcing.
    enterScope(currentScope().scope)
    syncPoll()

    if (open()) {
      lastReturnRefreshAt = Date.now()
      void refreshInbox()
    }
  }

  const unsubscribers = [
    $gatewayState.listen(onScopeOrState),
    $activeGatewayProfile.listen(onScopeOrState),
    $activeConnectionId.listen(onScopeOrState),
    $changeEventsAvailable.listen(syncPoll),
    $sessionsChangeTick.listen(onTick)
  ]

  const onReturn = () => {
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
      return
    }

    const now = Date.now()

    if (now - lastReturnRefreshAt < INBOX_FOCUS_MIN_GAP_MS) {
      return
    }

    lastReturnRefreshAt = now
    refreshIfOpen()
  }

  const onPowerResume = () => {
    lastReturnRefreshAt = Date.now()
    refreshIfOpen()
  }

  type TrackableSessionRow = Parameters<typeof tombstoneRowIds>[0] & {
    connection_id?: null | string
    profile?: null | string
    source?: null | string
  }

  const trackRemovedNonCron = (slice: {
    get: () => ReadonlyArray<TrackableSessionRow>
    listen: (fn: (rows: ReadonlyArray<TrackableSessionRow>) => void) => () => void
  }) => {
    const collect = (rows: ReadonlyArray<TrackableSessionRow>) => {
      const map = new Map<string, { id: string; owner: NonCronSessionOwner }>()

      for (const row of rows) {
        if (!row.id || !row.source || row.source.trim().toLowerCase() === 'cron') {
          continue
        }

        const owner: NonCronSessionOwner = {
          connectionId: row.connection_id?.trim() || currentScope().connectionId,
          profile: row.profile
        }

        for (const id of tombstoneRowIds(row)) {
          if (id) {
            map.set(recentNonCronKey(owner, id), { id, owner })
          }
        }
      }

      return map
    }

    let prev = collect(slice.get())

    return slice.listen(nextRows => {
      const next = collect(nextRows)

      for (const [key, entry] of prev) {
        if (!next.has(key)) {
          rememberNonCronSessionIds([entry.id], entry.owner)
        }
      }

      prev = next
    })
  }

  let stopPower: (() => void) | undefined
  const stopSessionsTrack = trackRemovedNonCron($sessions)
  const stopMessagingTrack = trackRemovedNonCron($messagingSessions)

  if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    window.addEventListener('focus', onReturn)
    document.addEventListener('visibilitychange', onReturn)
    stopPower = window.hermesDesktop?.onPowerResume?.(onPowerResume)
  }

  onScopeOrState()

  return () => {
    stopSessionsTrack()
    stopMessagingTrack()
    unsubscribers.forEach(unsubscribe => unsubscribe())

    if (typeof window !== 'undefined' && typeof document !== 'undefined') {
      window.removeEventListener('focus', onReturn)
      document.removeEventListener('visibilitychange', onReturn)
      stopPower?.()
    }

    if (tickTimer !== null) {
      clearTimeout(tickTimer)
    }

    if (pollTimer !== null) {
      clearInterval(pollTimer)
    }
  }
}

/** @internal Tests: forget scope, baseline and in-flight bookkeeping. */
export function _resetInboxForTests(): void {
  state = { scope: '', settled: null, pendingWrites: new Map() }
  inFlight = null
  rerunRequested = false
  announces = true
  $inboxItems.set([])
  $inboxUnreadCount.set(0)
  $inboxAvailable.set(false)
  $inboxLoaded.set(false)
  $inboxLoadError.set(false)
  recentNonCronIds.clear()
}
