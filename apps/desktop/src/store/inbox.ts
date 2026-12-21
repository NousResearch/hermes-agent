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
 *
 * Two kinds of row. A `run` is the active profile's cron run session (opened
 * as its own session). A `message` is a message a profile posted into an
 * ongoing chat: main Hermes's awareness wakes and digests, a bot's routine
 * results (`cron/inbox_messages.py`). Messages are gathered from EVERY profile
 * on the connection, so the Inbox is one index of what is waiting across the
 * user's bots; each carries the profile it came from. An older backend refuses
 * `kinds` (unknown param), and then the Inbox lists runs exactly as before.
 */
import { atom } from 'nanostores'

import { INBOX_ROUTE } from '@/app/routes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { recordIaAction } from '@/store/ia-metrics'
import {
  $changeEventsAvailable,
  $sessionsChangeTick,
  sessionsChangeNoticeForTick,
  sessionsNoticeMatchesOwner
} from '@/store/live-sync'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $gatewayState } from '@/store/session'

export interface InboxItem {
  session_id: string
  job_id: string
  job_name: string
  /** Unix seconds. */
  delivered_at: number
  preview: string
  unread: boolean
  running: boolean
  /** Absent from an older backend: a run. */
  kind?: 'message' | 'run'
  /** A message row's own id (what `inbox.read` marks). */
  record_id?: null | string
  /** The message's row in the chat's live tip; null once it is gone. */
  message_id?: null | number
  chat_title?: null | string
  headline?: null | string
  source?: null | string
  /** Why it mattered, in triage's words, when the message was about one recorded reason (else absent). */
  reason?: null | string
  /** The profile the row came from (set here, not by the backend). */
  profile?: string
}

/** One row's identity across profiles: a run by its session, a message by its profile and record. */
export function inboxItemKey(item: InboxItem): string {
  return item.kind === 'message' ? `message:${item.profile ?? ''}:${item.record_id ?? ''}` : item.session_id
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
  /** inboxItemKey -> unread value we wrote and have not seen confirmed. */
  pendingWrites: Map<string, boolean>
  /** False once this scope's backend refused `kinds` (it lists runs only). */
  messages: boolean
}

let state: ScopeState = { scope: '', settled: null, pendingWrites: new Map(), messages: true }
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

  state = { scope, settled: null, pendingWrites: new Map(), messages: true }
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
  const title = single ? first.headline || first.job_name : translateNow('inbox.newResultsTitle', fresh.length)
  const body = single
    ? (first.kind === 'message' ? first.source : first.preview) || translateNow('inbox.noPreview')
    : translateNow('inbox.newResultsBody')

  notify({ icon: 'inbox', kind: 'info', message: body, title })
  // Global: a cron result belongs to no open chat. Fires only while Hermes is
  // in the background; a click lands on the Inbox page via the activate path.
  dispatchNativeNotification({
    activate: INBOX_ROUTE,
    body,
    global: true,
    kind: 'inbox',
    tag: single ? `inbox:${inboxItemKey(first)}` : 'inbox',
    title
  })
}

function commit(response: InboxListResponse): void {
  const listedItems = response.items ?? []

  const items = listedItems.map(item => {
    const key = inboxItemKey(item)
    const written = state.pendingWrites.get(key)

    if (written === undefined) {
      return item
    }

    if (written === item.unread) {
      state.pendingWrites.delete(key)
    }

    return { ...item, unread: written }
  })

  let unreadCount = response.unread_count ?? items.filter(item => item.unread).length

  for (const [key, written] of state.pendingWrites) {
    const listed = listedItems.find(item => inboxItemKey(item) === key)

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

    announce(finished.filter(item => item.unread && !settled.has(inboxItemKey(item))))
  }

  state.settled = new Set([...(state.settled ?? []), ...finished.map(inboxItemKey)])
  $inboxItems.set(items)
  $inboxUnreadCount.set(Math.max(0, unreadCount))
  $inboxAvailable.set(true)
  $inboxLoaded.set(true)
  $inboxLoadError.set(false)
}

function isInvalidParams(error: unknown): boolean {
  const { code, message } = (error ?? {}) as { code?: unknown; message?: unknown }

  return code === 4001 || code === -32602 || (typeof message === 'string' && /invalid_params/.test(message))
}

/** The active profile's runs and messages; an older backend (no `kinds`) its runs only. */
async function listActive(connectionId: null | string, profile: string): Promise<InboxListResponse> {
  if (state.messages) {
    try {
      const response = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
        kinds: ['run', 'message'],
        limit: INBOX_LIST_LIMIT
      })

      return {
        ...response,
        items: (response.items ?? []).map(item => (item.kind === 'message' ? { ...item, profile } : item))
      }
    } catch (error) {
      if (!isInvalidParams(error)) {
        throw error
      }

      state.messages = false
    }
  }

  return requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', { limit: INBOX_LIST_LIMIT })
}

function otherProfiles(active: string): string[] {
  return $profiles
    .get()
    .map(info => info.name)
    .filter(name => name && name !== active)
}

function rosterKey(): string {
  return $profiles
    .get()
    .map(info => info.name)
    .sort()
    .join('\u0000')
}

/** Every other profile's messages (its runs stay its own Inbox's). One that fails is skipped. */
async function listOthers(connectionId: null | string, active: string): Promise<InboxListResponse> {
  const others = otherProfiles(active)

  const lists = await Promise.all(
    others.map(name =>
      requestGatewayForAgent<InboxListResponse>(connectionId, name, 'inbox.list', {
        kinds: ['message'],
        // The same window its unread_count is counted over, so every counted unread is listed.
        limit: INBOX_LIST_LIMIT
      }).then(
        response => ({ ...response, items: (response.items ?? []).map(item => ({ ...item, profile: name })) }),
        () => ({ items: [], unread_count: 0 })
      )
    )
  )

  return {
    items: lists.flatMap(list => list.items),
    unread_count: lists.reduce((sum, list) => sum + (list.unread_count ?? 0), 0)
  }
}

async function fetchOnce(): Promise<void> {
  const { connectionId, profile, scope } = currentScope()

  enterScope(scope)

  try {
    const active = await listActive(connectionId, profile)
    const others = state.messages ? await listOthers(connectionId, profile) : { items: [], unread_count: 0 }

    const response = {
      items: [...active.items, ...others.items].sort((a, b) => b.delivered_at - a.delivered_at),
      unread_count: (active.unread_count ?? 0) + others.unread_count
    }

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

function paintUnread(key: string, unread: boolean): boolean {
  const items = $inboxItems.get()
  const index = items.findIndex(item => inboxItemKey(item) === key)

  if (index === -1 || items[index].unread === unread) {
    return false
  }

  $inboxItems.set(items.map((item, i) => (i === index ? { ...item, unread } : item)))
  $inboxUnreadCount.set(Math.max(0, $inboxUnreadCount.get() + (unread ? 1 : -1)))

  return true
}

/** Mark one row read (or unread): paint now, write `inbox.read` to the row's
 *  own profile, roll back if the backend refuses. No-op when the row is unknown
 *  or already in that state. A run is named by its session id (as before); a
 *  message by its item. */
export async function markInboxItemRead(target: InboxItem | string, read = true): Promise<void> {
  const { connectionId, profile, scope } = currentScope()
  const item =
    typeof target === 'string'
      ? $inboxItems.get().find(row => row.session_id === target && row.kind !== 'message')
      : target
  const key = item ? inboxItemKey(item) : String(target)

  if (state.scope !== scope || !paintUnread(key, !read)) {
    return
  }

  state.pendingWrites.set(key, !read)
  const message = item?.kind === 'message'

  try {
    await requestGatewayForAgent<InboxReadResponse>(
      connectionId,
      (message && item?.profile) || profile,
      'inbox.read',
      message
        ? { kind: 'message', read, record_id: item?.record_id, session_id: item?.session_id }
        : { read, session_id: item?.session_id ?? String(target) }
    )
  } catch (error) {
    if (!isLive(scope)) {
      return
    }

    state.pendingWrites.delete(key)
    paintUnread(key, read)
    throw error
  }
}

/** Keep the inbox live for the window's life: refetch on gateway open and on
 *  scope change, on each (coalesced) `sessions.changed` tick, and on a slow
 *  poll only while the backend cannot push change events. Call once at boot
 *  from each full-shell window; `announce` only in the one that owns alerts. */
export function watchInbox({ announce: raiseAlerts = true }: { announce?: boolean } = {}): () => void {
  announces = raiseAlerts
  let tickTimer: null | ReturnType<typeof setTimeout> = null
  let pollTimer: null | ReturnType<typeof setInterval> = null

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
    // The Inbox lists every profile's messages, so a change in any of them is its change too.
    const listed = state.messages ? [scope.profile, ...otherProfiles(scope.profile)] : [scope.profile]

    if (!listed.some(profile => sessionsNoticeMatchesOwner(notice, scope.connectionId, profile))) {
      return
    }

    if (tickTimer === null) {
      tickTimer = setTimeout(() => {
        tickTimer = null
        refreshIfOpen()
      }, TICK_COALESCE_MS)
    }
  }

  const onScopeOrState = () => {
    // Drop the old scope's cache now, socket open or not: an in-flight reply
    // for it then fails the scope check instead of painting or announcing.
    enterScope(currentScope().scope)
    syncPoll()
    refreshIfOpen()
  }

  // A profile added (or removed) changes whose messages are listed: read the list again.
  let roster = rosterKey()

  const onRoster = () => {
    const next = rosterKey()

    if (next !== roster) {
      roster = next
      refreshIfOpen()
    }
  }

  const unsubscribers = [
    $gatewayState.listen(onScopeOrState),
    $profiles.listen(onRoster),
    $activeGatewayProfile.listen(onScopeOrState),
    $activeConnectionId.listen(onScopeOrState),
    $changeEventsAvailable.listen(syncPoll),
    $sessionsChangeTick.listen(onTick)
  ]

  onScopeOrState()

  return () => {
    unsubscribers.forEach(unsubscribe => unsubscribe())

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
  state = { scope: '', settled: null, pendingWrites: new Map(), messages: true }
  inFlight = null
  rerunRequested = false
  announces = true
  $inboxItems.set([])
  $inboxUnreadCount.set(0)
  $inboxAvailable.set(false)
  $inboxLoaded.set(false)
  $inboxLoadError.set(false)
}
