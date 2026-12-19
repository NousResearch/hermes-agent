/**
 * Inbox: finished scheduled-job (cron) runs, newest first, with a backend read
 * state. The gateway is the authority (`inbox.list` / `inbox.read`, profile
 * scoped); these atoms merge the visible owners on the current connection.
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
import { atom, batch } from 'nanostores'

import { INBOX_ROUTE } from '@/app/routes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $connectionsRegistry, sshRemoteProfile } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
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
import { $activeGatewayProfile, $profiles, $sessionListProfileScope, ALL_PROFILES } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { isProfilePinnedWindow, secondaryWindowOwnerRoute } from '@/store/windows'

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

export interface InboxRow extends InboxItem {
  connectionId: null | string
  profile: string
  key: string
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

export const $inboxItems = atom<InboxRow[]>([])
export const $inboxUnreadCount = atom(0)
/** False until a backend answers `inbox.list`; false again on -32601 (older
 *  backend). Hides the sidebar entry rather than showing a dead page. */
export const $inboxAvailable = atom(false)
/** True once the current scope's first list landed (the page's loading gate). */
export const $inboxLoaded = atom(false)
/** True when the current scope's first list failed (nothing to show yet), so
 *  the page offers Retry instead of loading forever. Cleared by a landed list. */
export const $inboxLoadError = atom(false)

interface OwnerPage {
  items: InboxRow[]
  unreadCount: number
  settled: Set<string>
  pendingWrites: Map<string, { unread: boolean }>
}

interface InboxScope {
  connectionId: null | string
  profiles: string[]
  key: string
}

// The active machine's /api/profiles is the inventory, including on an isolated
// server. The fleet roster can narrow or alias it, never add another machine's
// agents. A legacy untagged connection has no exact cross-profile resume route.
function visibleProfiles(connectionId: null | string): string[] {
  const active = $activeGatewayProfile.get()
  const profiles = $profiles.get()

  if (
    !connectionId ||
    !profiles.length ||
    $sessionListProfileScope.get() !== ALL_PROFILES ||
    isProfilePinnedWindow() ||
    secondaryWindowOwnerRoute()
  ) {
    return [active]
  }

  const pinned = sshRemoteProfile(connectionId)

  if (pinned) {
    return [pinned]
  }

  const agents = new Map(
    $fleetRoster
      .get()
      ?.agents.filter(agent => agent.connectionId === connectionId)
      .map(agent => [agent.profile, agent])
  )
  const owners = new Set<string>()

  for (const { name } of profiles) {
    const profile = name.trim()
    const agent = agents.get(profile)

    if (profile && agent?.reachable !== false) {
      owners.add(agent?.targetProfile?.trim() || profile)
    }
  }

  return owners.size ? [...owners].sort() : [active]
}

function currentScope(): InboxScope {
  const connectionId = $activeConnectionId.get()
  const profiles = visibleProfiles(connectionId)

  return { connectionId, profiles, key: JSON.stringify([connectionId, profiles]) }
}

let scope: InboxScope | undefined
const pages = new Map<string, OwnerPage>()
// Only one window per app raises new-result alerts; peers just mirror the list.
let announces = true
let inFlight: null | Promise<void> = null
const requested = new Set<string>()

function publish(failed = false, missingMethod = false): void {
  const loaded = pages.size > 0
  const lists = [...pages.values()]

  batch(() => {
    $inboxItems.set(lists.flatMap(page => page.items).sort((a, b) => b.delivered_at - a.delivered_at))
    $inboxUnreadCount.set(lists.reduce((sum, page) => sum + page.unreadCount, 0))
    // An empty cache during a switch or a transient failure says nothing about support.
    if (loaded || missingMethod) {
      $inboxAvailable.set(loaded)
    }

    $inboxLoaded.set(loaded)
    $inboxLoadError.set(!loaded && failed)
  })
}

function enterScope(next: InboxScope): InboxScope {
  if (scope?.key === next.key) {
    return scope
  }

  // Keep the baseline and optimistic writes of owners that remain visible.
  for (const profile of pages.keys()) {
    if (scope?.connectionId !== next.connectionId || !next.profiles.includes(profile)) {
      pages.delete(profile)
    }
  }

  scope = next
  requested.clear()
  inFlight = null
  publish()

  return next
}

function isLive(start: InboxScope): boolean {
  return scope === start && start.key === currentScope().key
}

function announce(fresh: InboxRow[]): void {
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
    tag: single ? `inbox:${first.key}` : 'inbox',
    title
  })
}

function commit(connectionId: null | string, profile: string, response: InboxListResponse): InboxRow[] {
  const previous = pages.get(profile)
  const pendingWrites = previous?.pendingWrites ?? new Map<string, { unread: boolean }>()
  const settled = previous?.settled ?? new Set<string>()
  const fresh: InboxRow[] = []
  let unreadCount = response.unread_count ?? response.items.filter(item => item.unread).length

  const items = response.items.map(item => {
    const key = JSON.stringify([connectionId, profile, item.session_id])
    const written = pendingWrites.get(key)
    const unread = written?.unread ?? item.unread

    if (unread !== item.unread) {
      unreadCount += unread ? 1 : -1
    } else {
      pendingWrites.delete(key)
    }

    const row = { ...item, connectionId, key, profile, unread }

    if (!row.running && !settled.has(key)) {
      settled.add(key)

      if (previous) {
        fresh.push(row)
      }
    }

    return row
  })

  pages.set(profile, { items, pendingWrites, settled, unreadCount: Math.max(0, unreadCount) })

  return fresh
}

// An owner may need its own pooled socket. Bound concurrent leases, and don't
// start the rest of an old machine's queue after the user switches away.
const MAX_CONCURRENT_LISTS = 4

async function fetchOnce(start: InboxScope, profiles: string[]): Promise<void> {
  const hadResults = [...pages.values()].some(page => page.settled.size)
  const fresh: InboxRow[] = []
  let failed = false
  let missingMethod = false
  const queue = profiles.values()

  const worker = async () => {
    for (const profile of queue) {
      if (scope !== start) {
        return
      }

      let response: InboxListResponse
      try {
        response = await requestGatewayForAgent<InboxListResponse>(start.connectionId, profile, 'inbox.list', {
          limit: INBOX_LIST_LIMIT
        })
      } catch (error) {
        if (!isLive(start)) {
          return
        }

        if (isMissingRpcMethod(error)) {
          missingMethod = true
          pages.delete(profile)
        } else {
          // A transient error keeps this owner's last good page, if any.
          failed = true
        }
        continue
      }

      if (!isLive(start)) {
        return
      }

      fresh.push(...commit(start.connectionId, profile, response))
      // A slow sibling must not strand the first results behind the loader.
      if (profiles.length > 1 && !$inboxItems.get().length && response.items.length) {
        publish()
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(MAX_CONCURRENT_LISTS, profiles.length) }, worker))

  if (!isLive(start)) {
    return
  }

  if (announces && !hadResults && fresh.length) {
    recordIaAction('ia.first_result.proactive', 'state')
  }

  announce(fresh.filter(item => item.unread))
  publish(failed, missingMethod && !failed)
}

/** Coalesce a burst into one follow-up per affected owner. */
export function refreshInbox(profiles?: ReadonlySet<string>): Promise<void> {
  const start = enterScope(currentScope())

  for (const profile of start.profiles) {
    if (!profiles || profiles.has(profile)) {
      requested.add(profile)
    }
  }

  if (inFlight || !requested.size) {
    return inFlight ?? Promise.resolve()
  }

  inFlight = (async () => {
    try {
      while (scope === start && requested.size) {
        const targets = [...requested]
        requested.clear()
        await fetchOnce(start, targets)
      }
    } finally {
      if (scope === start) {
        inFlight = null
      }
    }
  })()

  return inFlight
}

function paintUnread(page: OwnerPage, key: string, unread: boolean): boolean {
  const index = page.items.findIndex(item => item.key === key)

  if (index === -1 || page.items[index].unread === unread) {
    return false
  }

  page.items[index] = { ...page.items[index], unread }
  page.unreadCount = Math.max(0, page.unreadCount + (unread ? 1 : -1))
  publish()

  return true
}

/** Mark only the clicked owner's run. An old failure cannot undo a newer write. */
export async function markInboxItemRead(item: InboxRow, read = true): Promise<void> {
  const { connectionId, profile, key } = item
  const page = pages.get(profile)

  if (!scope || !isLive(scope) || !page || !paintUnread(page, key, !read)) {
    return
  }

  const write = { unread: !read }
  page.pendingWrites.set(key, write)

  try {
    await requestGatewayForAgent<InboxReadResponse>(connectionId, profile, 'inbox.read', {
      read,
      session_id: item.session_id
    })
  } catch (error) {
    const current = pages.get(profile)

    if (!scope || !isLive(scope) || current?.pendingWrites.get(key) !== write) {
      return
    }

    current.pendingWrites.delete(key)
    paintUnread(current, key, read)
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

  const changed = new Set<string>()
  const onTick = (tick: number) => {
    const { connectionId, profiles } = currentScope()
    const notice = sessionsChangeNoticeForTick(tick)

    for (const profile of profiles) {
      if (sessionsNoticeMatchesOwner(notice, connectionId, profile)) {
        changed.add(profile)
      }
    }

    if (changed.size && tickTimer === null) {
      tickTimer = setTimeout(() => {
        tickTimer = null

        if (open() && changed.size) {
          void refreshInbox(changed)
        }

        changed.clear()
      }, TICK_COALESCE_MS)
    }
  }

  const onScopeOrState = () => {
    changed.clear()
    enterScope(currentScope())
    syncPoll()
    refreshIfOpen()
  }

  const onOwners = () => {
    if (scope?.key !== currentScope().key) {
      onScopeOrState()
    }
  }

  const unsubscribers = [
    $gatewayState.listen(onScopeOrState),
    $activeGatewayProfile.listen(onOwners),
    $activeConnectionId.listen(onOwners),
    $profiles.listen(onOwners),
    $sessionListProfileScope.listen(onOwners),
    $fleetRoster.listen(onOwners),
    $connectionsRegistry.listen(onOwners),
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
  scope = undefined
  pages.clear()
  requested.clear()
  inFlight = null
  announces = true
  $inboxAvailable.set(false)
  publish()
}
