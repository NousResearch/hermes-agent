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
import { randomUuid } from '@hermes/shared'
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
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $gatewayState, lineageAliases, ownerLookupSessionRows } from '@/store/session'
import { registerVersionedReceiptSource, whenSessionDisplayed } from '@/store/session-display'
import { paintSessionsReadAccepted } from '@/store/session-unread-remote'

import { answerInboxReceiptAsks, offerKey, takeInboxReceiptOffers } from './inbox-receipt-handoff'

export interface InboxItem {
  session_id: string
  job_id: string
  job_name: string
  /** Unix seconds. */
  delivered_at: number
  preview: string
  unread: boolean
  running: boolean
  /** The review fields and `archived` are absent from an older backend (no review controls then). */
  archived?: boolean
  reviewed?: boolean
  review_revision?: number
  needs_review?: boolean
  /** Bumped by every applied `inbox.read`; absent from an older backend. */
  read_revision?: number
}

interface InboxListResponse {
  items: InboxItem[]
  /** Counts over every kept result (an older backend: over the newest 200). */
  unread_count: number
  needs_review_count?: number
  retained_count?: number
  /** The next page's `before`; null on the last page, absent from an older backend. */
  next_cursor?: null | string
  /** Echo of a one-result lookup (`session_id` param); absent from an older backend. */
  session_id?: null | string
}

interface InboxReviewResponse {
  session_id: string
  reviewed: boolean
  revision: number
  applied: boolean
}

interface InboxReadResponse {
  session_id: string
  unread: boolean
  /** Absent from an older backend, which applies every write. */
  read_revision?: number
  applied?: boolean
}

// One page: the server's `LIST_MAX` (gateway/session_inbox.py). Older results load a page at a time,
// and a refresh re-reads every loaded page (see `readLoaded`).
const INBOX_LIST_LIMIT = 200
// A cron run's finish moves state.db several times in a row; one list read
// after the burst settles is enough.
const TICK_COALESCE_MS = 1_500
// Older backends broadcast no change events: poll slowly instead.
const BACKSTOP_POLL_MS = 60_000

export const $inboxItems = atom<InboxItem[]>([])
export const $inboxUnreadCount = atom(0)
export const $inboxNeedsReviewCount = atom(0)
/** How many results the backend keeps for this Inbox; null from an older backend. */
export const $inboxRetainedCount = atom<null | number>(null)
/** Set while older results remain beyond the loaded pages. */
export const $inboxHasOlder = atom(false)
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
  /** session_id -> the unread value we wrote and, once the backend accepted it (`accepted`), its read
   *  revision: a list page at or past that revision retires it (a newer mark-unread elsewhere then
   *  shows). An accepted write no list shows (an unlisted result) waits here but is no longer in flight. */
  pendingWrites: Map<string, { accepted?: boolean; revision?: number; unread: boolean }>
  /** session_id -> the review the backend answered and no list page has shown yet. */
  pendingReviews: Map<string, Pick<InboxItem, 'needs_review' | 'review_revision' | 'reviewed'>>
  /** session_ids whose read receipt this window armed: a later selection with no open behind it (a
   *  reconnect re-binding the chat) never arms another at a newer revision. */
  receiptsArmed: Set<string>
  /** session_ids selected while not listed, whose read state is being looked up by id. */
  lookups: Set<string>
  /** Where Older continues: the `next_cursor` after the last loaded row (null = nothing older). */
  cursor: null | string
  /** Bumped by every older page appended: a refresh read with fewer loaded rows is rerun, not committed. */
  pages: number
}

const emptyState = (scope: string): ScopeState => ({
  scope,
  settled: null,
  pendingWrites: new Map(),
  pendingReviews: new Map(),
  receiptsArmed: new Set(),
  lookups: new Set(),
  cursor: null,
  pages: 0
})

let state: ScopeState = emptyState('')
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

  state = emptyState(scope)
  $inboxItems.set([])
  $inboxUnreadCount.set(0)
  $inboxNeedsReviewCount.set(0)
  $inboxRetainedCount.set(null)
  $inboxHasOlder.set(false)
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
  // in the background. A batch click lands on the Inbox page via the activate
  // path; a single result also carries a notify id naming its exact result and
  // owner, so the click opens that run (`resolveInboxAlert`). The Inbox route
  // stays the fallback for a window that never saw this alert.
  const owner = currentScope()
  // Unique per renderer load: a counter restarts at 1 after a reload, so an
  // older OS notification clicked later could name a newer alert's target.
  const notifyId = single ? `inbox:${ALERT_NONCE}:${(alertSerial += 1)}` : undefined

  const fired = dispatchNativeNotification({
    activate: INBOX_ROUTE,
    body,
    global: true,
    kind: 'inbox',
    notifyId,
    tag: single ? `inbox:${first.session_id}` : 'inbox',
    title
  })

  if (fired && notifyId) {
    alertTargets.set(notifyId, { connectionId: owner.connectionId, profile: owner.profile, sessionId: first.session_id })

    while (alertTargets.size > MAX_ALERT_TARGETS) {
      alertTargets.delete(alertTargets.keys().next().value as string)
    }
  }
}

/** The exact result one single-result alert names, with the inbox it came from. */
interface InboxAlertTarget {
  connectionId: null | string
  profile: string
  sessionId: string
}

// Clicks arrive long after the alert; keep the newest few targets only.
const MAX_ALERT_TARGETS = 50
const alertTargets = new Map<string, InboxAlertTarget>()
const ALERT_NONCE = randomUuid()
let alertSerial = 0

/** Whether this window raised the single-result alert `notifyId` names. */
export function hasInboxAlert(notifyId: null | string | undefined): boolean {
  return Boolean(notifyId && alertTargets.has(notifyId))
}

export type InboxAlertResolution =
  /** Open this result (its continuation when compression moved it). */
  | { kind: 'open'; item: InboxItem; profile: string }
  /** Land on the Inbox and say why the exact result could not be opened. */
  | { kind: 'inbox'; reason: 'otherOwner' | 'removed' | 'unavailable'; profile: string }

const ownerOnScreen = (target: InboxAlertTarget) => {
  const now = currentScope()

  return now.connectionId === target.connectionId && now.profile === target.profile
}

/**
 * Where a click on a single-result alert goes. Null when the notify id names
 * no inbox alert of this window (a batch, a plugin, an alert from another
 * window or an earlier renderer load): the caller keeps the Inbox navigation.
 *
 * The read is the alert owner's own `inbox.list {session_id}`, answered by the
 * backend through the run's compression lineage: the item at its live tip, or
 * nothing once the run is gone. Only a reply echoing that id counts (an older
 * backend's newest page proves neither a successor nor a deletion), and the
 * owner must be the scope on screen both before the read and when it answers:
 * a switch meanwhile lands on the Inbox with `otherOwner`, never opens the
 * result in the agent now on screen.
 */
export async function resolveInboxAlert(notifyId: null | string | undefined): Promise<InboxAlertResolution | null> {
  const target = notifyId ? alertTargets.get(notifyId) : undefined

  if (!target) {
    return null
  }

  const otherOwner = { kind: 'inbox', profile: target.profile, reason: 'otherOwner' } as const
  const unavailable = { kind: 'inbox', profile: target.profile, reason: 'unavailable' } as const

  if (!ownerOnScreen(target)) {
    return otherOwner
  }

  let response: InboxListResponse

  try {
    response = await requestGatewayForAgent<InboxListResponse>(target.connectionId, target.profile, 'inbox.list', {
      limit: 1,
      session_id: target.sessionId
    })
  } catch {
    return ownerOnScreen(target) ? unavailable : otherOwner
  }

  if (!ownerOnScreen(target)) {
    return otherOwner
  }

  const items = response?.items ?? []

  if (response?.session_id !== target.sessionId || items.length > 1) {
    return unavailable
  }

  return items[0]
    ? { item: items[0], kind: 'open', profile: target.profile }
    : { kind: 'inbox', profile: target.profile, reason: 'removed' }
}

/** A listed item with the reviews we wrote and no page has confirmed yet (a page read before the
 *  write landed must not repaint the old decision). */
function withPendingReview(item: InboxItem): InboxItem {
  const written = state.pendingReviews.get(item.session_id)

  if (!written) {
    return item
  }

  if ((item.review_revision ?? 0) >= (written.review_revision ?? 0)) {
    state.pendingReviews.delete(item.session_id)

    return item
  }

  return { ...item, ...written }
}

/** `commit` takes the loaded span as one response: every page from the newest down, the counts of the
 *  newest read, and the cursor after the last page. */
function withPendingRead(item: InboxItem): InboxItem {
  const written = state.pendingWrites.get(item.session_id)

  if (written === undefined) {
    return item
  }

  const reached = written.revision !== undefined && (item.read_revision ?? 0) >= written.revision

  if (reached || written.unread === item.unread) {
    state.pendingWrites.delete(item.session_id)

    return item
  }

  return { ...item, unread: written.unread }
}

function commit(response: InboxListResponse): void {
  const listed = response.items ?? []
  const items = listed.map(withPendingReview).map(withPendingRead)
  let unreadCount = response.unread_count ?? items.filter(item => item.unread).length
  let needsReviewCount = response.needs_review_count ?? 0

  // The counts move with the rows: a pending write the page did not show yet adjusts its own count.
  listed.forEach((raw, index) => {
    if (raw.unread !== items[index].unread) {
      unreadCount += items[index].unread ? 1 : -1
    }

    if (Boolean(raw.needs_review) !== Boolean(items[index].needs_review)) {
      needsReviewCount += items[index].needs_review ? 1 : -1
    }
  })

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
  state.cursor = response.next_cursor ?? null
  $inboxItems.set(items)
  $inboxHasOlder.set(Boolean(state.cursor))
  $inboxUnreadCount.set(Math.max(0, unreadCount))
  $inboxNeedsReviewCount.set(Math.max(0, needsReviewCount))
  $inboxRetainedCount.set(response.retained_count ?? null)
  $inboxAvailable.set(true)
  $inboxLoaded.set(true)
  $inboxLoadError.set(false)
}

/** Read the newest page and then as many older pages as are loaded now, as one response. A refresh
 *  thereby revalidates every row on screen: a result removed or re-decided elsewhere is not kept from
 *  an earlier read, and a page boundary that moved under newer results leaves no gap. */
async function readLoaded(connectionId: null | string, profile: string, loaded: number): Promise<InboxListResponse> {
  const head = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
    limit: INBOX_LIST_LIMIT
  })

  const items = [...(head.items ?? [])]
  const seen = new Set(items.map(item => item.session_id))
  let cursor = head.next_cursor ?? null

  while (cursor && items.length < loaded) {
    const page = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
      before: cursor,
      limit: INBOX_LIST_LIMIT
    })

    items.push(...(page.items ?? []).filter(item => !seen.has(item.session_id)))
    page.items?.forEach(item => seen.add(item.session_id))
    cursor = page.next_cursor ?? null
  }

  return { ...head, items, next_cursor: cursor }
}

async function fetchOnce(): Promise<void> {
  const { connectionId, profile, scope } = currentScope()

  enterScope(scope)
  const pages = state.pages

  try {
    const response = await readLoaded(connectionId, profile, $inboxItems.get().length)

    if (isLive(scope) && state.pages !== pages) {
      // An older page landed while this read ran: committing would drop it. Read the span again.
      rerunRequested = true
    } else if (isLive(scope)) {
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

/** A read write sent and not yet answered: a reopen meanwhile would send a duplicate. */
function writeInFlight(sessionId: string): boolean {
  const pending = state.pendingWrites.get(sessionId)

  return pending !== undefined && !pending.accepted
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

function acceptReadReceipt(sessionId: string, read: boolean, response: InboxReadResponse, chats: ReturnType<typeof unreadChatRows>) {
  const pending = state.pendingWrites.get(sessionId)
  if (!pending || pending.unread !== !read) {
    return
  }
  state.pendingWrites.set(sessionId, {
    ...pending,
    accepted: true,
    ...(typeof response?.read_revision === 'number' ? { revision: response.read_revision } : {})
  })
  if (response?.applied === true && !response.unread && chats.length) {
    paintSessionsReadAccepted(chats)
  }
}

/** Mark one run read (or unread): paint now, write `inbox.read`, roll back if
 *  the backend refuses. No-op when the row is unknown or already in that state, except a receipt
 *  naming the revision it saw: a read result's chat can still show unread in the sidebar (a
 *  continued chat with newer messages), and the receipt is what advances that chat's watermark.
 *  The write names *seen*, the read revision the user acted on (default: the row's), so a mark-unread
 *  another client made since comes back unapplied and the row shows it again. */
export async function markInboxItemRead(sessionId: string, read = true, seen?: number): Promise<void> {
  const { connectionId, profile, scope } = currentScope()
  const listed = $inboxItems.get().find(row => row.session_id === sessionId)
  const revision = seen ?? listed?.read_revision
  const painted = state.scope === scope && Boolean(listed) && paintUnread(sessionId, !read)
  const receipt = read && seen !== undefined

  // A result not listed here (looked up by id) is written only as a versioned receipt.
  if (state.scope !== scope || (listed ? !painted && !receipt : revision === undefined)) {
    return
  }

  const chats = read && revision !== undefined ? unreadChatRows([sessionId]) : []
  state.pendingWrites.set(sessionId, { unread: !read })

  try {
    const response = await requestGatewayForAgent<InboxReadResponse>(connectionId, profile, 'inbox.read', {
      read,
      session_id: sessionId,
      ...(revision === undefined ? {} : { read_revision: revision })
    })

    if (!isLive(scope)) {
      return
    }

    if (response?.applied !== false) {
      acceptReadReceipt(sessionId, read, response, chats)

      return
    }

    state.pendingWrites.delete(sessionId)
    paintUnread(sessionId, response.unread)
  } catch (error) {
    if (!isLive(scope)) {
      return
    }

    state.pendingWrites.delete(sessionId)

    if (painted) {
      paintUnread(sessionId, read)
    }

    throw error
  }
}

/** Load the next page of older results under the loaded ones (an older backend has none). A page
 *  answering a cursor a refresh has since replaced is dropped: that refresh re-read the span. */
export async function loadOlderInbox(): Promise<void> {
  const { connectionId, profile, scope } = currentScope()
  const before = state.cursor

  if (state.scope !== scope || !before) {
    return
  }

  const response = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
    before,
    limit: INBOX_LIST_LIMIT
  })

  if (!isLive(scope) || state.cursor !== before) {
    return
  }

  const shown = new Set($inboxItems.get().map(item => item.session_id))
  const fresh = (response.items ?? []).map(withPendingReview).filter(item => !shown.has(item.session_id))

  // Older results are history, not news: baseline them so the next refresh (which re-reads this page)
  // does not announce an old unread result as new.
  state.settled = new Set([
    ...(state.settled ?? []),
    ...fresh.filter(item => !item.running).map(item => item.session_id)
  ])
  state.cursor = response.next_cursor ?? null
  state.pages += 1
  $inboxItems.set([...$inboxItems.get(), ...fresh])
  $inboxHasOlder.set(Boolean(state.cursor))
}

/** Paint a review onto its row unless the row already shows a newer revision: a reply or rollback that
 *  arrives after a refresh showed another client's later decision must not repaint the older one. */
function paintReview(sessionId: string, review: Pick<InboxItem, 'needs_review' | 'review_revision' | 'reviewed'>) {
  const before = $inboxItems.get().find(item => item.session_id === sessionId)

  if (!before || (before.review_revision ?? 0) > (review.review_revision ?? 0)) {
    return
  }

  const patch = (item: InboxItem) => (item.session_id === sessionId ? { ...item, ...review } : item)
  $inboxItems.set($inboxItems.get().map(patch))

  if (before.needs_review !== review.needs_review) {
    $inboxNeedsReviewCount.set(Math.max(0, $inboxNeedsReviewCount.get() + (review.needs_review ? 1 : -1)))
  }
}

/** Mark a finished result Reviewed (or reopen it): paint now, write `inbox.review` with the revision
 *  the row showed, then show what the backend kept. A decision another client already superseded comes
 *  back unapplied and the row shows the newer one; a refused write rolls the paint back. */
export async function reviewInboxItem(sessionId: string, reviewed: boolean): Promise<void> {
  const { connectionId, profile, scope } = currentScope()
  const item = $inboxItems.get().find(row => row.session_id === sessionId)

  if (state.scope !== scope || !item || item.running || item.review_revision === undefined) {
    return
  }

  const shown = { needs_review: item.needs_review, review_revision: item.review_revision, reviewed: item.reviewed }
  paintReview(sessionId, { needs_review: !reviewed, review_revision: item.review_revision, reviewed })

  try {
    const response = await requestGatewayForAgent<InboxReviewResponse>(connectionId, profile, 'inbox.review', {
      revision: item.review_revision,
      reviewed,
      session_id: sessionId
    })

    if (!isLive(scope)) {
      return
    }

    const kept = { needs_review: !response.reviewed, review_revision: response.revision, reviewed: response.reviewed }
    const now = $inboxItems.get().find(row => row.session_id === sessionId)

    if ((now?.review_revision ?? 0) > response.revision) {
      return // a refresh already showed a later decision
    }

    state.pendingReviews.set(sessionId, kept)
    paintReview(sessionId, kept)
  } catch (error) {
    if (!isLive(scope)) {
      return
    }

    paintReview(sessionId, shown)
    throw error
  }
}

/** The Inbox's read receipt: written once the run's transcript is on screen as this connection's and
 *  profile's session, never at the click, and only in the scope it was opened from (a switch meanwhile
 *  drops it). It is the chat's only receipt: the sidebar's unversioned clear stands down for it, and
 *  selecting the chat again after it fired arms a fresh one. */
export function markInboxItemReadOnceDisplayed(
  sessionId: string,
  onError: (error: unknown) => void,
  looked?: { fallback?: () => void; seen: number }
): void {
  const { connectionId, profile, scope: opened } = currentScope()
  // The read state the user opened, not the one current when the transcript finally shows.
  const seen = looked ? looked.seen : $inboxItems.get().find(row => row.session_id === sessionId)?.read_revision
  state.receiptsArmed.add(sessionId)

  whenSessionDisplayed(
    sessionId,
    () => {
      if (currentScope().scope === opened) {
        markInboxItemRead(sessionId, true, seen).catch(onError)
      }
    },
    {
      // Opened again while this receipt waits or after it fired: a new open, so a result still unread
      // (marked unread meanwhile, or the receipt failed or was refused) takes a fresh receipt at its
      // current revision, replacing a waiting one. A reconnect's selection is no open: never here.
      onReopen: () => {
        const row = $inboxItems.get().find(entry => entry.session_id === sessionId)

        if (currentScope().scope !== opened || writeInFlight(sessionId)) {
          return
        }

        if (row && wantsReceipt(row, [sessionId])) {
          markInboxItemReadOnceDisplayed(sessionId, onError)
        } else if (!row && looked) {
          lookUpReceipt(sessionId, true, looked.fallback ?? (() => {}))
        }
      },
      owner: { connectionId, profile },
      purpose: 'inbox',
      versioned: true
    }
  )
}

function unreadChatRows(ids: string[]) {
  const { connectionId, profile } = currentScope()
  const rows = ownerLookupSessionRows().filter(row =>
    normalizeProfileKey(row.profile ?? profile) === normalizeProfileKey(profile) &&
    (row.connection_id || connectionId || 'local') === (connectionId || 'local')
  )
  const aliases = new Set(ids.flatMap(id => lineageAliases(id, rows)))

  return rows.filter(row => aliases.has(row.id) && row.unread === true)
}

/** Does opening this result need a receipt? Unread in the Inbox, or read there while the sidebar
 *  still shows its chat unread: a continued result's newer messages light the sidebar's dot (its own
 *  `last_active` past the watermark) but not the Inbox's, and the receipt is the chat's only clear. */
function wantsReceipt(item: InboxItem, aliases: string[]): boolean {
  const ids = [...aliases, item.session_id]

  return item.unread || unreadChatRows(ids).length > 0
}

/** A listed result selected by any door (sidebar, route, ⌘K, a reconnect) takes the Inbox's versioned
 *  receipt at the revision current at selection, never the sidebar's unversioned clear. Only the first
 *  selection, or a deliberate open, arms one: a reconnect after a refused receipt must not re-arm it at
 *  the newer revision another client's mark-unread wrote. */
function armReceiptOnSelection(storedId: string, aliases: string[], explicit: boolean, fallback: () => void): boolean {
  const row = $inboxItems.get().find(entry => aliases.includes(entry.session_id))

  if (!row) {
    return mayBeResult(aliases) && lookUpReceipt(storedId, explicit, fallback)
  }

  const id = row.session_id

  if (!row.unread && row.read_revision === undefined && unreadChatRows(aliases).length) {
    fallback()
  } else if (wantsReceipt(row, aliases) && !writeInFlight(id) && (explicit || !state.receiptsArmed.has(id))) {
    markInboxItemReadOnceDisplayed(id, error => notifyError(error, translateNow('inbox.markReadFailed')))
  }

  return true
}

/** Could this unlisted chat be an Inbox result? A cron run's row, or a chat no sidebar slice lists yet
 *  (a route opened before the lists loaded). Every other chat keeps the sidebar's own clear untouched. */
function mayBeResult(aliases: string[]): boolean {
  const rows = ownerLookupSessionRows().filter(row => aliases.includes(row.id))

  return rows.length === 0 || rows.some(row => row.source === 'cron')
}

/** A selected chat the Inbox does not list (opened before the Inbox loaded, or older than its loaded
 *  pages): the backend answers that one run by id (`inbox.list {session_id}`) with the read revision
 *  current now, at selection, and the receipt names it. A mark-unread written while the transcript loads
 *  or the window sits in the background is then newer than the receipt, which the backend refuses, so
 *  no automatic open clears it. Not a kept result: the sidebar's clear (`fallback`). A backend that
 *  cannot answer by id (no echo, an older one) proves nothing: the sidebar's clear, as before it. Any
 *  other failure arms nothing: the result stays unread, never cleared unversioned. */
function lookUpReceipt(sessionId: string, explicit: boolean, fallback: () => void): boolean {
  if (state.lookups.has(sessionId) || (!explicit && state.receiptsArmed.has(sessionId))) {
    return true
  }

  const { connectionId, profile, scope } = currentScope()
  const scoped = state
  scoped.lookups.add(sessionId)
  scoped.receiptsArmed.add(sessionId)
  const done = () => scoped.lookups.delete(sessionId)

  requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', { limit: 1, session_id: sessionId })
    .then(response => {
      done()

      if (!isLive(scope)) {
        return
      }

      const [item] = response?.session_id === sessionId ? (response.items ?? []) : []

      if (response?.session_id !== sessionId || !item || typeof item.read_revision !== 'number') {
        fallback()
      } else if (wantsReceipt(item, [sessionId])) {
        markInboxItemReadOnceDisplayed(sessionId, error => notifyError(error, translateNow('inbox.markReadFailed')), {
          fallback,
          seen: item.read_revision
        })
      }
    })
    .catch(error => {
      done()

      if (isLive(scope) && isMissingRpcMethod(error)) {
        fallback()
      }
    })

  return true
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

    if (!sessionsNoticeMatchesOwner(notice, scope.connectionId, scope.profile)) {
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

  const unsubscribers = [
    $gatewayState.listen(onScopeOrState),
    $activeGatewayProfile.listen(onScopeOrState),
    $activeConnectionId.listen(onScopeOrState),
    $changeEventsAvailable.listen(syncPoll),
    $sessionsChangeTick.listen(onTick),
    registerVersionedReceiptSource(armReceiptOnSelection),
    answerInboxReceiptAsks()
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

/** A session window (a pop-out) lists no Inbox, but a result it shows still takes the versioned receipt,
 *  never the sidebar's unversioned clear: at the revision the clicking window handed off
 *  (`inbox-receipt-handoff`) when the pop-out came from an Inbox open, else looked up by id at selection
 *  like any unlisted result. `sessionId()` is the chat this window was opened for. Call once at boot. */
export function watchInboxReceipts(sessionId: () => null | string): () => void {
  const sync = () => enterScope(currentScope().scope)
  const onError = (error: unknown) => notifyError(error, translateNow('inbox.markReadFailed'))

  sync()

  const ownKey = () => {
    const id = sessionId()
    const { connectionId, profile } = currentScope()

    return id ? offerKey(connectionId, profile, id) : null
  }

  const unsubscribers = [
    $activeGatewayProfile.listen(sync),
    $activeConnectionId.listen(sync),
    registerVersionedReceiptSource(armReceiptOnSelection),
    takeInboxReceiptOffers(ownKey, offer => {
      // The handed-off revision replaces a waiting receipt armed later at selection (same waiter key).
      if (!writeInFlight(offer.sessionId)) {
        markInboxItemReadOnceDisplayed(offer.sessionId, onError, { seen: offer.seen })
      }
    })
  ]

  return () => unsubscribers.forEach(unsubscribe => unsubscribe())
}

/** @internal Tests: forget scope, baseline and in-flight bookkeeping. */
export function _resetInboxForTests(): void {
  state = emptyState('')
  inFlight = null
  rerunRequested = false
  announces = true
  alertTargets.clear()
  $inboxItems.set([])
  $inboxUnreadCount.set(0)
  $inboxNeedsReviewCount.set(0)
  $inboxRetainedCount.set(null)
  $inboxHasOlder.set(false)
  $inboxAvailable.set(false)
  $inboxLoaded.set(false)
  $inboxLoadError.set(false)
}
