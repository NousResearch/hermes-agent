/**
 * Inbox: finished scheduled-job (cron) runs, newest first, with a backend read
 * state. The gateway is the authority (`inbox.list` / `inbox.read`, profile
 * scoped); these atoms merge the visible owners on the current connection.
 *
 * Read state is the backend session-unread watermark, so opening the run
 * anywhere (sidebar, another surface) clears it too; the next refresh shows
 * that. `markInboxItemRead` is the explicit write from the Inbox view:
 * optimistic, rolled back on failure, and a list page that lands mid-write
 * cannot repaint the old value over it. `markAllInboxRead` is the same write for
 * every listed unread row.
 *
 * New-result notifications fire only for runs that FINISH after the first list
 * in a scope (the baseline): a run first seen while still running notifies
 * when it completes; nothing replays on launch, reconnect or profile switch.
 */
import { GatewayTransportError } from '@hermes/shared'
import { atom, batch } from 'nanostores'

import { INBOX_ROUTE } from '@/app/routes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { sameList, sameShallow } from '@/lib/same-props'
import { changeNoticeConnectionMatches, normalizeChangeProfile } from '@/store/change-notice-keys'
import { $connectionsRegistry, sshRemoteProfile } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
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
import { $activeGatewayProfile, $profiles, $sessionListProfileScope, ALL_PROFILES } from '@/store/profile'
import { requestRoute } from '@/store/recovery-requests'
import { $gatewayState, $messagingSessions, $sessions, sessionMatchesStoredId } from '@/store/session'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  removedFromProjectSnapshot,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'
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
  /** The run failed and nobody has replied in it. Older gateways never send it. */
  failed?: boolean | null
}

export interface InboxRow extends InboxItem {
  /** Archiving takes it out of the Inbox: its gateway says so, and the run is over. */
  archivable?: boolean
  connectionId: null | string
  profile: string
  key: string
}

/** One thing the user has to decide (`WaitingItem`, tui_gateway/contracts/canonical.py). */
interface WaitingItem {
  id: string
  kind: 'approval' | 'card' | 'lost_turn' | 'question'
  session_id: string
  asker: string
  /** Unix seconds. */
  since: number
  text: string
  detail: string
  choices: string[]
  multi_select: boolean
  /** What it holds up; `nothing` when its chat went on with other work. */
  blocks: 'chat' | 'nothing' | 'queue' | 'task' | 'turn'
  /** How many messages or cards wait behind it. */
  held: number
}

interface InboxAnswerResult {
  status: 'already_answered' | 'answered' | 'dismissed' | 'gone' | 'in_chat' | 'invalid'
  answer?: null | string
}

/** Options as listed and the person's own words: two fields, so a typed `1` is never read as option 1.
 *  Both together only where several answers are allowed. */
export type WaitingReply = { dismiss: true } | { picks?: string[]; text?: string }

/** That, and whose agent asks. */
export interface WaitingRow extends WaitingItem {
  connectionId: null | string
  profile: string
  key: string
}

interface InboxListResponse {
  /** What needs the user's answer. Older gateways never send it. */
  waiting?: WaitingItem[]
  /** Set by a gateway that leaves out the runs the user archived. */
  archive?: boolean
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
// Older backends broadcast no change events, and a gateway may not watch every
// agent it serves: poll slowly instead (`syncPoll`).
const BACKSTOP_POLL_MS = 60_000
// A question or an approval that starts to wait changes nothing a tick reports for a chat this window knows
// (`noticeMayAffectInbox`), and may wait in another app's chat: a window in view asks for it.
const WAITING_POLL_MS = 15_000

export const $inboxItems = atom<InboxRow[]>([])
export const $inboxUnreadCount = atom(0)
/** What needs the user's answer: the oldest that holds work up first, what holds nothing up last. */
export const $inboxWaiting = atom<WaitingRow[]>([])
/** False until a backend answers `inbox.list`; false again once every visible
 *  agent answers -32601 (older backend). Hides the sidebar entry rather than
 *  showing a dead page. */
export const $inboxAvailable = atom(false)
/** Each visible agent that offers the Inbox: the number of its latest answer (never reused), null before
 *  its first, or 'failed' when its latest read failed. */
export const $inboxAnswers = atom<ReadonlyMap<string, 'failed' | null | number>>(new Map())
/** True once any visible agent's first list landed (the page's loading gate). */
export const $inboxLoaded = atom(false)
/** True while there is nothing to show and a visible agent's last list failed, so
 *  the page offers Retry instead of loading forever or claiming "No results yet". */
export const $inboxLoadError = atom(false)
/** True once every visible agent answered -32601: their Hermes does not offer the Inbox
 *  (an older version, or a current one with `dashboard.sessions: legacy`), so the page
 *  says so instead of loading forever. Cleared by the next other answer. */
export const $inboxUnsupported = atom(false)

interface OwnerPage {
  items: InboxRow[]
  /** Null: this gateway lists nothing that waits (an older one). */
  waiting: null | WaitingRow[]
  unreadCount: number
  settled: Set<string>
  pendingWrites: Map<string, { unread: boolean }>
  answer: number
  /** The newest delivery ever listed. */
  newest: number
  /** Removals as they were when this page was asked for: one made since is not in it yet. */
  removals: SessionTombstoneGenerationSnapshot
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
// Visible agents whose last `inbox.list` failed: `failed` transiently, `unsupported`
// for good (-32601). Only that agent's next answer, or leaving the scope, clears it.
const failed = new Set<string>()
const unsupported = new Set<string>()

/** One agent's list read. Requests made while it runs fold into one follow-up. */
interface OwnerRead {
  again: boolean
  done: Promise<void>
  followUp: boolean
  settle: () => void
  started: boolean
}

const reads = new Map<string, OwnerRead>()
let answers = 0

// Results out of view because the user archived or deleted them here, until that is undone.
const removed = new Map<string, InboxRow>()

const isRemoved = (row: InboxRow, since: SessionTombstoneGenerationSnapshot) =>
  removedFromProjectSnapshot(
    { connection_id: row.connectionId, id: row.session_id, profile: row.profile },
    since,
    $removedSessionIds.get()
  )

/** An agent's page without what the user removed since it was asked for. A gateway that keeps listing
 *  archived runs has the last word on them, so its page is left alone. */
function withoutRemoved(page: OwnerPage): Pick<OwnerPage, 'items' | 'unreadCount'> {
  const gone = page.items.filter(row => row.archivable && isRemoved(row, page.removals))

  if (!gone.length) {
    return page
  }

  gone.forEach(row => removed.set(row.key, row))

  return {
    items: page.items.filter(row => !gone.includes(row)),
    unreadCount: Math.max(0, page.unreadCount - gone.filter(row => row.unread).length)
  }
}

/** Hide a result the moment it is archived, and read its agent's list again once that is undone. */
function onRemovals(): void {
  publish()

  const back = [...removed.values()].filter(row => !isRemoved(row, new Map()))

  if (back.length) {
    back.forEach(row => removed.delete(row.key))
    void refreshInbox(new Set(back.map(row => row.profile)))
  }
}

function publish(): void {
  const loaded = pages.size > 0
  const lists = [...pages.values()].map(withoutRemoved)
  const empty = lists.every(page => !page.items.length)
  const allUnsupported = Boolean(scope?.profiles.every(profile => unsupported.has(profile)))
  const items = lists.flatMap(page => page.items).sort((a, b) => b.delivered_at - a.delivered_at)

  batch(() => {
    // `commit` keeps unchanged rows, so an unchanged answer is the same list: tell nobody.
    if (!sameList($inboxItems.get(), items)) {
      $inboxItems.set(items)
    }

    const waiting = [...pages.values()]
      .flatMap(page => page.waiting ?? [])
      .sort((a, b) => Number(a.blocks === 'nothing') - Number(b.blocks === 'nothing') || a.since - b.since)

    if (!sameList($inboxWaiting.get(), waiting)) {
      $inboxWaiting.set(waiting)
    }

    $inboxUnreadCount.set(lists.reduce((sum, page) => sum + page.unreadCount, 0))
    // An agent still loading or failing transiently says nothing about support.
    if (loaded || allUnsupported) {
      $inboxAvailable.set(loaded)
    }

    $inboxAnswers.set(
      new Map(
        scope?.profiles
          .filter(profile => !unsupported.has(profile))
          .map(profile => [profile, failed.has(profile) ? 'failed' : (pages.get(profile)?.answer ?? null)])
      )
    )
    $inboxLoaded.set(loaded)
    $inboxLoadError.set(empty && failed.size > 0)
    $inboxUnsupported.set(allUnsupported)
  })
}

// A started read settles when its (now discarded) reply lands; the rest never start.
function dropReads(): void {
  for (const read of reads.values()) {
    if (!read.started) {
      read.settle()
    }
  }

  reads.clear()
}

function enterScope(next: InboxScope): InboxScope {
  if (scope?.key === next.key) {
    return scope
  }

  // Keep the baseline, optimistic writes and last failure of owners that remain visible.
  for (const owners of [pages, failed, unsupported]) {
    for (const profile of owners.keys()) {
      if (scope?.connectionId !== next.connectionId || !next.profiles.includes(profile)) {
        owners.delete(profile)
      }
    }
  }

  scope = next
  dropReads()
  publish()

  return next
}

function isLive(start: InboxScope): boolean {
  return scope === start && start.key === currentScope().key
}

/** One result: its machine, agent and chat. */
export type InboxResultRef = Pick<InboxRow, 'connectionId' | 'profile' | 'session_id'>

const rowKey = ({ connectionId, profile, session_id }: InboxResultRef): string =>
  JSON.stringify([connectionId, profile, session_id])

/** The alert about one result: its in-app card and its system notification. */
export const inboxAlertId = (ref: InboxResultRef): string => `inbox:${rowKey(ref)}`

// An alert carries its result in the address, not in memory, so a click still finds it after a reload.
export function inboxResultPath({ connectionId, profile, session_id }: InboxResultRef): string {
  const params = new URLSearchParams({ result: session_id, agent: profile })

  if (connectionId) {
    params.set('machine', connectionId)
  }

  return `${INBOX_ROUTE}?${params}`
}

/** The result an alert's address names, if it names one. */
export function inboxResultFromSearch(search: string): InboxResultRef | null {
  const params = new URLSearchParams(search)
  const session_id = params.get('result')
  const profile = params.get('agent')

  return session_id && profile ? { connectionId: params.get('machine'), profile, session_id } : null
}

/** That result as its own agent lists it now, whichever agent is on screen; undefined once it is gone. */
export async function findInboxResult(ref: InboxResultRef): Promise<InboxRow | undefined> {
  const { connectionId, profile, session_id } = ref

  const { items } = await requestGatewayForAgent<InboxListResponse>(connectionId, profile, 'inbox.list', {
    limit: INBOX_LIST_LIMIT
  })

  const item = items.find(entry => entry.session_id === session_id)

  return item && { ...item, connectionId, key: rowKey(ref), profile }
}

function announce(fresh: InboxRow[]): void {
  if (!announces || !fresh.length) {
    return
  }

  const [first] = fresh
  const single = fresh.length === 1
  const title = single ? first.job_name : translateNow('inbox.newResultsTitle', fresh.length)
  const body = single ? first.preview || translateNow('inbox.noPreview') : translateNow('inbox.newResultsBody')

  // One result opens itself; several open the list.
  const activate = single ? inboxResultPath(first) : INBOX_ROUTE

  notify({
    action: { label: translateNow('artifactCard.open'), onClick: () => requestRoute(activate) },
    icon: 'inbox',
    id: single ? inboxAlertId(first) : undefined,
    kind: 'info',
    message: body,
    placement: 'bottom-right',
    title
  })
  // Global: a cron result belongs to no open chat. Fires only while Hermes is
  // in the background; a click takes the activate path.
  dispatchNativeNotification({
    activate,
    body,
    global: true,
    kind: 'inbox',
    tag: single ? inboxAlertId(first) : 'inbox',
    title
  })
}

/** The listed rows, each one as it was when nothing in it changed. */
function keepRows(
  before: null | undefined | WaitingRow[],
  items: WaitingItem[],
  toRow: (item: WaitingItem) => WaitingRow
): WaitingRow[] {
  const known = new Map(before?.map(row => [row.key, row]))

  return items.map(item => {
    const next = toRow(item)
    const old = known.get(next.key)

    // `choices` is a new array in every answer.
    return old && sameShallow({ ...old, choices: next.choices }, next) && sameList(old.choices, next.choices)
      ? old
      : next
  })
}

function commit(
  connectionId: null | string,
  profile: string,
  response: InboxListResponse,
  removals: SessionTombstoneGenerationSnapshot
): InboxRow[] {
  const previous = pages.get(profile)
  const pendingWrites = previous?.pendingWrites ?? new Map<string, { unread: boolean }>()
  const settled = previous?.settled ?? new Set<string>()
  const known = new Map(previous?.items.map(row => [row.key, row]))
  const newest = previous?.newest ?? -Infinity
  const fresh: InboxRow[] = []
  let unreadCount = response.unread_count ?? response.items.filter(item => item.unread).length

  const items = response.items.map(item => {
    const key = rowKey({ connectionId, profile, session_id: item.session_id })
    const written = pendingWrites.get(key)
    const unread = written?.unread ?? item.unread

    if (unread !== item.unread) {
      unreadCount += unread ? 1 : -1
    } else {
      pendingWrites.delete(key)
    }

    const archivable = Boolean(response.archive) && !item.running
    const next = { ...item, archivable, connectionId, key, profile, unread }
    const before = known.get(key)
    const row = before && sameShallow(before, next) ? before : next

    if (!row.running && !settled.has(key)) {
      settled.add(key)

      // An older one is not news: archiving made room for it in the window, or it was restored.
      if (previous && (known.has(key) || row.delivered_at >= newest)) {
        fresh.push(row)
      }
    }

    return row
  })

  pages.set(profile, {
    answer: ++answers,
    items,
    newest: Math.max(newest, ...items.map(item => item.delivered_at)),
    pendingWrites,
    removals,
    settled,
    unreadCount: Math.max(0, unreadCount),
    waiting:
      response.waiting === undefined
        ? null
        : keepRows(previous?.waiting, response.waiting, item => ({
            ...item,
            connectionId,
            key: JSON.stringify([connectionId, profile, item.id]),
            profile
          }))
  })

  return fresh
}

// An owner may need its own pooled socket. Bound concurrent leases, and don't
// start the rest of an old machine's queue after the user switches away.
const MAX_CONCURRENT_LISTS = 4

async function fetchOwner(start: InboxScope, profile: string): Promise<void> {
  const removals = captureSessionTombstoneGenerations()
  let fresh: InboxRow[]
  let hadResults: boolean

  try {
    const response = await requestGatewayForAgent<InboxListResponse>(start.connectionId, profile, 'inbox.list', {
      limit: INBOX_LIST_LIMIT
    })

    if (!isLive(start)) {
      return
    }

    hadResults = [...pages.values()].some(page => page.settled.size)
    fresh = commit(start.connectionId, profile, response, removals)
    failed.delete(profile)
    unsupported.delete(profile)
  } catch (error) {
    if (!isLive(start)) {
      return
    }

    if (isMissingRpcMethod(error)) {
      failed.delete(profile)
      unsupported.add(profile)
      pages.delete(profile)
    } else {
      // A transient error keeps this owner's last good page, if any.
      failed.add(profile)
      unsupported.delete(profile)
    }

    publish()

    return
  }

  // `commit` just settled these runs: no await may come between it and the alert,
  // or a scope change in the gap would lose the alert for good.
  if (announces && !hadResults && fresh.length) {
    recordIaAction('ia.first_result.proactive', 'state')
  }

  announce(fresh.filter(row => row.unread))
  publish()
}

async function runRead(start: InboxScope, profile: string, read: OwnerRead): Promise<void> {
  try {
    await fetchOwner(start, profile)
  } finally {
    if (scope !== start) {
      read.settle()
    } else {
      reads.delete(profile)

      if (read.again) {
        // Back of the line, so a busy agent cannot keep a slot from the others.
        reads.set(profile, { ...read, again: false, followUp: true, started: false })
      } else {
        read.settle()
      }

      startReads(start)
    }
  }
}

/** Fill the free slots, the active agent first so slow siblings cannot hold it back.
 *  Its follow-ups wait their turn. */
function startReads(start: InboxScope): void {
  const active = $activeGatewayProfile.get()
  const waiting = [...reads].filter(([, read]) => !read.started)
  const free = MAX_CONCURRENT_LISTS - (reads.size - waiting.length)

  waiting.sort(([a, ra], [b, rb]) => Number(b === active && !rb.followUp) - Number(a === active && !ra.followUp))

  for (const [profile, read] of waiting.slice(0, free)) {
    read.started = true
    void runRead(start, profile, read)
  }
}

/** Read the given visible agents (default: all), each on its own: an answer shows and
 *  alerts as it lands. Resolves once every agent asked for has nothing left to read,
 *  any follow-up included. */
export async function refreshInbox(profiles?: ReadonlySet<string>): Promise<void> {
  const start = enterScope(currentScope())
  const done: Promise<void>[] = []

  for (const profile of start.profiles) {
    if (profiles && !profiles.has(profile)) {
      continue
    }

    let read = reads.get(profile)

    if (!read) {
      let settle!: () => void
      const settled = new Promise<void>(resolve => (settle = resolve))
      read = { again: false, done: settled, followUp: false, settle, started: false }
      reads.set(profile, read)
    } else if (read.started) {
      read.again = true
    }

    done.push(read.done)
  }

  startReads(start)
  await Promise.all(done)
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

interface ReadWrite {
  item: InboxRow
  send: () => Promise<void>
  undo: () => boolean
}

/** Paint one row's new read state now; `send` saves it, `undo` puts it back. Null when nothing changes.
 *  An old failure cannot undo a newer write, nor paint over another scope. */
function beginWrite(item: InboxRow, read: boolean): null | ReadWrite {
  const { connectionId, profile, key } = item
  const page = pages.get(profile)

  const send = async () => {
    await requestGatewayForAgent<InboxReadResponse>(connectionId, profile, 'inbox.read', {
      read,
      session_id: item.session_id
    })
  }

  // An alert can open a result this window has not listed, or whose agent it does not show: nothing to
  // paint. A list read already under way may still say unread, so a visible agent is asked again after it.
  if (
    scope?.connectionId !== connectionId ||
    !scope.profiles.includes(profile) ||
    !page?.items.some(entry => entry.key === key)
  ) {
    return { item, send: () => send().then(() => void refreshInbox(new Set([profile]))), undo: () => true }
  }

  if (!isLive(scope) || !paintUnread(page, key, !read)) {
    return null
  }

  const write = { unread: !read }
  page.pendingWrites.set(key, write)

  return {
    item,
    send,
    undo: () => {
      const current = pages.get(profile)

      if (!scope || !isLive(scope) || current?.pendingWrites.get(key) !== write) {
        return false
      }

      current.pendingWrites.delete(key)
      paintUnread(current, key, read)

      return true
    }
  }
}

/** Mark only the clicked owner's run. */
export async function markInboxItemRead(item: InboxRow, read = true): Promise<void> {
  const write = beginWrite(item, read)

  try {
    await write?.send()
  } catch (error) {
    if (write?.undo()) {
      throw error
    }
  }
}

/** Answer one waiting item through its own gateway (`dismiss` drops a kept question), then list again. */
export async function answerWaiting(
  { connectionId, id, profile }: WaitingRow,
  reply: WaitingReply
): Promise<InboxAnswerResult> {
  const result = await requestGatewayForAgent<InboxAnswerResult>(connectionId, profile, 'inbox.answer', { id, ...reply })
  await refreshInbox(new Set([profile]))

  return result
}

const MAX_CONCURRENT_READS = 6

/** True while `markAllInboxRead` is saving. */
export const $inboxMarkingAll = atom(false)

/** Mark every listed unread row read, each on its own machine and agent. All rows change at once and are
 *  saved a few at a time; a result that lands meanwhile stays unread. Rows that could not be saved go back
 *  to unread, and the first such error is thrown once the rest are done. */
export async function markAllInboxRead(): Promise<void> {
  if ($inboxMarkingAll.get()) {
    return
  }

  const errors: unknown[] = []
  // Agents whose gateway stopped answering: each further row would wait out its own two-minute deadline.
  const silent = new Map<string, unknown>()
  let writes: ReadWrite[] = []
  let next = 0

  const saveRows = async () => {
    while (next < writes.length) {
      const { item, send, undo } = writes[next++]

      try {
        if (silent.has(item.profile)) {
          throw silent.get(item.profile)
        }

        await send()
      } catch (error) {
        if (error instanceof GatewayTransportError && error.kind === 'no_reply') {
          silent.set(item.profile, error)
        }

        if (undo()) {
          errors.push(error)
        }
      }
    }
  }

  batch(() => {
    $inboxMarkingAll.set(true)
    writes = $inboxItems
      .get()
      .filter(item => item.unread)
      .flatMap(item => beginWrite(item, true) ?? [])
  })

  try {
    await Promise.all(Array.from({ length: MAX_CONCURRENT_READS }, saveRows))
  } finally {
    $inboxMarkingAll.set(false)
  }

  if (errors.length) {
    throw errors[0]
  }
}

/** True unless every session id changed for this owner in a scoped notice is
 *  already known to be a non-cron chat of the SAME owner outside `$inboxItems`.
 *  Inbox only tracks cron runs (`gateway/session_inbox.py`), so routine
 *  chat/subagent activity need not call `inbox.list`. Unknown ids, another
 *  owner's row with the same id, missing `source` (older backends), and
 *  unscoped/full-refresh notices conservatively return `true`. */
function noticeMayAffectInbox(notice: SessionsChangeNotice, connectionId: null | string, profile: string): boolean {
  if (notice.fullRefresh || !notice.changes || notice.changes.length === 0) {
    return true
  }

  const target = normalizeChangeProfile(profile)
  const matching = notice.changes.filter(entry => normalizeChangeProfile(entry.profile) === target)

  if (matching.length === 0 || matching.some(entry => entry.fullRefresh)) {
    return true
  }

  const ids = matching.flatMap(entry => [...(entry.sessionIds ?? []), ...(entry.deletedIds ?? [])]).filter(Boolean)

  if (ids.length === 0) {
    return true
  }

  const inboxIds = new Set(
    [...$inboxItems.get(), ...$inboxWaiting.get()]
      .filter(entry => entry.connectionId === connectionId && entry.profile === profile)
      .map(entry => entry.session_id)
  )
  const ownerRows = [...$sessions.get(), ...$messagingSessions.get()].filter(
    row =>
      normalizeChangeProfile(row.profile) === target && changeNoticeConnectionMatches(row.connection_id, connectionId)
  )

  for (const id of ids) {
    if (inboxIds.has(id)) {
      return true
    }

    const row = ownerRows.find(candidate => sessionMatchesStoredId(candidate, id))

    if (!row || !row.source || row.source.trim().toLowerCase() === 'cron') {
      return true
    }
  }

  return false
}

/** Keep the inbox live for the window's life: refetch on gateway open and on
 *  scope change, on each (coalesced) `sessions.changed` tick that could touch
 *  an inbox run, and on a slow poll while the backend cannot push change events
 *  or several agents are visible. Call once at boot from each full-shell
 *  window; `announce` only in the one that owns alerts. */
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

    // The gateway pushes changes only for its own agent and those it has already
    // resolved for another call; reading a sibling's Inbox does not add it. With
    // several agents in view, a sibling's finished run may get no notice at all.
    if (open() && (!$changeEventsAvailable.get() || currentScope().profiles.length > 1)) {
      pollTimer = setInterval(refreshIfOpen, BACKSTOP_POLL_MS)
    }
  }

  const waitingTimer = setInterval(() => {
    if (!open() || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) {
      return
    }

    const due = [...pages].filter(([profile, page]) => page.waiting && !reads.has(profile)).map(([profile]) => profile)

    if (due.length) {
      void refreshInbox(new Set(due))
    }
  }, WAITING_POLL_MS)

  const changed = new Set<string>()
  const onTick = (tick: number) => {
    const { connectionId, profiles } = currentScope()
    const notice = sessionsChangeNoticeForTick(tick)

    for (const profile of profiles) {
      if (
        sessionsNoticeMatchesOwner(notice, connectionId, profile) &&
        noticeMayAffectInbox(notice, connectionId, profile)
      ) {
        changed.add(profile)
      }
    }

    if (changed.size && tickTimer === null) {
      const since = Date.now() - lastTickRefreshAt
      const delay = Math.max(TICK_COALESCE_MS, INBOX_TICK_MIN_GAP_MS - since)
      tickTimer = setTimeout(() => {
        tickTimer = null

        if (open() && changed.size) {
          lastTickRefreshAt = Date.now()
          void refreshInbox(changed)
        }

        changed.clear()
      }, delay)
    }
  }

  const onScopeOrState = () => {
    changed.clear()
    enterScope(currentScope())
    syncPoll()

    if (open()) {
      lastReturnRefreshAt = Date.now()
      void refreshInbox()
    }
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
    $sessionsChangeTick.listen(onTick),
    $removedSessionIds.listen(onRemovals)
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

  let stopPower: (() => void) | undefined

  if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    window.addEventListener('focus', onReturn)
    document.addEventListener('visibilitychange', onReturn)
    stopPower = window.hermesDesktop?.onPowerResume?.(onPowerResume)
  }

  onScopeOrState()

  return () => {
    clearInterval(waitingTimer)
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
  scope = undefined
  pages.clear()
  failed.clear()
  unsupported.clear()
  removed.clear()
  dropReads()
  announces = true
  $inboxAvailable.set(false)
  publish()
}
