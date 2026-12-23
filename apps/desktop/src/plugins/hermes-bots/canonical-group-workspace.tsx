import * as sdk from '@hermes/plugin-sdk'
import { atom, Button, host, LruCache, randomUuid, useValue } from '@hermes/plugin-sdk'
import { type ClipboardEvent, type DragEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { type CanonicalDriverStatus, CanonicalGroupCycle, CanonicalGroupNotices, CanonicalGroupTyping, canonicalMemberName, useCanonicalRoomLive, useSameValue } from './canonical-group-activity'
import { CanonicalGroupAttachments, type CanonicalGroupUploader } from './canonical-group-attachments'
import { type GroupMethods, offersGroupMethod, offersGroupSafetyMethod, useGroupMethods } from './canonical-group-capabilities'
import { CanonicalPendingCard, holdCanonicalRoomLive, publishCanonicalRoomLive, useStickToBottom } from './canonical-group-details'
import { CanonicalGroupHeader } from './canonical-group-header'
import { type CanonicalGroupEvent, CanonicalGroupHistory } from './canonical-group-history'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { markRoomLead } from './canonical-group-lead'
import { useCanonicalGroupMemberEditor } from './canonical-group-member-editor'
import { publishGroupOverview, unpublishGroupOverview } from './canonical-group-overview'
import { peerRenewalBeforeSend, usePeerRenewal } from './canonical-group-peer-join'
import { canonicalGroupKey, endCanonicalGroup, registerCanonicalGroup } from './canonical-group-registry'
import { CanonicalGroupRoomSettingsDialog } from './canonical-group-room-settings'
import { attemptCanonicalGroupSend, prepareCanonicalGroupSend, readCanonicalGroupSend, replaceCanonicalGroupSend, retireCanonicalGroupSend, withdrawCanonicalGroupSend } from './canonical-group-send'
import type { PreparedCanonicalGroupSend } from './canonical-group-send'
import { actCanonicalGroup, canonicalGroupProfileRoute, canonicalGroupRequest, disbandCanonicalGroup } from './canonical-groups'
import type { CanonicalGroupBinding, CanonicalPendingAction, CanonicalRoom, CanonicalRoomContext, CanonicalRoomMember } from './canonical-groups'
import { focusComposerEnd, GroupMentionInput } from './group-chat-parts'
import { RoomBotAvatar } from './group-room-avatar'
import type { MemberStatus } from './group-room-status'
import { fill, ROOM_COMPOSER_INPUT_CLASS, RoomClockActiveContext, RoomComposer, RoomReplyChip } from './group-room-ui'
import { useRoomComposerClaim } from './room-composer-claim'
import { useRoomEscapeStop } from './room-escape-stop'
import { retainRouteSocket } from './route-lease'

type RoomEvent = CanonicalGroupEvent
interface Attachment { attachment_id?: string; event_id?: string; kind: string; name: string; mime: string; size?: number }
interface RoomReply { member?: CanonicalRoomMember; name: string; quote: string; thread?: string }
interface RoomDriverStatus extends CanonicalDriverStatus<CanonicalPendingAction> {
  /** Continues a paused discussion may get; absent on runtimes without `groups.continue`. */
  max_continues?: number
  routing_modes?: string[]
}
interface Words { text: string; attachments: Attachment[] }
interface SendRun { stopped: boolean; posted: boolean; settled: Promise<boolean> }
interface RoomState {
  room: CanonicalRoom & { authority_epoch?: number; latest_seq?: number }
  context?: CanonicalRoomContext | null
  driver_status?: RoomDriverStatus
  change_events?: boolean
}

const sameGroupPayload = (payload: Record<string, unknown>, text: string, attachments: Attachment[], thread?: string) =>
  payload.text === text && JSON.stringify(payload.attachments ?? []) === JSON.stringify(attachments) &&
  // Preparing mints a thread for a new conversation, so only a reply's thread must match.
  (thread === undefined || payload.thread_id === thread)

// A backend that broadcasts groups.changed (groups.state says change_events) moves the view on push; the
// poll is then only a backstop for a lost signal (faster while work or approvals are active, slower while
// idle). Older and forwarded backends keep the 2 s poll.
export const ROOM_POLL_MS = 2000
export const ROOM_WORKING_BACKSTOP_MS = 30_000
/** Backstop while an idle group room is visible, focused or not (hidden tabs/windows pause completely). */
export const ROOM_VISIBLE_BACKSTOP_MS = 30_000
/** Idle backstop while visible (same 30 s focused or unfocused, so side-by-side windows stay fresh). */
export const ROOM_BACKSTOP_MS = ROOM_VISIBLE_BACKSTOP_MS
const ROOM_FOCUS_MIN_GAP_MS = 5_000

const EMPTY_EVENTS: RoomEvent[] = []

const isDocumentHidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden'

function useRoomActive(visible: boolean): boolean {
  const [hidden, setHidden] = useState(isDocumentHidden)

  useEffect(() => {
    if (typeof document === 'undefined') {return}
    const sync = () => setHidden(isDocumentHidden())
    document.addEventListener('visibilitychange', sync)
    sync()

    return () => document.removeEventListener('visibilitychange', sync)
  }, [])

  return visible && !hidden
}


/** One room read: `current` settles when it ends, `next` is the one read queued behind it, `answered` once its
 *  groups.state reply is in. */
type RoomRead = { current: Promise<void>; next?: Promise<void>; answered?: boolean }

interface RoomFeedSnapshot {
  state: RoomState | null
  events: RoomEvent[]
  readError: string
}

interface RoomFeedSubscriber {
  active: boolean
  invalidLogCursor: string
  readFailure: (error: unknown) => string
  onSnapshot: (snapshot: RoomFeedSnapshot) => void
}

const roomFeedKey = (binding: CanonicalGroupBinding) =>
  JSON.stringify([binding.connectionId, binding.profile, binding.roomId])

/** Shared feed for one canonical room `(connectionId, profile, roomId)` within a window: several open
 *  views share one read loop, one socket lease, one `groups.changed` listener, and one incremental log
 *  prefix. Pauses timers/listeners/lease while every view is hidden (or the window is hidden) and drops
 *  itself from `roomFeeds` once its last view unmounts. */
class SharedRoomFeed {
  state: RoomState | null = null
  private stateJson = ''
  private epoch: number | undefined = undefined
  log: RoomEvent[] = EMPTY_EVENTS
  readError = ''
  private changeEvents = false
  private lastFailed = false
  private revision = 0
  private reading: RoomRead | null = null
  private timer: ReturnType<typeof setTimeout> | undefined = undefined
  private release: (() => void) | null = null
  private leasing = false
  private started = false
  private generation = 0
  // The same broadcast reaches this window once per socket open to its backend: a broadcast_id this feed
  // already read for is a copy, and queues no second read. A push without one (an older backend) always reads.
  private seenBroadcasts = new LruCache<string, true>(64)
  private unsubscribe: (() => void) | undefined = undefined
  private unsubscribeReady: (() => void) | undefined = undefined
  private unsubscribeWake: (() => void) | undefined = undefined
  private lastReadAt = -Infinity
  readonly subscribers = new Set<RoomFeedSubscriber>()

  constructor(readonly key: string, readonly binding: CanonicalGroupBinding) {}

  snapshot(): RoomFeedSnapshot {
    return { state: this.state, events: this.log, readError: this.readError }
  }

  private emit() {
    const snap = this.snapshot()

    for (const sub of this.subscribers) {sub.onSnapshot(snap)}
  }

  private formatFailure(error: unknown): string {
    const sub = this.subscribers.values().next().value

    return sub ? sub.readFailure(error) : (error instanceof Error ? error.message : String(error))
  }

  private invalidCursorMessage(): string {
    const sub = this.subscribers.values().next().value

    return sub ? sub.invalidLogCursor : 'Invalid log cursor'
  }

  private backstopMs(): number {
    const driver = this.state?.driver_status
    const activeWork = Boolean(driver?.working || driver?.counts?.stopping || driver?.pending_actions?.length)

    return activeWork ? ROOM_WORKING_BACKSTOP_MS : ROOM_VISIBLE_BACKSTOP_MS
  }

  private schedule(failed: boolean) {
    this.lastFailed = failed
    clearTimeout(this.timer)
    this.timer = undefined

    if (!this.started) {return}
    // The slow backstop needs pushes that can arrive: a backend that sends them, and the route's socket
    // held open (the lease, below). A failed read retries on the fast poll, whoever started it.
    const delay = this.changeEvents && this.release && !failed ? this.backstopMs() : ROOM_POLL_MS
    this.timer = setTimeout(() => this.poll(), delay)
  }

  private lease() {
    if (this.release || this.leasing || !this.started) {return}
    this.leasing = true
    const gen = this.generation

    // groups.changed only reaches this window over an open socket to the room's backend; a secondary
    // route's socket otherwise closes between reads. A lease that lands after pause/close is let go.
    void retainRouteSocket(canonicalGroupProfileRoute(this.binding)).then(granted => {
      this.leasing = false

      if (!this.started || gen !== this.generation) {
        granted?.()

        return
      }

      this.release = granted

      // If the initial read finished before the lease resolved, upgrade the armed 2 s timer right away.
      if (granted && this.changeEvents && !this.lastFailed && !this.reading && this.timer !== undefined) {
        this.schedule(false)
      }
    })
  }

  // An untagged event comes from the local/legacy primary socket, which may carry this room's route too.
  private fromThisRoute(event: unknown) {
    const source = String((event as { connectionId?: string }).connectionId || '').trim()

    return !source || source === this.binding.connectionId
  }

  private start() {
    if (this.started) {return}
    this.started = true
    this.generation++
    const gen = this.generation

    this.unsubscribe = typeof host.onEvent === 'function'
      ? host.onEvent('groups.changed', event => {
        const { room_ids: rooms, broadcast_id: id } = (event as { payload?: { room_ids?: unknown; broadcast_id?: unknown } }).payload ?? {}

        if (!this.started || gen !== this.generation || !this.fromThisRoute(event) || (Array.isArray(rooms) && !rooms.includes(this.binding.roomId))) {return}

        if (typeof id === 'string' && id) {
          if (this.seenBroadcasts.has(id)) {return}

          this.seenBroadcasts.set(id, true)
        }

        this.poll()
      })
      : undefined

    // A reconnect loses every push sent while the route's socket was down: re-read now, not at the backstop.
    // A read dials the route itself: a gateway.ready before its groups.state reply is the read's own dial. One
    // after the reply is a real reconnect the read may have missed, but only while the lease holds the socket
    // open: without it every request redials, and re-reading on it would loop.
    this.unsubscribeReady = typeof host.onEvent === 'function'
      ? host.onEvent('gateway.ready', event => {
        if (!this.started || gen !== this.generation || !this.fromThisRoute(event)) {return}
        this.lease()

        if (!this.reading || (this.reading.answered && this.release)) {this.poll()}
      })
      : undefined

    const onFocus = () => {
      if (!this.started || gen !== this.generation || isDocumentHidden()) {return}

      if (Date.now() - this.lastReadAt >= ROOM_FOCUS_MIN_GAP_MS) {
        this.poll()
      }
    }

    const onPowerResume = () => {
      if (!this.started || gen !== this.generation) {return}
      this.poll()
    }

    if (typeof window !== 'undefined') {
      window.addEventListener('focus', onFocus)
      const offPower = window.hermesDesktop?.onPowerResume?.(onPowerResume)
      this.unsubscribeWake = () => {
        window.removeEventListener('focus', onFocus)
        offPower?.()
      }
    }

    this.lease()
    this.poll()
  }

  private stop() {
    if (!this.started) {return}
    this.started = false
    this.generation++
    this.revision++
    clearTimeout(this.timer)
    this.timer = undefined
    this.unsubscribe?.()
    this.unsubscribe = undefined
    this.unsubscribeReady?.()
    this.unsubscribeReady = undefined
    this.unsubscribeWake?.()
    this.unsubscribeWake = undefined
    this.release?.()
    this.release = null
    this.leasing = false
  }

  syncActive() {
    let anyActive = false

    for (const sub of this.subscribers) {
      if (sub.active) { anyActive = true; break }
    }

    if (anyActive) {this.start()} else {this.stop()}
  }

  subscribe(sub: RoomFeedSubscriber): () => void {
    this.subscribers.add(sub)
    this.syncActive()

    return () => {
      this.subscribers.delete(sub)

      if (this.subscribers.size === 0) {
        this.stop()
        roomFeeds.delete(this.key)
      } else {
        this.syncActive()
      }
    }
  }

  poll() {
    void this.refresh().catch(error => {
      if (!this.started) {return}
      const message = this.formatFailure(error)

      if (this.readError !== message) {
        this.readError = message
        this.emit()
      }
    })
  }

  // One room read at a time for every caller (poll, push, a mutation's settle, Refresh, settings saved). A call
  // during a read queues ONE read after it (shared by every caller that lands meanwhile) and resolves when that
  // read ends, so a caller never waits for a busy room to fall quiet and no two reads overlap.
  refresh(): Promise<void> {
    const flight = this.reading

    if (flight) {
      flight.next ??= flight.current.catch(() => undefined).then(() => this.started ? this.refresh() : undefined)

      return flight.next
    }

    // Published before its first request goes out, so an event that request causes (its own dial's
    // gateway.ready) already sees it in flight; `current` settles as the read does.
    let settle!: (outcome: Promise<void>) => void
    const read: RoomRead = { current: new Promise<void>(resolve => { settle = resolve }) }
    this.reading = read
    this.lastReadAt = Date.now()
    clearTimeout(this.timer)
    this.timer = undefined
    settle(this.readRoom(read).then(
      () => { this.schedule(false) },
      error => {
        this.schedule(true)

        throw new Error(this.formatFailure(error))
      }
    ).finally(() => { if (this.reading === read) {this.reading = null} }))

    return read.current
  }

  // After a mutation: a read in flight started before it, so its answer is dropped and one more read follows.
  refreshAfterChange(): Promise<void> {
    this.revision++

    return this.refresh()
  }

  // The log pages after `cursor`, each validated to start right after the last: collected, then joined onto
  // the applied prefix once instead of recopied per page.
  private async readLogAfter(cursor: number) {
    const pages: RoomEvent[][] = []

    for (;;) {
      const page = await canonicalGroupRequest<{ events: RoomEvent[]; has_more?: boolean }>(this.binding, 'groups.log', { room_id: this.binding.roomId, since_seq: cursor, limit: 100 })
      const fresh = roomLogPageAfter(cursor, page.events)

      // A hole, or a page that says there is more but brings nothing: the cursor cannot move.
      if (!fresh || (page.has_more && !fresh.length)) {throw new Error(this.invalidCursorMessage())}

      if (fresh.length) {
        pages.push(fresh)
        cursor = fresh[fresh.length - 1].seq
      }

      if (!page.has_more) {return pages}
    }
  }

  private async readColdLogPages(
    coldPage: Promise<{ error: unknown; ok: false } | { ok: true; page: { events: RoomEvent[]; has_more?: boolean } }>,
    latest: number | undefined
  ): Promise<RoomEvent[][]> {
    const outcome = await coldPage

    if (!outcome.ok) {throw outcome.error}
    const { page } = outcome
    const fresh = roomLogPageAfter(0, page.events)

    if (!fresh || (page.has_more && !fresh.length)) {throw new Error(this.invalidCursorMessage())}
    const pages: RoomEvent[][] = fresh.length ? [fresh] : []
    const cursor = fresh.length ? fresh[fresh.length - 1].seq : 0

    if (page.has_more || (typeof latest === 'number' && cursor < latest)) {
      pages.push(...await this.readLogAfter(cursor))
    }

    return pages
  }

  private commitRead(snapshot: RoomState, epoch: number | undefined, log: RoomEvent[], version: number) {
    if (this.subscribers.size === 0 || version !== this.revision) {return}
    this.epoch = epoch
    this.changeEvents = snapshot.change_events === true
    const nextJson = JSON.stringify(snapshot)
    const stateUnchanged = this.state !== null && nextJson === this.stateJson
    const logUnchanged = log === this.log
    const errorUnchanged = this.readError === ''
    this.log = log

    // An identical snapshot, log, and empty error keep the existing references and trigger zero re-renders.
    if (!stateUnchanged || !logUnchanged || !errorUnchanged) {
      if (!stateUnchanged) {
        this.state = snapshot
        this.stateJson = nextJson
      }

      this.readError = ''
      this.emit()
    }
  }

  private async readRoom(read: RoomRead) {
    const version = ++this.revision
    const isCold = this.log.length === 0
    // Start groups.state first, then pipeline the first log page beside it on a cold open (cursor 0)
    // so opening a room takes 1 RTT instead of 2. If groups.state reports an empty room (latest_seq === 0)
    // we skip it; if a message commits between the two frames (cursor < latest with !has_more), we fetch the tail.
    const statePromise = canonicalGroupRequest<RoomState>(this.binding, 'groups.state', { room_id: this.binding.roomId })
    const coldPage = isCold
      ? canonicalGroupRequest<{ events: RoomEvent[]; has_more?: boolean }>(this.binding, 'groups.log', { room_id: this.binding.roomId, since_seq: 0, limit: 100 }).then(
          page => ({ ok: true as const, page }),
          error => ({ ok: false as const, error })
        )
      : null
    const snapshot = await statePromise
    read.answered = true
    const { authority_epoch: epoch, latest_seq: latest } = snapshot.room ?? {}
    // The log only grows within one authority epoch. A new epoch (the room re-hosted) or a log behind the view
    // starts it again, even when the new log is as long as the old.
    const baseLog = epoch !== this.epoch || (latest ?? Infinity) < (this.log.at(-1)?.seq ?? 0) ? EMPTY_EVENTS : this.log
    // A state that names no event past the cursor (a status-only push, an idle backstop) reads no log page.
    const cursor = baseLog.at(-1)?.seq ?? 0
    const pages =
      latest === cursor
        ? []
        : coldPage && cursor === 0
          ? await this.readColdLogPages(coldPage, latest)
          : await this.readLogAfter(cursor)

    // Nothing new keeps the same array: status-only pushes and backstop polls allocate nothing per event.
    this.commitRead(snapshot, epoch, pages.length ? baseLog.concat(...pages) : baseLog, version)
  }
}

const roomFeeds = new Map<string, SharedRoomFeed>()

function acquireRoomFeed(binding: CanonicalGroupBinding): SharedRoomFeed {
  const key = roomFeedKey(binding)
  let feed = roomFeeds.get(key)

  if (!feed) {
    feed = new SharedRoomFeed(key, binding)
    roomFeeds.set(key, feed)
  }

  return feed
}

/** The events of one groups.log page read after `cursor`, or null when the page would leave a hole. The log
 *  is append-only with one seq per event, so a page applies only from cursor+1 on: an event the view already
 *  holds is skipped, and a gap is refused, so the view is always a prefix of the room log. */
export function roomLogPageAfter<T extends { seq: number }>(cursor: number, page: readonly T[]): null | T[] {
  const fresh = page.filter(event => event.seq > cursor)

  return fresh.every((event, index) => event.seq === cursor + index + 1) ? fresh : null
}

const canSendNow = (gate: { restored: boolean; busy: boolean; stopping: boolean; uploading: boolean; pending: boolean; draft: string; attachments: number; driver: boolean }) =>
  gate.restored && !gate.busy && !gate.stopping && !gate.uploading && gate.driver && (gate.pending || !!gate.draft.trim() || gate.attachments > 0)

// Both groups.send dispatchers mark a refusal raised before the user event committed (and only
// that) `admitted: false`: proof that this request posted nothing. A reason or code alone is not:
// the same `invalid_params` or 4111 can follow a committed event.
const admittedNothing = (error: unknown) =>
  (error as { data?: { admitted?: unknown } } | null)?.data?.admitted === false

interface HeldDraft { text: string; attachments: Attachment[]; reply: RoomReply | null }

/** Words already held (from an earlier converged Send) are this window's own and never replaced:
 *  newer words join them, so both come back once the room's intent is finished with. */
function holdDraft(held: HeldDraft | null, next: HeldDraft): HeldDraft {
  if (!held) {return next}
  const ids = new Set(held.attachments.map(attachment => attachment.attachment_id))

  return {
    text: [held.text, next.text].filter(text => text.trim()).join('\n\n'),
    attachments: [...held.attachments, ...next.attachments.filter(attachment => !attachment.attachment_id || !ids.has(attachment.attachment_id))],
    reply: held.reply
  }
}

/** A Send is delivered only by a receipt for this exact intent. */
function confirmSend(result: unknown, eventId: string, unconfirmed: string) {
  const receipt = result as { accepted?: unknown; client_event_id?: unknown } | null

  if (!receipt || typeof receipt !== 'object' || Array.isArray(receipt) ||
    (Object.hasOwn(receipt, 'accepted') && receipt.accepted !== true) || receipt.client_event_id !== eventId) {
    throw new Error(unconfirmed)
  }
}

const NO_MEMBERS: CanonicalRoomMember[] = []
const NO_OVERVIEW_OPEN = atom(false)
const NO_OVERVIEW_KEY = atom<null | string>(null)
const usePortalShell = 'usePortalShell' in sdk ? sdk.usePortalShell : undefined

function useGroupOverviewBridge({
  binding,
  busy,
  events,
  methods,
  openMembers,
  openSettings,
  paneId,
  refreshAfterChange,
  roomKey,
  roomWorking,
  scroller,
  settingsOpen,
  state,
  statuses,
  visible
}: {
  binding: CanonicalGroupBinding
  busy: boolean
  events: RoomEvent[]
  methods: GroupMethods
  openMembers?: (trigger: HTMLElement) => void
  openSettings: () => void
  paneId?: string
  refreshAfterChange: () => Promise<void>
  roomKey: string
  roomWorking: boolean
  scroller: React.RefObject<HTMLDivElement | null>
  settingsOpen: boolean
  state: RoomState | null
  statuses: Map<string, MemberStatus>
  visible: boolean
}) {
  const portal = usePortalShell?.() ?? false
  const hasActiveOverviewKey = Boolean(host.state && 'activeOverviewKey' in host.state && host.state.activeOverviewKey)
  const activeOverviewKey = useValue(hasActiveOverviewKey ? host.state.activeOverviewKey : NO_OVERVIEW_KEY)
  const overviewOpen = useValue(host.state && 'overviewOpen' in host.state && host.state.overviewOpen ? host.state.overviewOpen : NO_OVERVIEW_OPEN)
  const canManageMembers = Boolean(openMembers)

  const reviewAction = (action: CanonicalPendingAction) => {
    const card = scroller.current?.querySelector<HTMLElement>(
      `[data-pending-action="${action.kind}"][data-task-id="${action.task_id}"]`
    )

    card?.scrollIntoView?.({ block: 'center' })
    card?.focus?.({ preventScroll: true })
  }

  const actions = useRef({
    onManageMembers: openMembers,
    onOpenSettings: openSettings,
    onReviewAction: reviewAction,
    onSaved: refreshAfterChange
  })
  actions.current = {
    onManageMembers: openMembers,
    onOpenSettings: openSettings,
    onReviewAction: reviewAction,
    onSaved: refreshAfterChange
  }

  useEffect(() => {
    if (!visible || !state?.room) {
      unpublishGroupOverview(roomKey)

      return
    }

    publishGroupOverview({
      binding,
      busy,
      context: state.context,
      driver: state.driver_status,
      events,
      key: roomKey,
      methods,
      onManageMembers: canManageMembers ? trigger => actions.current.onManageMembers?.(trigger) : undefined,
      onOpenSettings: state.context != null ? () => actions.current.onOpenSettings() : undefined,
      onReviewAction: action => actions.current.onReviewAction(action),
      onSaved: () => actions.current.onSaved(),
      paneId,
      room: { ...state.room, members: markRoomLead(state.room.members, state.context) },
      statuses,
      working: roomWorking
    })
  }, [binding, busy, canManageMembers, events, methods, paneId, roomKey, roomWorking, state, statuses, visible])

  useEffect(() => () => unpublishGroupOverview(roomKey), [roomKey])

  const detailsOpen = portal ? (hasActiveOverviewKey ? activeOverviewKey === roomKey : overviewOpen) : settingsOpen

  const toggleOverview = () => {
    if (!portal) {
      if (state?.context != null) {
        openSettings()
      }

      return
    }

    if (typeof host.toggleOverviewPane === 'function') {
      host.toggleOverviewPane(paneId)
    }
  }

  return { detailsOpen, toggleOverview }
}

export function CanonicalGroupWorkspace({ binding, visible = true, onBack, onReplaced, paneId }: {
  binding: CanonicalGroupBinding; visible?: boolean; onBack?: () => void; onReplaced?: (key: string) => void; paneId?: string
}) {
  // Remount on identity changes: old polls and pending confirmations never cross rooms.
  return <CanonicalRoomView binding={binding} key={JSON.stringify([binding.connectionId, binding.profile, binding.roomId])} onBack={onBack} onReplaced={onReplaced} paneId={paneId} visible={visible} />
}


/** Above the room's composer: the reply chip and, while the mic is open, the dictation strip. */
function roomComposerAbove({ dictation, labels, onCancelReply, reply }: {
  dictation: sdk.SurfaceDictation
  labels: { cancelReply: string; replyingTo: string }
  onCancelReply: () => void
  reply: { name: string; quote: string } | null
}) {
  const recording = dictation.status !== 'idle'

  if (!reply && !recording) {return null}

  return <>
    {reply && <RoomReplyChip cancelLabel={labels.cancelReply} label={fill(labels.replyingTo, { name: reply.name })} onCancel={onCancelReply} quote={reply.quote} />}
    {recording && <sdk.DictationStrip activity={dictation.activity} cancel={dictation.cancel} onStop={dictation.dictate} onStopAndSend={dictation.stopAndSend} />}
  </>
}

function CanonicalRoomView({ binding: initialBinding, visible, onBack, onReplaced, paneId }: {
  binding: CanonicalGroupBinding; visible: boolean; onBack?: () => void; onReplaced?: (key: string) => void; paneId?: string
}) {
  const [binding] = useState(() => ({ ...initialBinding }))
  const active = useRoomActive(visible)
  const labels = useCanonicalGroupLabels()
  const methods = useGroupMethods(binding, active)
  const initialFeed = roomFeeds.get(roomFeedKey(binding))
  const [state, setState] = useState<RoomState | null>(() => initialFeed?.state ?? null)
  const [events, setEvents] = useState<RoomEvent[]>(() => initialFeed?.log ?? EMPTY_EVENTS)
  const [error, setError] = useState('')
  const [readError, setReadError] = useState(() => initialFeed?.readError ?? '')
  const [draft, setDraft] = useState('')
  const [attachments, setAttachments] = useState<Attachment[]>([])
  const [uploading, setUploading] = useState(false)
  const [restored, setRestored] = useState(false)
  const [journalError, setJournalError] = useState('')
  const [journalAttempt, setJournalAttempt] = useState(0)
  const [pending, setPending] = useState<PreparedCanonicalGroupSend | null>(null)
  // Only a journal entry found on mount is "restored"; this window's own in-flight send also sets `pending`.
  const [restoredPending, setRestoredPending] = useState(false)
  const uploader = useRef<CanonicalGroupUploader>(null)
  const [busy, setBusy] = useState(false)
  const busyRef = useRef(false)
  const alive = useRef(true)
  const [discard, setDiscard] = useState<CanonicalPendingAction | null>(null)
  const [stopping, setStopping] = useState(false)
  const stopPending = useRef(false)
  // One cancellation intent survives uncertain replies until new work starts or Stop is confirmed.
  const stopIntent = useRef<string | null>(null)
  const [notice, setNotice] = useState<'' | 'stopped'>('')
  const [sendHint, setSendHint] = useState('')
  // This window's typed draft while it sends the room's one pending intent another window prepared.
  const heldDraft = useRef<HeldDraft | null>(null)
  const [reply, setReply] = useState<RoomReply | null>(null)
  // A handed-back journal entry keeps its thread even without a visible reply chip.
  const draftThread = useRef<string | undefined>(undefined)
  const composerInput = useRef<HTMLTextAreaElement>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const scroller = useStickToBottom()
  // An intent handed back for editing (nothing of it admitted): the next Send replaces it.
  const editing = useRef<string | null>(null)
  // A delivered intent whose journal cleanup failed: retired before the next Send may prepare.
  const delivered = useRef<string | null>(null)
  // The Send in progress, which a Stop pressed now must cover; `settled` says whether it may have posted.
  const sending = useRef<SendRun | null>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- mounted lifetime, not a reactive store mirror
  useEffect(() => {
    alive.current = true

    return () => { alive.current = false }
  }, [])

  // Send stays locked until the journal is read: a pending intent must never be sent twice. A
  // failed read only reads again; it never writes, so a journal that recovers keeps its intent.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- journal hydration, not a reactive store mirror
  useEffect(() => {
    let cancelled = false
    setJournalError('')
    void readCanonicalGroupSend(binding).then(entry => {
      if (cancelled) {return}

      // An intent handed back for editing (nothing of it in the room) reopens as an editable draft.
      if (entry?.handedBack) {editing.current = entry.params.event_id}
      else if (entry) {
        setPending(entry)
        setRestoredPending(true)
      }

      if (entry) {
        draftThread.current = entry.params.payload.thread_id as string | undefined
        setDraft(String(entry.params.payload.text ?? ''))
        setAttachments((entry.params.payload.attachments as Attachment[] | undefined) ?? [])
      }

      setRestored(true)
    }).catch(e => { if (!cancelled) {setJournalError(e instanceof Error ? e.message : String(e))} })

    return () => { cancelled = true }
  }, [binding, journalAttempt])

  const readFailure = useCallback((error: unknown) => {
    const message = error instanceof Error ? error.message : String(error)

    return /timed out|timeout/i.test(message) ? labels.readTimedOut :
      [labels.readTimedOut, labels.invalidLogCursor].includes(message) ? message : labels.groupsUnreachable
  }, [labels.groupsUnreachable, labels.invalidLogCursor, labels.readTimedOut])

  const clearStopNoticeIfIdle = useCallback((next: RoomState | null) => {
    if (next?.driver_status && !next.driver_status.working && !next.driver_status.counts?.stopping &&
      !next.driver_status.pending_actions?.length) {
      setNotice(current => current === 'stopped' ? '' : current)
    }
  }, [])

  const feedRef = useRef<SharedRoomFeed | null>(null)
  const subscriberRef = useRef<RoomFeedSubscriber | null>(null)

  if (subscriberRef.current) {
    subscriberRef.current.invalidLogCursor = labels.invalidLogCursor
    subscriberRef.current.readFailure = readFailure
  }

  // Subscribe to the room's shared feed for this component's lifetime so several views of the same group
  // share one read loop, one lease, and one incremental log prefix. Toggling `active` (hidden tab/pane or
  // hidden window) pauses timers/listeners/lease while keeping the applied log for delta catch-up on return.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- shared feed subscription, not a store mirror
  useEffect(() => {
    const feed = acquireRoomFeed(binding)
    feedRef.current = feed
    const apply = (snap: RoomFeedSnapshot) => {
      setState(snap.state)
      setEvents(snap.events)
      setReadError(snap.readError)
      clearStopNoticeIfIdle(snap.state)
    }
    const sub: RoomFeedSubscriber = {
      active,
      invalidLogCursor: labels.invalidLogCursor,
      readFailure,
      onSnapshot: apply
    }
    subscriberRef.current = sub
    apply(feed.snapshot())
    const unsubscribe = feed.subscribe(sub)

    return () => {
      unsubscribe()

      if (subscriberRef.current === sub) {subscriberRef.current = null}

      if (feedRef.current === feed) {feedRef.current = null}
    }
    // The keyed parent freezes the authority binding for this lifetime; `active` updates in the effect below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [binding])

  useEffect(() => {
    const sub = subscriberRef.current
    const feed = feedRef.current

    if (!sub || !feed) {return}
    sub.active = active
    feed.syncActive()
  }, [active])

  const refresh = useCallback((): Promise<void> => {
    return (feedRef.current ?? acquireRoomFeed(binding)).refresh()
  }, [binding])

  const refreshAfterChange = useCallback((): Promise<void> => {
    return (feedRef.current ?? acquireRoomFeed(binding)).refreshAfterChange()
  }, [binding])

  const mutate = async (operation: () => Promise<unknown>, after: () => unknown = refreshAfterChange) => {
    if (busyRef.current) {return}
    busyRef.current = true
    setBusy(true)
    setError('')

    try { await operation();

 if (alive.current) {await after()} }
    catch (e) { if (alive.current) {setError(e instanceof Error ? e.message : String(e))} }
    finally {
      busyRef.current = false

      if (alive.current) {setBusy(false)}
    }
  }

  // The room's intent is finished with: this window's own words come back, else nothing.
  const releaseComposer = () => {
    const next = heldDraft.current
    heldDraft.current = null
    draftThread.current = undefined
    setPending(null)
    setReply(next?.reply ?? null)
    setRestoredPending(false)
    setDraft(next?.text ?? '')
    setAttachments(next?.attachments ?? [])
  }

  // Another window finished with this intent: resending it could post it twice, and so could
  // offering its words as a new message.
  const finishedElsewhere = () => {
    releaseComposer()
    setSendHint(labels.sendSettledElsewhere)
  }

  // A request of the intent provably posted nothing (`left`: requests that still may have, null when
  // another window finished with it). With none left its words come back for editing while the
  // journal keeps them, until a Send replaces them; this window's own held words wait until then.
  const settleUnsent = (exact: PreparedCanonicalGroupSend, words: Words, left: null | number | undefined, hint: string) => {
    if (left === null) {finishedElsewhere()}
    else if (left === 0) {
      editing.current = exact.params.event_id
      draftThread.current = exact.params.payload.thread_id as string | undefined
      setReply(current => current?.thread === draftThread.current ? current : null)
      setPending(null)
      setRestoredPending(false)
      setDraft(words.text)
      setAttachments(words.attachments)
      setSendHint(hint)
    } else {setSendHint(labels.sendMaybe)}
  }

  // Without the gateway's proof the request may have posted: Retry resends this exact intent,
  // which the gateway recognizes, so it is never posted twice. A proven refusal is fully explained
  // by the hint beside the restored draft; its raw reason code (`invalid_params`) is not shown.
  const settleFailedSend = async (exact: PreparedCanonicalGroupSend, words: Words, run: SendRun, error: unknown) => {
    run.posted = !admittedNothing(error)
    const left = run.posted ? undefined : await withdrawCanonicalGroupSend(exact.binding, exact.params.event_id).catch(() => undefined)

    if (alive.current) {settleUnsent(exact, words, left, labels.sendRefused)}

    if (run.posted) {throw error}
  }

  const retireDeliveredIntent = async () => {
    if (!pending && delivered.current) {
      await retireCanonicalGroupSend(binding, delivered.current)
      delivered.current = null
    }
  }

  const sendIntent = async (run: SendRun) => {
    await retireDeliveredIntent()
    const typed = { text: draft, attachments, thread_id: reply?.thread ?? draftThread.current }
    const replacing = editing.current
    const exact = pending ?? (replacing ? await replaceCanonicalGroupSend(binding, replacing, typed) : await prepareCanonicalGroupSend(binding, typed))
    editing.current = null

    if (!alive.current) {return}

    if (!exact) {
      // Another window finished with the intent being edited: these words may already be posted.
      setSendHint(labels.sendSettledElsewhere)

      return
    }

    // Another window won the room's slot: send its intent first, keep this window's words.
    if (!pending && !sameGroupPayload(exact.params.payload, draft, attachments, reply?.thread)) {
      heldDraft.current = holdDraft(heldDraft.current, { ...typed, reply })
    }

    const words = { text: String(exact.params.payload.text ?? ''), attachments: (exact.params.payload.attachments as Attachment[] | undefined) ?? [] }
    setPending(exact)
    setDraft(words.text)
    setAttachments(words.attachments)
    // Save before waiting; Stop can still hold this intent back.
    await peerRenewalBeforeSend(exact.binding, state, methods)

    if (!alive.current) {return}

    if (await attemptCanonicalGroupSend(exact.binding, exact.params.event_id) === null) {
      if (alive.current) {finishedElsewhere()}

      return
    }

    if (run.stopped) {
      // Stop came first: this request never leaves.
      const left = await withdrawCanonicalGroupSend(exact.binding, exact.params.event_id)

      if (alive.current) {settleUnsent(exact, words, left, labels.sendStopped)}

      return
    }

    run.posted = true

    try {
      confirmSend(await canonicalGroupRequest(exact.binding, 'groups.send', exact.params), exact.params.event_id, labels.unconfirmedSend)
    } catch (error) {
      return settleFailedSend(exact, words, run, error)
    }

    // A valid receipt is authoritative: a failed cleanup only defers it to this window's next Send.
    await retireCanonicalGroupSend(exact.binding, exact.params.event_id).catch(error => {
      delivered.current = exact.params.event_id
      console.warn('[canonical-group-send]', error)
    })

    if (alive.current) {releaseComposer()}
  }

  const send = () => {
    // A Stop still fencing behind the last Send would cancel this one too: it waits until Stop is done.
    if (!restored || busyRef.current || stopPending.current || uploading || !state?.driver_status || (!pending && !draft.trim() && !attachments.length)) {return}
    stopIntent.current = null
    setSendHint('')
    setNotice('')
    let settle!: (mayHavePosted: boolean) => void
    const run: SendRun = { stopped: false, posted: false, settled: new Promise<boolean>(resolve => { settle = resolve }) }
    sending.current = run
    void mutate(() => sendIntent(run).finally(() => {
      if (sending.current === run) {sending.current = null}
      settle(run.posted)
    }))
  }

  const requestStop = async (fresh = false) => {
    if (fresh) {stopIntent.current = null}
    const cancelId = stopIntent.current ??= randomUuid()
    const result = await canonicalGroupRequest<{ cancelled?: unknown } | undefined>(binding, 'groups.stop', { room_id: binding.roomId, cancel_id: cancelId })
    const cancelled = result?.cancelled

    if (typeof cancelled !== 'number' || !Number.isSafeInteger(cancelled) || cancelled < 0) {throw new Error(labels.pendingActionUnconfirmed)}

    if (stopIntent.current === cancelId) {stopIntent.current = null}

    return cancelled
  }

  // Stop has its own busy state: it stays available while a Send is in flight, and covers it. A
  // Send not yet sent is held back; one on the wire may post after this fence, so once it settles
  // (unless it provably posted nothing) a fresh cancel_id fences again behind it.
  const stop = async () => {
    if (stopPending.current) {return}
    stopPending.current = true
    const covered = sending.current

    if (covered) {covered.stopped = true}
    setStopping(true)
    setNotice('')
    setError('')

    try {
      // A retried Stop replays its lost id, which covers only work up to that first fence.
      const replay = stopIntent.current !== null
      const first = requestStop()
      first.catch(() => undefined)
      const cancelled = covered && await covered.settled ? await first.catch(() => 0) + await requestStop(true) : await first

      // The replay stopped nothing while the room still works: that work came after its fence.
      if (replay && !cancelled && state?.driver_status?.working) {await requestStop(true)}

      if (alive.current) {
        setNotice('stopped')
        await refreshAfterChange()

        if (alive.current) {clearStopNoticeIfIdle(feedRef.current?.state ?? null)}
      }
    } catch (e) {
      if (alive.current) {setError(e instanceof Error ? e.message : String(e))}
    } finally {
      stopPending.current = false

      if (alive.current) {setStopping(false)}
    }
  }

  const continueDiscussion = (discussionEventId: string) =>
    mutate(() => canonicalGroupRequest(binding, 'groups.continue', { room_id: binding.roomId, discussion_event_id: discussionEventId }))

  const act = (action: CanonicalPendingAction, choice?: 'once' | 'deny') =>
    mutate(() => {
      if (action.kind === 'retry') {stopIntent.current = null}

      return actCanonicalGroup(binding, action, choice).catch(error => {
        const reasons = new Map([
          ['session_busy', labels.discardStopPending],
          // Older members use the same reason as a network failure, with this detail on the wire.
          ['peer_unreachable', typeof error?.data?.detail === 'string' && error.data.detail.includes("gateway is too old to confirm this turn never started")
            ? labels.discardPeerUpdateRequired : labels.discardPeerUnreachable]
        ])

        const message = action.kind === 'discard' ? reasons.get(error?.data?.reason)
          : action.kind === 'retry' && error?.data?.reason === 'session_busy' ? labels.retryBusy : undefined

        const member = memberById.get(action.member_id)

        throw message ? new Error(message.replace('{name}', member ? canonicalMemberName(member) : action.member_id)) : error
      })
    })

  const rename = (name: string) =>
    void mutate(async () => {
      const { room } = await canonicalGroupRequest<{ room: CanonicalRoom }>(binding, 'groups.rename', { room_id: binding.roomId, event_id: randomUuid(), name })
      registerCanonicalGroup(binding, room)
    })

  // Rejects so ConfirmDialog stays open with the error; a disbanded room no longer reads back, so leave it.
  const end = async () => {
    if (!await disbandCanonicalGroup(binding, labels)) {throw new Error(labels.disbandUnconfirmed)}

    if (alive.current) {onBack?.()}
    endCanonicalGroup(binding)
    host.notify({ kind: 'success', message: labels.disbanded(state?.room.name || binding.roomName || '') })
  }

  usePeerRenewal(binding, state, methods, visible)

  const composerLocked = !restored || busy || !!pending
  const driver = state?.driver_status
  const members = useSameValue(state?.room.members ?? NO_MEMBERS)
  const { cycle, statuses, working } = useCanonicalRoomLive(events, driver, members, reply?.thread)
  const mentionMembers = members.map(member => ({ name: member.handle, handle: member.handle, display_name: member.display_name }))
  const memberById = new Map(members.map(member => [member.member_id, member]))
  const avatarFor = useCallback(
    (name: string, size: number, member?: CanonicalRoomMember) => <RoomBotAvatar connectionId={binding.connectionId} member={member} name={name} size={size} />,
    [binding.connectionId]
  )

  // The Bots list row reads this room's live state while it is open, and forgets it once it closes.
  useEffect(() => holdCanonicalRoomLive(binding), [binding])

  useEffect(() => {
    publishCanonicalRoomLive(binding, {
      working,
      failed: [...statuses.values()].some(status => status.kind === 'failed' || status.kind === 'unavailable'),
      needsYou: !!driver?.pending_actions?.length
    })
  })

  // Hover Reply: continue that message's thread, addressed to the member who wrote it.
  const replyTo = (member: CanonicalRoomMember | undefined, text: string, thread: string | undefined, author: string) => {
    setReply({ member, name: member ? canonicalMemberName(member) : author, quote: text.split('\n').map(line => line.trim()).find(Boolean) ?? '', thread })

    const activeMember = members.find(candidate => candidate.member_id === member?.member_id)

    if (activeMember) {
      const tag = `@${activeMember.handle}`
      setDraft(current => current.trimStart().startsWith(tag) ? current : `${tag} ${current}`)
    }

    focusComposerEnd(composerInput)
  }

  // Text pastes stay in the composer; only files go through the picker's upload.
  const attachTransfer = (event: ClipboardEvent | DragEvent, data: DataTransfer | null) => {
    const files = [...(data?.files ?? [])]

    if (!files.length) {return}
    event.preventDefault()

    if (!composerLocked && offersGroupMethod(methods, 'groups.attachment.upload')) {uploader.current?.upload(files)}
  }

  const canSend = canSendNow({ restored, busy, stopping, uploading, pending: !!pending, draft, attachments: attachments.length, driver: !!driver })
  const roomWorking = working || !!sending.current || stopping
  const canStopRoom = !!driver && offersGroupSafetyMethod(methods, 'groups.stop')
  const roomSurface = useRef<HTMLElement>(null)
  const dictation = useRoomComposerClaim(roomSurface, {
    composer: composerInput,
    draft,
    locked: composerLocked,
    owner: { connectionId: binding.connectionId, profile: binding.profile },
    send,
    setDraft,
    target: `group-room:${canonicalGroupKey(binding, binding.roomId)}`,
    upload: files => uploader.current?.upload(files),
    uploads: offersGroupMethod(methods, 'groups.attachment.upload')
  })
  useRoomEscapeStop(roomSurface, composerInput, {
    canStop: visible && canStopRoom && roomWorking && !stopping,
    dictating: dictation.status === 'recording',
    needsYou: !!driver?.pending_actions?.length,
    onStop: () => void stop()
  })

  const { memberEditor, openMembers } = useCanonicalGroupMemberEditor({
    binding, methods, onSaved: refreshAfterChange, room: state?.room,
    roomBusy: [busy, roomWorking, driver?.pending_actions?.length].some(Boolean), visible
  })

  const { detailsOpen, toggleOverview } = useGroupOverviewBridge({
    binding,
    busy,
    events,
    methods,
    openMembers,
    openSettings: () => setSettingsOpen(true),
    paneId,
    refreshAfterChange,
    roomKey: canonicalGroupKey(binding, binding.roomId),
    roomWorking,
    scroller,
    settingsOpen,
    state,
    statuses,
    visible
  })

  const historyActions = useRef({ continueDiscussion, replyTo, stop })
  historyActions.current = { continueDiscussion, replyTo, stop }
  const onHistoryReply = useCallback(
    (member: CanonicalRoomMember | undefined, text: string, thread: string | undefined, author: string) =>
      historyActions.current.replyTo(member, text, thread, author),
    []
  )
  const onHistoryContinue = useCallback((discussionEventId: string) => historyActions.current.continueDiscussion(discussionEventId), [])
  const onHistoryStop = useCallback(() => historyActions.current.stop(), [])
  const downloads = offersGroupMethod(methods, 'groups.attachment.download')
  const maxContinues = driver?.max_continues
  // Keep CanonicalGroupHistory as a plain function export (tests spy on it) and memoize its element so
  // status-only driver updates and unrelated re-renders do not re-render every message row.
  const historyNode = useMemo(
    () => <CanonicalGroupHistory avatarFor={avatarFor} binding={binding} disabled={!visible} downloads={downloads} events={events} members={members} onReply={onHistoryReply}
      pause={{ busy, maxContinues, onContinue: onHistoryContinue, onStop: onHistoryStop, stopping }} />,
    [avatarFor, binding, busy, downloads, events, maxContinues, members, onHistoryContinue, onHistoryReply, onHistoryStop, stopping, visible]
  )

  return <RoomClockActiveContext.Provider value={active}><section className="flex h-full min-h-0" data-room-surface="" ref={roomSurface}>
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <CanonicalGroupHeader binding={binding} busy={busy} canDisband={offersGroupMethod(methods, 'groups.disband')} canRename={offersGroupMethod(methods, 'groups.rename')}
        canStop={canStopRoom} detailsOpen={detailsOpen} driver={driver} methods={methods} onBack={onBack}
        onChanged={() => void refreshAfterChange().catch(e => setReadError(readFailure(e)))} onDetails={toggleOverview}
        onDisband={end} onManageMembers={openMembers} onRename={rename} onReplaced={onReplaced} onStop={() => void stop()}
        room={state ? { ...state.room, members: markRoomLead(state.room.members, state.context) } : undefined} statuses={statuses} stopping={stopping} working={roomWorking} />
      <CanonicalGroupNotices error={error} journalError={journalError} labels={labels}
        notice={notice ? labels[notice] : ''} onJournalReload={() => setJournalAttempt(value => value + 1)} onRefresh={() => void refresh().catch(e => setReadError(readFailure(e)))}
        readError={readError} unavailable={Boolean(state && !driver)} />
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4" data-room-transcript="" ref={scroller} role="log">
        {/* Anchored to the composer like a chat thread: a short room sits at the bottom, not the top. */}
        <div className="mx-auto flex min-h-full w-full max-w-[var(--portal-conversation-column,48rem)] flex-col justify-end gap-1.5 py-5" data-room-transcript-column="">
          {historyNode}
          <CanonicalGroupTyping connectionId={binding.connectionId} labels={labels} members={members} statuses={statuses} />
          {(driver?.pending_actions || []).map(action => {
            const member = memberById.get(action.member_id)
            const name = member ? canonicalMemberName(member) : action.member_id

            return <CanonicalPendingCard action={action} avatar={avatarFor(member?.profile || action.member_id, 24, member)} busy={busy}
              key={`${action.kind}:${action.task_id}:${action.execution_generation}`} labels={labels} methods={methods} name={name}
              onAct={act} onDiscard={() => setDiscard({ ...action })}
              onRefresh={() => void refresh().catch(e => setReadError(readFailure(e)))} />
          })}
          {discard && <div aria-label={labels.discardUnknown} className="mx-3 grid gap-2 rounded-xl bg-(--chrome-action-hover) px-3 py-2 text-xs" role="alertdialog">
            <p>{labels.discardWarning}</p>
            <div className="flex flex-wrap justify-end gap-1.5">
              <Button onClick={() => setDiscard(null)} size="sm" variant="text">{labels.cancel}</Button>
              <Button disabled={busy} onClick={() => { const exact = discard; setDiscard(null); void act(exact) }} size="sm" variant="destructive">{labels.confirmDiscard}</Button>
            </div>
          </div>}
        </div>
      </div>
      {restoredPending && <p className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)] px-4 pb-1 text-[0.6875rem] text-(--ui-text-tertiary)" role="status">{labels.restoredPendingSend}</p>}
      {sendHint && <p aria-live="polite" className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)] px-4 pb-1 text-xs text-(--ui-text-secondary)">{sendHint}</p>}
      <div className="px-4">
      <RoomComposer
        above={roomComposerAbove({ dictation, labels, onCancelReply: () => { draftThread.current = undefined; setReply(null) }, reply })}
        attach={<CanonicalGroupAttachments attachments={attachments} binding={binding} disabled={composerLocked} downloads={offersGroupMethod(methods, 'groups.attachment.download')} onChange={setAttachments} onUploadingChange={setUploading} ref={uploader} uploads={offersGroupMethod(methods, 'groups.attachment.upload')} />}
        canSend={canSend}
        className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)]"
        onDragOver={event => { if (event.dataTransfer.types.includes('Files')) {event.preventDefault()} }}
        onDrop={event => attachTransfer(event, event.dataTransfer)}
        onPaste={event => attachTransfer(event, event.clipboardData)}
        onSubmit={send}
        sendLabel={pending ? labels.retry : labels.send}
        status={<CanonicalGroupCycle cycle={cycle} driver={driver} labels={labels} members={members} statuses={statuses} />}>
        <GroupMentionInput aria-label={labels.groupMessage} className={ROOM_COMPOSER_INPUT_CLASS} disabled={composerLocked} handleFor={member => member.handle}
          members={mentionMembers} onChange={setDraft} onSubmitDraft={send} placeholder={labels.composerPlaceholder} ref={composerInput} value={draft} />
      </RoomComposer>
      </div>
    </div>
    {state?.room && <CanonicalGroupRoomSettingsDialog autoRouting={!!driver?.routing_modes?.includes('auto')} binding={binding} context={state.context} members={state.room.members} onClose={() => setSettingsOpen(false)} onSaved={refreshAfterChange} open={settingsOpen} />}
    {memberEditor}
  </section></RoomClockActiveContext.Provider>
}
