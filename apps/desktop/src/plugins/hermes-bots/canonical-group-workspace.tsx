import * as sdk from '@hermes/plugin-sdk'
import { atom, Button, host, LruCache, randomUuid, useValue } from '@hermes/plugin-sdk'
import {
  type ClipboardEvent,
  type DragEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import {
  type CanonicalDriverStatus,
  CanonicalGroupCycle,
  CanonicalGroupNotices,
  CanonicalGroupTyping,
  canonicalMemberName,
  useCanonicalRoomLive,
  useSameValue,
  withoutOfflineWaits
} from './canonical-group-activity'
import {
  type CanonicalGroupAttachment,
  CanonicalGroupAttachments,
  type CanonicalGroupUploader
} from './canonical-group-attachments'
import {
  type GroupMethods,
  offersGroupMethod,
  offersGroupSafetyMethod,
  useGroupMethods
} from './canonical-group-capabilities'
import { CanonicalPendingCard, useCanonicalRoomAttention, useStickToBottom } from './canonical-group-details'
import { type CanonicalGroupWords, editedReturnedSend, useCanonicalGroupDraft } from './canonical-group-draft'
import { CanonicalGroupHeader } from './canonical-group-header'
import { type CanonicalGroupEvent, CanonicalGroupHistory } from './canonical-group-history'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { markRoomLead } from './canonical-group-lead'
import {
  keepRoomLog,
  proveKeptLog,
  type ReadLogPage,
  readNewEvents,
  useAppliedLog,
  useLogBackfill
} from './canonical-group-log'
import { useCanonicalGroupMemberEditor } from './canonical-group-member-editor'
import { useShownMembers } from './canonical-group-names'
import { publishGroupOverview, unpublishGroupOverview } from './canonical-group-overview'
import { peerRenewalBeforeSend, usePeerRenewal } from './canonical-group-peer-join'
import {
  $roomMenuAction,
  canonicalGroupKey,
  endCanonicalGroup,
  refreshGatewayGroupRooms,
  registerCanonicalGroup
} from './canonical-group-registry'
import { CanonicalGroupRoomSettingsDialog } from './canonical-group-room-settings'
import {
  attemptCanonicalGroupSend,
  prepareCanonicalGroupSend,
  readCanonicalGroupSend,
  replaceCanonicalGroupSend,
  retireCanonicalGroupSend,
  withdrawCanonicalGroupSend
} from './canonical-group-send'
import type { PreparedCanonicalGroupSend } from './canonical-group-send'
import {
  actCanonicalGroup,
  canonicalGroupProfileRoute,
  canonicalGroupRequest,
  disbandCanonicalGroup
} from './canonical-groups'
import type {
  CanonicalGroupBinding,
  CanonicalPendingAction,
  CanonicalRoom,
  CanonicalRoomContext,
  CanonicalRoomMember
} from './canonical-groups'
import { focusComposerEnd, GroupMentionInput } from './group-chat-parts'
import { $groupMainTabsRev } from './group-panes'
import { RoomBotAvatar } from './group-room-avatar'
import type { MemberStatus } from './group-room-status'
import { fill, ROOM_COMPOSER_INPUT_CLASS, RoomComposer, RoomReplyChip } from './group-room-ui'
import { useRoomComposerClaim } from './room-composer-claim'
import { useRoomEscapeStop } from './room-escape-stop'
import { retainRouteSocket } from './route-lease'

type RoomEvent = CanonicalGroupEvent
type Attachment = CanonicalGroupAttachment
interface RoomDriverStatus extends CanonicalDriverStatus<CanonicalPendingAction> {
  /** Continues a paused discussion may get; absent on runtimes without `groups.continue`. */
  max_continues?: number
  routing_modes?: string[]
}
interface SendRun {
  stopped: boolean
  posted: boolean
  settled: Promise<boolean>
}
interface RoomState {
  room: CanonicalRoom & { authority_epoch?: number; latest_seq?: number; updated_at?: number }
  workspace?: string | null
  context?: CanonicalRoomContext | null
  driver_status?: RoomDriverStatus
  change_events?: boolean
}

// The folder is on the group chat's own machine: members there work in it, a member on another
// machine keeps its own. An older gateway does not list the method.
const supportsRoomWorkspace = (methods: GroupMethods, state: RoomState | null) =>
  methods?.has('groups.workspace.set') &&
  state?.driver_status &&
  Boolean(state.room.members?.some(member => member.target?.kind !== 'peer'))

const sameGroupPayload = (payload: Record<string, unknown>, text: string, attachments: Attachment[], thread?: string) =>
  payload.text === text &&
  JSON.stringify(payload.attachments ?? []) === JSON.stringify(attachments) &&
  // Preparing mints a thread for a new conversation, so only a reply's thread must match.
  (thread === undefined || payload.thread_id === thread)

const sendWords = ({ params: { payload } }: PreparedCanonicalGroupSend): CanonicalGroupWords => ({
  text: String(payload.text ?? ''),
  attachments: (payload.attachments as Attachment[] | undefined) ?? []
})

/** A Send that ended after its first view closed settles the shared draft: a reopened view unlocks with it. */
function shownIntent(intent: PreparedCanonicalGroupSend | null, restored: boolean, shownSend: string | undefined) {
  const pending = intent && intent.params.event_id === shownSend ? intent : null

  return { pending, restoredPending: restored && !!pending }
}

// A backend that broadcasts groups.changed (groups.state says change_events) moves the view on push; the
// poll is then only a backstop for a lost signal. Older backends keep the 2 s poll.
const ROOM_POLL_MS = 2000
const ROOM_BACKSTOP_MS = 15_000

/** One room read: `current` settles when it ends, `next` is the one read queued behind it, `answered` once its
 *  groups.state reply is in. */
type RoomRead = { current: Promise<void>; next?: Promise<void>; answered?: boolean }

const canSendNow = (gate: {
  restored: boolean
  busy: boolean
  stopping: boolean
  uploading: boolean
  pending: boolean
  draft: string
  attachments: number
  driver: boolean
}) =>
  gate.restored &&
  !gate.busy &&
  !gate.stopping &&
  !gate.uploading &&
  gate.driver &&
  (gate.pending || !!gate.draft.trim() || gate.attachments > 0)

// Both groups.send dispatchers mark a refusal raised before the user event committed (and only
// that) `admitted: false`: proof that this request posted nothing. A reason or code alone is not:
// the same `invalid_params` or 4111 can follow a committed event.
const admittedNothing = (error: unknown) =>
  (error as { data?: { admitted?: unknown } } | null)?.data?.admitted === false

/** A Send is delivered only by a receipt for this exact intent. */
function confirmSend(result: unknown, eventId: string, unconfirmed: string) {
  const receipt = result as { accepted?: unknown; client_event_id?: unknown } | null

  if (
    !receipt ||
    typeof receipt !== 'object' ||
    Array.isArray(receipt) ||
    (Object.hasOwn(receipt, 'accepted') && receipt.accepted !== true) ||
    receipt.client_event_id !== eventId
  ) {
    throw new Error(unconfirmed)
  }
}

const NO_MEMBERS: CanonicalRoomMember[] = []
const NO_OVERVIEW_OPEN = atom(false)
const NO_OVERVIEW_KEY = atom<null | string>(null)
const usePortalShell = 'usePortalShell' in sdk ? sdk.usePortalShell : undefined
const trackRoomView = 'trackRoomView' in sdk ? sdk.trackRoomView : undefined

function useGroupOverviewBridge({
  binding,
  busy,
  changeWorkspace,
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
  visible,
  workspaceBusy
}: {
  binding: CanonicalGroupBinding
  busy: boolean
  changeWorkspace: (cwd: string) => Promise<void>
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
  workspaceBusy: boolean
}) {
  const portal = usePortalShell?.() ?? false
  const hasActiveOverviewKey = Boolean(host.state && 'activeOverviewKey' in host.state && host.state.activeOverviewKey)
  const activeOverviewKey = useValue(hasActiveOverviewKey ? host.state.activeOverviewKey : NO_OVERVIEW_KEY)
  const overviewOpen = useValue(
    host.state && 'overviewOpen' in host.state && host.state.overviewOpen ? host.state.overviewOpen : NO_OVERVIEW_OPEN
  )
  const canManageMembers = Boolean(openMembers)

  const reviewAction = (action: CanonicalPendingAction) => {
    const card = scroller.current?.querySelector<HTMLElement>(
      `[data-pending-action="${action.kind}"][data-task-id="${action.task_id}"]`
    )

    card?.scrollIntoView?.({ block: 'center' })
    card?.focus?.({ preventScroll: true })
  }

  const actions = useRef({
    changeWorkspace,
    onManageMembers: openMembers,
    onOpenSettings: openSettings,
    onReviewAction: reviewAction,
    onSaved: refreshAfterChange
  })
  actions.current = {
    changeWorkspace,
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
      working: roomWorking,
      workspace:
        paneId && supportsRoomWorkspace(methods, state)
          ? {
              connectionId: binding.connectionId,
              profile: binding.profile,
              cwd: state.workspace ?? '',
              busy: workspaceBusy,
              change: cwd => actions.current.changeWorkspace(cwd)
            }
          : undefined
    })
  }, [
    binding,
    busy,
    canManageMembers,
    events,
    methods,
    paneId,
    roomKey,
    roomWorking,
    state,
    statuses,
    visible,
    workspaceBusy
  ])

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

export function CanonicalGroupWorkspace({
  binding,
  visible = true,
  onBack,
  onReplaced,
  paneId
}: {
  binding: CanonicalGroupBinding
  visible?: boolean
  onBack?: () => void
  onReplaced?: (key: string) => void
  paneId?: string
}) {
  // Remount on identity changes: old polls and pending confirmations never cross rooms.
  return (
    <CanonicalRoomView
      binding={binding}
      key={JSON.stringify([binding.connectionId, binding.profile, binding.roomId])}
      onBack={onBack}
      onReplaced={onReplaced}
      paneId={paneId}
      visible={visible}
    />
  )
}

/** Above the room's composer: the reply chip and, while the mic is open, the dictation strip. */
function roomComposerAbove({
  dictation,
  labels,
  onCancelReply,
  reply
}: {
  dictation: sdk.SurfaceDictation
  labels: { cancelReply: string; replyingTo: string }
  onCancelReply: () => void
  reply: { name: string; quote: string } | null
}) {
  const recording = dictation.status !== 'idle'

  if (!reply && !recording) {
    return null
  }

  return (
    <>
      {reply && (
        <RoomReplyChip
          cancelLabel={labels.cancelReply}
          label={fill(labels.replyingTo, { name: reply.name })}
          onCancel={onCancelReply}
          quote={reply.quote}
        />
      )}
      {recording && (
        <sdk.DictationStrip
          activity={dictation.activity}
          cancel={dictation.cancel}
          onStop={dictation.dictate}
          onStopAndSend={dictation.stopAndSend}
        />
      )}
    </>
  )
}

/** The room's current name on its tab, whoever renamed it. Read again on every tab open: opening a room
 *  that is already open puts back the name its opener knew. */
function useRoomTabTitle(paneId: string | undefined, name: string | undefined) {
  const opens = useValue($groupMainTabsRev)

  useEffect(() => {
    if (paneId && name && typeof host.setWorkspaceTitle === 'function') {
      host.setWorkspaceTitle(paneId, name)
    }
  }, [name, opens, paneId])
}

function CanonicalRoomView({
  binding: initialBinding,
  visible,
  onBack,
  onReplaced,
  paneId
}: {
  binding: CanonicalGroupBinding
  visible: boolean
  onBack?: () => void
  onReplaced?: (key: string) => void
  paneId?: string
}) {
  const [binding] = useState(() => ({ ...initialBinding }))
  const roomKey = canonicalGroupKey(binding, binding.roomId)
  const labels = useCanonicalGroupLabels()
  const methods = useGroupMethods(binding, visible)
  // The bots of this group chat open pages beside it only while a window has it open.
  useEffect(() => trackRoomView?.(binding.roomId, visible), [binding, visible])
  const [state, setState] = useState<RoomState | null>(null)
  useRoomTabTitle(paneId, state?.room?.name)
  const [events, setEvents] = useState<RoomEvent[]>([])
  const [error, setError] = useState('')
  const [readError, setReadError] = useState('')
  const {
    draft,
    attachments,
    reply,
    setDraft,
    setAttachments,
    setReply,
    shownSend,
    showSend,
    settleSend,
    storedDraft
  } = useCanonicalGroupDraft(roomKey)
  const [uploading, setUploading] = useState(false)
  const [restored, setRestored] = useState(false)
  const [journalError, setJournalError] = useState('')
  const [journalAttempt, setJournalAttempt] = useState(0)
  const [intent, setPending] = useState<PreparedCanonicalGroupSend | null>(null)
  // Only a journal entry found on mount is "restored"; this window's own in-flight send also sets `pending`.
  const [restoredIntent, setRestoredPending] = useState(false)
  const { pending, restoredPending } = shownIntent(intent, restoredIntent, shownSend)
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
  const revision = useRef(0)
  // A handed-back journal entry keeps its thread even without a visible reply chip.
  const draftThread = useRef<string | undefined>(undefined)
  const composerInput = useRef<HTMLTextAreaElement>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const startRename = useRef<() => void>(null)
  const menuAction = useValue($roomMenuAction)
  const [pendingAction, setPendingAction] = useState<typeof menuAction>(null)
  const [fresh, setFresh] = useState(false)
  useEffect(() => {
    if (!visible) {
      setFresh(false)
    }
    if (!visible || (menuAction && menuAction.key !== roomKey)) {
      setPendingAction(null)
      return
    }
    if (!menuAction || $roomMenuAction.get() !== menuAction) {
      return
    }
    // The navigation timeout must not limit a successful room's gateway read.
    $roomMenuAction.set(null)
    setPendingAction(menuAction)
  }, [menuAction, roomKey, visible])
  useEffect(() => {
    if (!visible || menuAction || !pendingAction || pendingAction.key !== roomKey) {
      return
    }
    if (!fresh || !state?.room || busy || (pendingAction.action === 'rename' && methods === undefined)) {
      return
    }
    setPendingAction(null)
    const settings = pendingAction.action === 'settings'
    if (settings ? state.context == null : !offersGroupMethod(methods, 'groups.rename')) {
      setError(`${settings ? labels.roomSettings : labels.rename}: ${labels.statusUnavailable}`)
    } else if (settings) {
      setSettingsOpen(true)
    } else {
      startRename.current?.()
    }
  }, [busy, fresh, labels, menuAction, methods, pendingAction, roomKey, state, visible])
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

    return () => {
      alive.current = false
      revision.current++
    }
  }, [])

  // Send stays locked until the journal is read: a pending intent must never be sent twice. A
  // failed read only reads again; it never writes, so a journal that recovers keeps its intent.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- journal hydration, not a reactive store mirror
  useEffect(() => {
    let cancelled = false
    setJournalError('')
    void readCanonicalGroupSend(binding)
      .then(entry => {
        if (cancelled) {
          return
        }

        const shown = storedDraft().send?.eventId

        // The kept draft shows a Send another window finished with. Only words changed here since stay,
        // and their next Send still hears that first.
        if (shown && shown !== entry?.params.event_id) {
          if (editedReturnedSend(storedDraft())) {
            editing.current = shown
          } else {
            settleSend(shown)
          }
        }

        // An intent handed back for editing (nothing of it in the room) reopens as an editable draft.
        if (entry?.handedBack) {
          editing.current = entry.params.event_id
        } else if (entry) {
          setPending(entry)
          setRestoredPending(true)
        }

        if (entry) {
          draftThread.current = entry.params.payload.thread_id as string | undefined

          const kept = storedDraft()
          const ours = kept.send?.eventId === entry.params.event_id
          const filled = !!kept.text.trim() || kept.attachments.length > 0

          // Words handed back for editing may have been edited here since: the kept draft is newer.
          if (!(entry.handedBack && ours && filled && editedReturnedSend(kept))) {
            showSend(entry.params.event_id, sendWords(entry), {
              hold:
                !ours &&
                (filled || !!kept.reply) &&
                !sameGroupPayload(entry.params.payload, kept.text, kept.attachments, kept.reply?.thread),
              returned: !!entry.handedBack
            })
          }
        }

        setRestored(true)
      })
      .catch(e => {
        if (!cancelled) {
          setJournalError(e instanceof Error ? e.message : String(e))
        }
      })

    return () => {
      cancelled = true
    }
  }, [binding, journalAttempt, settleSend, showSend, storedDraft])

  const readFailure = (error: unknown) => {
    const message = error instanceof Error ? error.message : String(error)

    return /timed out|timeout/i.test(message)
      ? labels.readTimedOut
      : [labels.readTimedOut, labels.invalidLogCursor].includes(message)
        ? message
        : labels.groupsUnreachable
  }

  // The applied log and its authority epoch, read only after its last seq (the cursor): a refresh asks for what
  // is new, not the whole room. A long room's first read brings its newest events; the backfill adds the rest.
  const { applied, unproven } = useAppliedLog(roomKey)
  const changeEvents = useRef(false)

  // One room read at a time for every caller (poll, push, a mutation's settle, Refresh, settings saved). A call
  // during a read queues ONE read after it (shared by every caller that lands meanwhile) and resolves when that
  // read ends, so a caller never waits for a busy room to fall quiet and no two reads overlap. A mutation's
  // settle drops the read in flight (refreshAfterChange).
  // `answered`: its groups.state reply is in, so a reconnect from here on may have lost pushes it did not see.
  const reading = useRef<RoomRead | null>(null)
  // The shown view's poll timer: every read clears it when it starts and re-arms it when it ends.
  const pollTimer = useRef<{ started: () => void; ended: (failed: boolean) => void } | null>(null)

  const refresh = (): Promise<void> => {
    const flight = reading.current

    if (flight) {
      flight.next ??= flight.current.catch(() => undefined).then(() => (alive.current ? refresh() : undefined))

      return flight.next
    }

    // Published before its first request goes out, so an event that request causes (its own dial's
    // gateway.ready) already sees it in flight; `current` settles as the read does.
    let settle!: (outcome: Promise<void>) => void
    const read: RoomRead = {
      current: new Promise<void>(resolve => {
        settle = resolve
      })
    }
    reading.current = read
    pollTimer.current?.started()
    settle(
      readRoom(read)
        .then(
          () => {
            pollTimer.current?.ended(!!applied.current.replaced)
          },
          error => {
            pollTimer.current?.ended(true)

            throw new Error(readFailure(error))
          }
        )
        .finally(() => {
          if (reading.current === read) {
            reading.current = null
          }
        })
    )

    return read.current
  }

  // After a mutation: a read in flight started before it, so its answer is dropped and one more read follows.
  const refreshAfterChange = () => {
    revision.current++

    return refresh()
  }

  const readPage: ReadLogPage = (since_seq, limit) =>
    canonicalGroupRequest(binding, 'groups.log', { room_id: binding.roomId, since_seq, limit })

  const { backfill, error: olderError } = useLogBackfill({
    alive,
    applied,
    describe: readFailure,
    invalidCursor: labels.invalidLogCursor,
    readPage,
    onFilled: log => {
      keepRoomLog(roomKey, applied.current)
      setEvents(log)
    },
    onRetry: () => {
      // A read in flight on a replaced log would put it back: its answer is dropped.
      if (applied.current.replaced) {
        revision.current++
      }
      pollTimer.current?.ended(true)
    }
  })

  const readRoom = async (read: RoomRead) => {
    const version = ++revision.current
    const answer = canonicalGroupRequest<RoomState>(binding, 'groups.state', { room_id: binding.roomId })
    const kept = unproven.current ? proveKeptLog(readPage, applied.current, labels.invalidLogCursor) : undefined
    const snapshot = await answer
    read.answered = true
    const room = snapshot.room ?? {}
    const { continues, pages } = await readNewEvents(readPage, applied.current, room, labels.invalidLogCursor, kept)

    if (alive.current && version === revision.current) {
      // Read again after the wait: the backfill may have put older events in front meanwhile.
      const held = continues ? applied.current.log : []
      // Nothing new keeps the same array: status-only pushes and backstop polls allocate nothing per event.
      const log = pages.length ? held.concat(...pages) : held

      // An unchanged log keeps its identity, so the derived history (handoffs, outcomes) is not recomputed.
      applied.current = { epoch: room.authority_epoch, log }
      unproven.current = false
      keepRoomLog(roomKey, applied.current)
      changeEvents.current = snapshot.change_events === true
      setState(snapshot)
      if (pollTimer.current) {
        setFresh(true)
      }

      // The stop notice tells people to use Retry or Discard on kept turns: it stays while any wait.
      if (
        snapshot.driver_status &&
        !snapshot.driver_status.working &&
        !snapshot.driver_status.counts?.stopping &&
        !snapshot.driver_status.pending_actions?.length
      ) {
        setNotice(current => (current === 'stopped' ? '' : current))
      }

      setEvents(log)
      setReadError('')
      void backfill()
    }
  }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- the shown view's poll timer, socket lease and push listeners
  useEffect(() => {
    if (!visible) {
      return
    }
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let release: (() => void) | null = null

    const poll = () => {
      void refresh().catch(e => {
        if (!cancelled) {
          setReadError(readFailure(e))
        }
      })
    }

    // A read that ends re-arms the one timer, so a push mid-wait restarts the wait. The slow backstop needs
    // pushes that can arrive: a backend that sends them, and the route's socket held open (the lease, below).
    // A failed read (the route may be down, so its pushes are lost too) retries on the fast poll, whoever
    // started it; each fast read dials the route, and that ready asks for a missing lease again.
    pollTimer.current = {
      started: () => clearTimeout(timer),
      ended: failed => {
        clearTimeout(timer)
        timer = setTimeout(poll, changeEvents.current && release && !failed ? ROOM_BACKSTOP_MS : ROOM_POLL_MS)
      }
    }

    // groups.changed only reaches this window over an open socket to the room's backend; a secondary
    // route's socket (a local room under a remote primary, too) otherwise closes between reads, and the
    // slow backstop would then be the only update. A lease that lands after the view closed is let go; one
    // that failed is asked for again when the route reconnects.
    let leasing = false

    const lease = () => {
      if (release || leasing) {
        return
      }
      leasing = true
      void retainRouteSocket(canonicalGroupProfileRoute(binding)).then(granted => {
        leasing = false

        if (cancelled) {
          granted?.()
        } else {
          release = granted
        }
      })
    }

    // An untagged event comes from the local/legacy primary socket, which may carry this room's route too.
    const fromThisRoute = (event: unknown) => {
      const source = String((event as { connectionId?: string }).connectionId || '').trim()

      return !source || source === binding.connectionId
    }

    // One naming rooms refreshes only their views (no list: something process-wide moved). The same broadcast
    // reaches this window once per socket open to its backend: a broadcast_id this view already read for is a
    // copy, and queues no second read. A push without one (an older backend) always reads.
    const seenBroadcasts = new LruCache<string, true>(64) // copies land ms apart: a short memory is enough

    const unsubscribe =
      typeof host.onEvent === 'function'
        ? host.onEvent('groups.changed', event => {
            const { room_ids: rooms, broadcast_id: id } =
              (event as { payload?: { room_ids?: unknown; broadcast_id?: unknown } }).payload ?? {}

            if (cancelled || !fromThisRoute(event) || (Array.isArray(rooms) && !rooms.includes(binding.roomId))) {
              return
            }

            if (typeof id === 'string' && id) {
              if (seenBroadcasts.has(id)) {
                return
              }

              seenBroadcasts.set(id, true)
            }

            poll()
          })
        : undefined

    // A reconnect loses every push sent while the route's socket was down: re-read now, not at the backstop.
    // A read dials the route itself: a gateway.ready before its groups.state reply is the read's own dial. One
    // after the reply is a real reconnect the read may have missed, but only while the lease holds the socket
    // open: without it every request (the read's log pages too) redials, so a ready during an answered read
    // is its own dial again, re-reading on it would loop, and no push could have reached a closed socket.
    const unsubscribeReady =
      typeof host.onEvent === 'function'
        ? host.onEvent('gateway.ready', event => {
            if (cancelled || !fromThisRoute(event)) {
              return
            }
            lease()

            if (!reading.current || (reading.current.answered && release)) {
              poll()
            }
          })
        : undefined

    lease()
    poll()

    return () => {
      cancelled = true
      revision.current++
      clearTimeout(timer)
      pollTimer.current = null
      unsubscribe?.()
      unsubscribeReady?.()
      release?.()
    }
    // The keyed parent freezes the authority binding for this lifetime.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visible])

  const mutate = async (operation: () => Promise<unknown>, after: () => unknown = refreshAfterChange) => {
    if (busyRef.current) {
      return
    }
    busyRef.current = true
    setBusy(true)
    setError('')

    try {
      await operation()

      if (alive.current) {
        await after()
      }
    } catch (e) {
      if (alive.current) {
        setError(e instanceof Error ? e.message : String(e))
      }
    } finally {
      busyRef.current = false

      if (alive.current) {
        setBusy(false)
      }
    }
  }

  // The room's intent is finished with: this window's own words come back, else nothing.
  const releaseComposer = (exact: PreparedCanonicalGroupSend) => {
    // Also after this view closed: only the draft that shows this very Send is settled.
    settleSend(exact.params.event_id)

    if (!alive.current) {
      return
    }
    draftThread.current = undefined
    setPending(null)
    setRestoredPending(false)
  }

  // Another window finished with this intent: resending it could post it twice, and so could
  // offering its words as a new message.
  const finishedElsewhere = (exact: PreparedCanonicalGroupSend) => {
    releaseComposer(exact)
    setSendHint(labels.sendSettledElsewhere)
  }

  // A request of the intent provably posted nothing (`left`: requests that still may have, null when
  // another window finished with it). With none left its words come back for editing while the
  // journal keeps them, until a Send replaces them; this window's own held words wait until then.
  const settleUnsent = (
    exact: PreparedCanonicalGroupSend,
    words: CanonicalGroupWords,
    left: null | number | undefined,
    hint: string
  ) => {
    if (left === null) {
      finishedElsewhere(exact)
    } else if (left === 0) {
      editing.current = exact.params.event_id
      draftThread.current = exact.params.payload.thread_id as string | undefined
      setReply(current => (current?.thread === draftThread.current ? current : null))
      setPending(null)
      setRestoredPending(false)
      showSend(exact.params.event_id, words, { returned: true })
      setSendHint(hint)
    } else {
      setSendHint(labels.sendMaybe)
    }
  }

  // Without the gateway's proof the request may have posted: Retry resends this exact intent,
  // which the gateway recognizes, so it is never posted twice. A proven refusal is fully explained
  // by the hint beside the restored draft; its raw reason code (`invalid_params`) is not shown.
  const settleFailedSend = async (
    exact: PreparedCanonicalGroupSend,
    words: CanonicalGroupWords,
    run: SendRun,
    error: unknown
  ) => {
    run.posted = !admittedNothing(error)
    const left = run.posted
      ? undefined
      : await withdrawCanonicalGroupSend(exact.binding, exact.params.event_id).catch(() => undefined)

    if (alive.current) {
      settleUnsent(exact, words, left, labels.sendRefused)
    }

    if (run.posted) {
      throw error
    }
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
    const exact =
      pending ??
      (replacing
        ? await replaceCanonicalGroupSend(binding, replacing, typed)
        : await prepareCanonicalGroupSend(binding, typed))
    editing.current = null

    if (!exact) {
      // Another window finished with the intent being edited: these words may already be posted.
      setSendHint(labels.sendSettledElsewhere)

      return
    }

    const words = sendWords(exact)
    // Another window won the room's slot: send its intent first, keep this window's words.
    showSend(exact.params.event_id, words, {
      hold: !pending && !sameGroupPayload(exact.params.payload, draft, attachments, reply?.thread)
    })

    if (!alive.current) {
      return
    }
    setPending(exact)
    // Save before waiting; Stop can still hold this intent back.
    await peerRenewalBeforeSend(exact.binding, state, methods)

    if (!alive.current) {
      return
    }

    if ((await attemptCanonicalGroupSend(exact.binding, exact.params.event_id)) === null) {
      finishedElsewhere(exact)

      return
    }

    if (run.stopped) {
      // Stop came first: this request never leaves.
      const left = await withdrawCanonicalGroupSend(exact.binding, exact.params.event_id)

      if (alive.current) {
        settleUnsent(exact, words, left, labels.sendStopped)
      }

      return
    }

    run.posted = true

    try {
      confirmSend(
        await canonicalGroupRequest(exact.binding, 'groups.send', exact.params),
        exact.params.event_id,
        labels.unconfirmedSend
      )
    } catch (error) {
      return settleFailedSend(exact, words, run, error)
    }

    // A valid receipt is authoritative: a failed cleanup only defers it to this window's next Send.
    await retireCanonicalGroupSend(exact.binding, exact.params.event_id).catch(error => {
      delivered.current = exact.params.event_id
      console.warn('[canonical-group-send]', error)
    })

    releaseComposer(exact)
  }

  const send = () => {
    // A Stop still fencing behind the last Send would cancel this one too: it waits until Stop is done.
    if (
      !restored ||
      busyRef.current ||
      stopPending.current ||
      uploading ||
      !state?.driver_status ||
      (!pending && !draft.trim() && !attachments.length)
    ) {
      return
    }
    stopIntent.current = null
    setSendHint('')
    setNotice('')
    let settle!: (mayHavePosted: boolean) => void
    const run: SendRun = {
      stopped: false,
      posted: false,
      settled: new Promise<boolean>(resolve => {
        settle = resolve
      })
    }
    sending.current = run
    void mutate(() =>
      sendIntent(run).finally(() => {
        if (sending.current === run) {
          sending.current = null
        }
        settle(run.posted)
      })
    )
  }

  const requestStop = async (fresh = false) => {
    if (fresh) {
      stopIntent.current = null
    }
    const cancelId = (stopIntent.current ??= randomUuid())
    const result = await canonicalGroupRequest<{ cancelled?: unknown } | undefined>(binding, 'groups.stop', {
      room_id: binding.roomId,
      cancel_id: cancelId
    })
    const cancelled = result?.cancelled

    if (typeof cancelled !== 'number' || !Number.isSafeInteger(cancelled) || cancelled < 0) {
      throw new Error(labels.pendingActionUnconfirmed)
    }

    if (stopIntent.current === cancelId) {
      stopIntent.current = null
    }

    return cancelled
  }

  // Stop has its own busy state: it stays available while a Send is in flight, and covers it. A
  // Send not yet sent is held back; one on the wire may post after this fence, so once it settles
  // (unless it provably posted nothing) a fresh cancel_id fences again behind it.
  const stop = async () => {
    if (stopPending.current) {
      return
    }
    stopPending.current = true
    const covered = sending.current

    if (covered) {
      covered.stopped = true
    }
    setStopping(true)
    setNotice('')
    setError('')

    try {
      // A retried Stop replays its lost id, which covers only work up to that first fence.
      const replay = stopIntent.current !== null
      const first = requestStop()
      first.catch(() => undefined)
      const cancelled =
        covered && (await covered.settled) ? (await first.catch(() => 0)) + (await requestStop(true)) : await first

      // The replay stopped nothing while the room still works: that work came after its fence.
      if (replay && !cancelled && state?.driver_status?.working) {
        await requestStop(true)
      }

      if (alive.current) {
        setNotice('stopped')
        await refreshAfterChange()
      }
    } catch (e) {
      if (alive.current) {
        setError(e instanceof Error ? e.message : String(e))
      }
    } finally {
      stopPending.current = false

      if (alive.current) {
        setStopping(false)
      }
    }
  }

  const continueDiscussion = (discussionEventId: string) =>
    mutate(() =>
      canonicalGroupRequest(binding, 'groups.continue', {
        room_id: binding.roomId,
        discussion_event_id: discussionEventId
      })
    )

  const act = (action: CanonicalPendingAction, choice?: 'once' | 'deny') =>
    mutate(() => {
      if (action.kind === 'retry') {
        stopIntent.current = null
      }

      return actCanonicalGroup(binding, action, choice).catch(error => {
        const reasons = new Map([
          ['session_busy', labels.discardStopPending],
          // Older members use the same reason as a network failure, with this detail on the wire.
          [
            'peer_unreachable',
            typeof error?.data?.detail === 'string' &&
            error.data.detail.includes('gateway is too old to confirm this turn never started')
              ? labels.discardPeerUpdateRequired
              : labels.discardPeerUnreachable
          ]
        ])

        const message =
          action.kind === 'discard'
            ? reasons.get(error?.data?.reason)
            : action.kind === 'retry' && error?.data?.reason === 'session_busy'
              ? labels.retryBusy
              : undefined

        const member = memberById.get(action.member_id)

        throw message
          ? new Error(message.replace('{name}', member ? canonicalMemberName(member) : action.member_id))
          : error
      })
    })

  const rename = (name: string) =>
    void mutate(async () => {
      const { room } = await canonicalGroupRequest<{ room: CanonicalRoom }>(binding, 'groups.rename', {
        room_id: binding.roomId,
        event_id: randomUuid(),
        name
      })
      registerCanonicalGroup(binding, room)
      refreshGatewayGroupRooms()
    })

  // Rejects so ConfirmDialog stays open with the error; a disbanded room no longer reads back, so leave it.
  const end = async () => {
    if (!(await disbandCanonicalGroup(binding, labels))) {
      throw new Error(labels.disbandUnconfirmed)
    }

    if (alive.current) {
      onBack?.()
    }
    endCanonicalGroup(binding)
    host.notify({ kind: 'success', message: labels.disbanded(state?.room.name || binding.roomName || '') })
  }

  usePeerRenewal(binding, state, methods, visible)

  const composerLocked = !restored || busy || !!pending
  const driver = state?.driver_status
  const members = useShownMembers(binding.connectionId, useSameValue(state?.room.members ?? NO_MEMBERS))
  const live = useMemo(() => withoutOfflineWaits(driver), [driver])
  const { cycle, statuses, working } = useCanonicalRoomLive(events, live, members, reply?.thread)
  const mentionMembers = members.map(member => ({
    name: member.handle,
    handle: member.handle,
    display_name: member.display_name
  }))
  const memberById = new Map(members.map(member => [member.member_id, member]))

  useCanonicalRoomAttention(binding, paneId, driver?.pending_actions, {
    working,
    failed: [...statuses.values()].some(status => status.kind === 'failed' || status.kind === 'unavailable'),
    needsYou: !!driver?.pending_actions?.length
  })

  const avatarFor = useCallback(
    (name: string, size: number, member?: CanonicalRoomMember) => (
      <RoomBotAvatar connectionId={binding.connectionId} member={member} name={name} size={size} />
    ),
    [binding.connectionId]
  )

  // Keep draft-only edits out of the transcript. Buttons call the latest committed actions.
  const historyActions = useRef({ continueDiscussion, stop })
  useLayoutEffect(() => {
    historyActions.current = { continueDiscussion, stop }
  })
  const downloads = offersGroupMethod(methods, 'groups.attachment.download')
  const maxContinues = driver?.max_continues
  const history = useMemo(() => {
    // Hover Reply: continue that message's thread, addressed to the member who wrote it.
    const replyTo = (
      member: CanonicalRoomMember | undefined,
      text: string,
      thread: string | undefined,
      author: string
    ) => {
      setReply({
        member,
        name: member ? canonicalMemberName(member) : author,
        quote:
          text
            .split('\n')
            .map(line => line.trim())
            .find(Boolean) ?? '',
        thread
      })

      const activeMember = members.find(candidate => candidate.member_id === member?.member_id)

      if (activeMember) {
        const tag = `@${activeMember.handle}`
        setDraft(current => (current.trimStart().startsWith(tag) ? current : `${tag} ${current}`))
      }

      focusComposerEnd(composerInput)
    }

    return (
      <CanonicalGroupHistory
        avatarFor={avatarFor}
        binding={binding}
        disabled={!visible}
        downloads={downloads}
        events={events}
        members={members}
        onReply={replyTo}
        pause={{
          busy,
          maxContinues,
          onContinue: id => historyActions.current.continueDiscussion(id),
          onStop: () => historyActions.current.stop(),
          stopping
        }}
        scroller={scroller}
      />
    )
  }, [
    avatarFor,
    binding,
    busy,
    downloads,
    events,
    maxContinues,
    members,
    scroller,
    setDraft,
    setReply,
    stopping,
    visible
  ])

  // Text pastes stay in the composer; only files go through the picker's upload.
  const attachTransfer = (event: ClipboardEvent | DragEvent, data: DataTransfer | null) => {
    const files = [...(data?.files ?? [])]

    if (!files.length) {
      return
    }
    event.preventDefault()

    if (!composerLocked && offersGroupMethod(methods, 'groups.attachment.upload')) {
      uploader.current?.upload(files)
    }
  }

  const canSend = canSendNow({
    restored,
    busy,
    stopping,
    uploading,
    pending: !!pending,
    draft,
    attachments: attachments.length,
    driver: !!driver
  })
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
    onStop: () => void stop(),
    takeBackSend: dictation.takeBackSend
  })

  const roomBusy = [busy, roomWorking, driver?.pending_actions?.length].some(Boolean)
  const { memberEditor, openMembers } = useCanonicalGroupMemberEditor({
    binding,
    methods,
    onSaved: refreshAfterChange,
    room: state?.room,
    roomBusy,
    visible
  })

  const workspaceBusy = [roomBusy, driver?.blocked, !restored, journalError, pending, readError].some(Boolean)
  const changeWorkspace = async (cwd: string) => {
    // The menu locks while the group chat is busy; a turn that starts under an open picker is refused by the owner.
    if (!alive.current || !supportsRoomWorkspace(methods, state)) {
      return
    }

    await mutate(async () => {
      const result = await canonicalGroupRequest<{ workspace: string }>(binding, 'groups.workspace.set', {
        room_id: binding.roomId,
        event_id: randomUuid(),
        cwd
      })

      if (typeof result?.workspace !== 'string') {
        throw new Error(labels.pendingActionUnconfirmed)
      }
      if (alive.current) {
        setState(current => current && { ...current, workspace: result.workspace })
      }
    })
  }

  const { detailsOpen, toggleOverview } = useGroupOverviewBridge({
    binding,
    busy,
    changeWorkspace,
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
    visible,
    workspaceBusy
  })

  return (
    <section className="flex h-full min-h-0" data-room-surface="" ref={roomSurface}>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <CanonicalGroupHeader
          binding={binding}
          busy={busy}
          canDisband={offersGroupMethod(methods, 'groups.disband')}
          canRename={offersGroupMethod(methods, 'groups.rename')}
          canStop={canStopRoom}
          detailsOpen={detailsOpen}
          driver={driver}
          methods={methods}
          onBack={onBack}
          onChanged={() => void refreshAfterChange().catch(e => setReadError(readFailure(e)))}
          onDetails={toggleOverview}
          onDisband={end}
          onManageMembers={openMembers}
          onRename={rename}
          onReplaced={onReplaced}
          onStop={() => void stop()}
          room={state ? { ...state.room, members: markRoomLead(state.room.members, state.context) } : undefined}
          startRenameRef={startRename}
          statuses={statuses}
          stopping={stopping}
          working={roomWorking}
        />
        <CanonicalGroupNotices
          error={error}
          journalError={journalError}
          labels={labels}
          notice={notice ? labels[notice] : ''}
          onJournalReload={() => setJournalAttempt(value => value + 1)}
          onRefresh={() => void refresh().catch(e => setReadError(readFailure(e)))}
          readError={readError || olderError}
          unavailable={Boolean(state && !driver)}
        />
        <div
          className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4"
          data-room-transcript=""
          ref={scroller}
          role="log"
        >
          {/* Anchored to the composer like a chat thread: a short room sits at the bottom, not the top. */}
          <div
            className="mx-auto flex min-h-full w-full max-w-[var(--portal-conversation-column,48rem)] flex-col justify-end gap-1.5 py-5"
            data-room-transcript-column=""
          >
            {history}
            <CanonicalGroupTyping
              connectionId={binding.connectionId}
              labels={labels}
              members={members}
              statuses={statuses}
            />
            {(driver?.pending_actions || []).map(action => {
              const member = memberById.get(action.member_id)
              const name = member ? canonicalMemberName(member) : action.member_id

              return (
                <CanonicalPendingCard
                  action={action}
                  avatar={avatarFor(member?.profile || action.member_id, 24, member)}
                  busy={busy}
                  key={`${action.kind}:${action.task_id}:${action.execution_generation}`}
                  labels={labels}
                  methods={methods}
                  name={name}
                  onAct={act}
                  onDiscard={() => setDiscard({ ...action })}
                  onRefresh={() => void refresh().catch(e => setReadError(readFailure(e)))}
                />
              )
            })}
            {discard && (
              <div
                aria-label={labels.discardUnknown}
                className="mx-3 grid gap-2 rounded-xl bg-(--chrome-action-hover) px-3 py-2 text-xs"
                role="alertdialog"
              >
                <p>{labels.discardWarning}</p>
                <div className="flex flex-wrap justify-end gap-1.5">
                  <Button onClick={() => setDiscard(null)} size="sm" variant="text">
                    {labels.cancel}
                  </Button>
                  <Button
                    disabled={busy}
                    onClick={() => {
                      const exact = discard
                      setDiscard(null)
                      void act(exact)
                    }}
                    size="sm"
                    variant="destructive"
                  >
                    {labels.confirmDiscard}
                  </Button>
                </div>
              </div>
            )}
          </div>
        </div>
        {restoredPending && (
          <p
            className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)] px-4 pb-1 text-[0.6875rem] text-(--ui-text-tertiary)"
            role="status"
          >
            {labels.restoredPendingSend}
          </p>
        )}
        {sendHint && (
          <p
            aria-live="polite"
            className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)] px-4 pb-1 text-xs text-(--ui-text-secondary)"
          >
            {sendHint}
          </p>
        )}
        <div className="px-4">
          <RoomComposer
            above={roomComposerAbove({
              dictation,
              labels,
              onCancelReply: () => {
                draftThread.current = undefined
                setReply(null)
              },
              reply
            })}
            attach={
              <CanonicalGroupAttachments
                attachments={attachments}
                binding={binding}
                disabled={composerLocked}
                downloads={offersGroupMethod(methods, 'groups.attachment.download')}
                onChange={setAttachments}
                onUploadingChange={setUploading}
                ref={uploader}
                uploads={offersGroupMethod(methods, 'groups.attachment.upload')}
              />
            }
            canSend={canSend}
            className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)]"
            onDragOver={event => {
              if (event.dataTransfer.types.includes('Files')) {
                event.preventDefault()
              }
            }}
            onDrop={event => attachTransfer(event, event.dataTransfer)}
            onPaste={event => attachTransfer(event, event.clipboardData)}
            onSubmit={send}
            sendLabel={pending ? labels.retry : labels.send}
            status={
              <CanonicalGroupCycle cycle={cycle} driver={live} labels={labels} members={members} statuses={statuses} />
            }
          >
            <GroupMentionInput
              aria-label={labels.groupMessage}
              className={ROOM_COMPOSER_INPUT_CLASS}
              disabled={composerLocked}
              handleFor={member => member.handle}
              labelFor={member => member.display_name}
              members={mentionMembers}
              onChange={setDraft}
              onSubmitDraft={send}
              placeholder={labels.composerPlaceholder}
              ref={composerInput}
              value={draft}
            />
          </RoomComposer>
        </div>
      </div>
      {state?.room && (
        <CanonicalGroupRoomSettingsDialog
          autoRouting={!!driver?.routing_modes?.includes('auto')}
          binding={binding}
          context={state.context}
          members={members}
          onClose={() => setSettingsOpen(false)}
          onSaved={refreshAfterChange}
          open={settingsOpen}
        />
      )}
      {memberEditor}
    </section>
  )
}
