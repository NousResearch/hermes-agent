import * as sdk from '@hermes/plugin-sdk'
import { Codicon, Tip, type ToolRecord } from '@hermes/plugin-sdk'
import { Fragment, type ReactNode, type RefObject, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import {
  type CanonicalGroupAttachment,
  CanonicalGroupAttachments,
  fetchCanonicalGroupAttachment
} from './canonical-group-attachments'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { ASSIGNMENT_EVENT_KIND, CanonicalGroupAssignmentRow } from './canonical-group-lead'
import { isWholeLog } from './canonical-group-log'
import { type ShownRoomMember, useShownMembers } from './canonical-group-names'
import {
  CanonicalGroupContinuedRow,
  CanonicalGroupPausedRow,
  type CanonicalGroupPausedRowProps,
  CanonicalGroupRoutedRow,
  CONTINUED_EVENT_KIND,
  isBoundedActivity,
  pausedDiscussions,
  ROUTED_EVENT_KIND
} from './canonical-group-routed'
import type { CanonicalGroupBinding, CanonicalRoomMember } from './canonical-groups'
import { groupMentionText } from './group-mention-text'
import type { GroupReasonMessages } from './group-reason-locales'
import { groupReasonText } from './group-reason-text'
import { type RoomHandoff, roomHandoffs, type RoomLogEvent } from './group-room-status'
import { fill, ROOM_AVATAR_SIZE, RoomActivityRow, RoomMessage, RoomNoticeRow } from './group-room-ui'
import { botsText } from './i18n'

const MessageTextContent = typeof sdk === 'undefined' ? undefined : sdk.MessageTextContent
// Feature-detected like the renderer above: an embedding without the shared tool rows keeps today's history.
const ToolRecordRows = typeof sdk === 'undefined' || !('ToolRecordRows' in sdk) ? undefined : sdk.ToolRecordRows

/** The gateway's display-only record of a settled reply's tool calls (``turn.tools``). */
export const TOOLS_EVENT_KIND = 'turn.tools'

/** A reply's finished tool calls, and how many past the gateway's cap were left out. */
interface RecordedTools {
  records: ToolRecord[]
  omitted?: number
}

/** ``message_event_id`` -> that reply's finished tool calls; an older gateway sends none. */
function toolRecordsByMessage(events: readonly CanonicalGroupEvent[]): Map<string, RecordedTools> {
  const byMessage = new Map<string, RecordedTools>()

  for (const event of events) {
    const { message_event_id: messageId, omitted, tools } = event.payload

    if (event.kind === TOOLS_EVENT_KIND && typeof messageId === 'string' && Array.isArray(tools)) {
      byMessage.set(messageId, {
        records: tools.filter((tool): tool is ToolRecord => typeof tool?.name === 'string'),
        ...(typeof omitted === 'number' && omitted > 0 ? { omitted } : {})
      })
    }
  }

  return byMessage
}

export interface CanonicalGroupEvent {
  seq: number
  event_id?: string
  room_id?: string
  kind: string
  payload: {
    text?: string
    content?: string
    attachments?: CanonicalGroupAttachment[]
    member_id?: string
    error?: string
    reason?: string
    reason_code?: string
    status?: string
    [key: string]: unknown
  }
  actor?: { kind?: string; id?: string; display_name?: string }
  created_at?: number
}

const NO_MEMBERS: CanonicalRoomMember[] = []

interface CanonicalGroupHistoryProps {
  binding: CanonicalGroupBinding
  events: CanonicalGroupEvent[]
  members?: CanonicalRoomMember[]
  disabled?: boolean
  /** Whether the room gateway offers file downloads and inline previews. */
  downloads?: boolean
  /** Hover Reply on a member's message: address the composer to that member. */
  onReply?: (member: CanonicalRoomMember | undefined, text: string, thread: string | undefined, author: string) => void
  /** A member's face; the workspace passes the Bot Mode avatar. */
  avatarFor?: (name: string, size: number, member?: CanonicalRoomMember) => ReactNode
  /** Continue/Stop for a paused discussion; absent `maxContinues` (older runtime) keeps the plain limit notice. */
  pause?: Pick<CanonicalGroupPausedRowProps, 'busy' | 'stopping' | 'onContinue' | 'onStop'> & { maxContinues?: number }
  /** The element that scrolls this history, so revealing or dropping older rows keeps the reader's place. */
  scroller?: RefObject<HTMLElement | null>
}

const MESSAGE_KINDS = new Set(['message', 'message.user', 'message.member'])

/** Log kinds shown as one notice line, and the label each reads. */
const NOTICE_LABELS = new Map([
  ['turn.failed', 'turnFailed'],
  ['turn.cancelled', 'turnCancelled'],
  ['turn.deferred', 'turnDeferred'],
  ['member.unavailable', 'memberUnavailable'],
  ['room.stop_requested', 'roomStopped'],
  ['room.disbanded', 'roomDisbanded'],
  ['authority.lost', 'authorityLost']
] as const satisfies [string, string][])

/** One line when a member's machine goes offline with turns waiting, one when it is back. */
const OUTAGE_NOTICES = new Map<string, 'peerBack' | 'peerOfflineUnnamed'>([
  ['member_offline', 'peerOfflineUnnamed'],
  ['member_back', 'peerBack']
])

type NoticeKind = Parameters<typeof NOTICE_LABELS.get>[0]

/** Whether an event draws a row. Most of a busy room's log is bookkeeping (settled turns, tool records) that does not. */
const drawsRow = (event: CanonicalGroupEvent) =>
  MESSAGE_KINDS.has(event.kind) ||
  NOTICE_LABELS.has(event.kind as NoticeKind) ||
  isBoundedActivity(event) ||
  [ASSIGNMENT_EVENT_KIND, ROUTED_EVENT_KIND, CONTINUED_EVENT_KIND, 'room.members_changed'].includes(event.kind)

// An open paints the first rows in one go (more than a tall window shows); a reveal may take a little longer.
const HISTORY_FIRST_ROWS = 30
const HISTORY_PAGE_ROWS = 60

/** Where a page of `rows` drawn rows ending at `end` starts. */
function pageStart(events: readonly CanonicalGroupEvent[], end: number, rows: number) {
  let start = end

  for (let left = rows; start > 0 && left > 0; start--) {
    if (drawsRow(events[start - 1])) {
      left--
    }
  }

  return start
}

const BOTTOM_PX = 48
const atBottom = (el: HTMLElement) => el.scrollHeight - el.scrollTop - el.clientHeight < BOTTOM_PX

type RowPlace = [row: Element, top: number]

/** Where the rows on screen and below are, to put them back after a change that adds rows above or between them. */
function rowPlaces(scroller?: HTMLElement | null): RowPlace[] {
  const top = scroller?.getBoundingClientRect().top ?? 0

  return [...(scroller?.firstElementChild?.children ?? [])]
    .filter(row => !row.hasAttribute('data-room-earlier') && row.getBoundingClientRect().bottom > top)
    .map(row => [row, row.getBoundingClientRect().top])
}

interface HistoryView {
  first?: CanonicalGroupEvent
  /** How many events joined in front since the rows on screen were drawn. The rows are drawn without them. */
  joined: number
  revealed: boolean
  start: number
}

/** The mounted end of the log: its newest page, plus what the reader revealed and what arrived since. The start
 *  holds still while someone reads up the log; only an unrevealed window at the bottom drops old rows.
 *
 *  The rest of a long room arriving in front changes nothing on screen while someone reads up the log. It can add
 *  rows above theirs (messages, an old pause that still waits) and make a row taller (a limit notice that gains its
 *  buttons), and not every browser keeps the place then. It counts once they are at the bottom or ask for more. */
function useHistoryWindow(events: CanonicalGroupEvent[], hidden: boolean, scroller?: RefObject<HTMLElement | null>) {
  const [view, setView] = useState<HistoryView>({ joined: 0, revealed: false, start: 0 })
  const held = useRef<RowPlace[]>([])
  let { joined, start } = view

  // Another first event is the rest of a long room arriving in front, or another log (the room was replaced),
  // which starts at its tail.
  if (view.first !== events[0]) {
    const added = view.first ? events.indexOf(view.first) : -1
    joined = added > 0 ? joined + added : 0
    start = added > 0 ? start + added : pageStart(events, events.length, HISTORY_FIRST_ROWS)
    setView({ first: events[0], joined, revealed: added > 0 && view.revealed, start })
  }

  useLayoutEffect(() => {
    const el = scroller?.current
    const kept = held.current.find(([row]) => row.isConnected)
    held.current = []

    if (el && kept) {
      el.scrollTop += kept[0].getBoundingClientRect().top - kept[1]
    }
  }, [scroller, view])

  const { revealed } = view

  useLayoutEffect(() => {
    if (!joined || hidden) {
      return
    }
    const el = scroller?.current

    const settle = () => {
      if (el && !atBottom(el)) {
        return
      }
      held.current = rowPlaces(el)
      setView(current => ({
        ...current,
        joined: 0,
        start: current.revealed
          ? current.start
          : Math.min(current.start, pageStart(events, events.length, HISTORY_FIRST_ROWS))
      }))
    }

    settle()
    el?.addEventListener('scroll', settle)

    return () => el?.removeEventListener('scroll', settle)
  }, [events, hidden, joined, scroller])

  useEffect(() => {
    if (revealed || pageStart(events, events.length, HISTORY_FIRST_ROWS + HISTORY_PAGE_ROWS) <= start) {
      return
    }

    // After the scroller has followed the new row down, so "at the bottom" is the reader's own position.
    const timer = setTimeout(() => {
      const el = scroller?.current

      if (el?.clientHeight && atBottom(el)) {
        setView(current => ({ ...current, start: pageStart(events, events.length, HISTORY_FIRST_ROWS) }))
      }
    }, 500)

    return () => clearTimeout(timer)
  }, [events, revealed, scroller, start])

  const showEarlier = () => {
    held.current = rowPlaces(scroller?.current)
    setView(current => ({
      ...current,
      joined: 0,
      revealed: true,
      start: pageStart(events, current.start, HISTORY_PAGE_ROWS)
    }))
  }

  const drawn = useMemo(() => (joined ? events.slice(joined) : events), [events, joined])

  // At the top of what has loaded while older events are still on their way.
  return { drawn, showEarlier, start, waiting: start === 0 && !isWholeLog(events) }
}

/** The server stamps every `groups.send` from this Desktop as this principal, so it has no name of its own. */
const isOwnDesktopMessage = (event: CanonicalGroupEvent) =>
  event.kind === 'message.user' &&
  event.actor?.kind === 'user' &&
  event.actor.id === 'desktop' &&
  !event.actor.display_name

function eventAuthor(
  event: CanonicalGroupEvent,
  roster: Map<string, ShownRoomMember>,
  isMessage: boolean,
  you: string
) {
  if (isOwnDesktopMessage(event)) {
    return you
  }

  const memberId = isMessage ? (event.actor?.kind === 'member' ? event.actor.id : undefined) : event.payload.member_id

  const member = roster.get(memberId ?? '')

  // An agent this window knows goes by its name now. For any other, the log's label preserves who spoke
  // even if the roster has since changed.
  return (
    member?.agent_name ||
    (isMessage ? event.actor?.display_name : undefined) ||
    member?.display_name ||
    member?.handle ||
    (isMessage ? event.actor?.id : memberId)
  )
}

// The gateway stamps scheduler posts with a `cron:` / `cron-notice:` actor; a client cannot mint one.
const isScheduledPost = (event: CanonicalGroupEvent) =>
  event.kind === 'message.user' && /^cron(-notice)?:/.test(event.actor?.id ?? '')

function eventTimeMs(timestamp?: number) {
  if (typeof timestamp !== 'number') {
    return undefined
  }
  const at = timestamp * 1000

  return Number.isFinite(new Date(at).getTime()) ? at : undefined
}

function EventBody({
  decorateText,
  event,
  labels,
  notice
}: {
  decorateText?: (children: ReactNode) => ReactNode
  event: CanonicalGroupEvent
  labels: GroupReasonMessages & { turnNoAnswer: string }
  notice?: string
}) {
  if (notice) {
    const reason = event.payload.error || event.payload.reason || event.payload.reason_code
    const detail =
      reason === 'member_unavailable' || reason === 'member_not_reached'
        ? labels.turnNoAnswer
        : groupReasonText(event.payload.error, labels) ||
          groupReasonText(event.payload.reason, labels) ||
          groupReasonText(event.payload.reason_code, labels)

    return (
      <p
        className="min-w-0 text-[length:calc(0.6875rem*var(--conversation-meta-scale,1))] text-(--ui-text-tertiary)"
        data-selectable-text="true"
      >
        <strong className="font-medium text-(--ui-text-secondary)">{notice}</strong>
        {detail && <>: {detail}</>}
      </p>
    )
  }

  const text = event.payload.text || event.payload.content || ''

  // Remote room text cannot resolve local files, images, directives or rich fences.
  // The shared preview renderer permits only explicit public web links, opened on a click.
  return MessageTextContent ? (
    <MessageTextContent decorateText={decorateText} media={false} previewOnly text={text} />
  ) : (
    <>{text}</>
  )
}

// Previews download the whole file over RPC; larger or unsized images keep only Download.
const IMAGE_PREVIEW_MAX_BYTES = 5 * 1024 * 1024

// Automatic previews share a small download budget per connection, in request order; a file already
// downloading is joined rather than requested again. Manual Download stays outside it. The budget is
// per connection because a remote whose dial hangs holds its slots for good, and must not stall others.
type Preview = Awaited<ReturnType<typeof fetchCanonicalGroupAttachment>>
interface PreviewQueue {
  slots: number
  waiters: Array<() => void>
}
const previewDownloads = new Map<string, Promise<Preview>>()
const previewQueues = new Map<string, PreviewQueue>()

function releasePreviewSlot(queue: PreviewQueue) {
  const next = queue.waiters.shift()

  if (next) {
    next()
  } else {
    queue.slots++
  }
}

function queuePreview(
  connectionId: string,
  key: string,
  fetch: () => Promise<Preview>,
  onPreview: (preview: Preview) => void
) {
  const queue = previewQueues.get(connectionId) ?? { slots: 2, waiters: [] }
  previewQueues.set(connectionId, queue)
  let cancelled = false
  const deliver = (download: Promise<Preview>) =>
    void download.then(
      preview => {
        if (!cancelled) {
          onPreview(preview)
        }
      },
      () => undefined
    )

  const run = () => {
    let download = previewDownloads.get(key)

    if (download) {
      releasePreviewSlot(queue)
    } else {
      download = fetch().finally(() => {
        previewDownloads.delete(key)
        releasePreviewSlot(queue)
      })
      previewDownloads.set(key, download)
    }

    deliver(download)
  }

  const running = previewDownloads.get(key)

  if (running) {
    deliver(running)
  } else if (queue.slots > 0) {
    queue.slots--
    run()
  } else {
    queue.waiters.push(run)
  }

  // A preview that leaves before its turn gives up its place without sending a request.
  return () => {
    cancelled = true
    const at = queue.waiters.indexOf(run)

    if (at >= 0) {
      queue.waiters.splice(at, 1)
    }
  }
}

function ImagePreview({
  binding,
  eventId,
  attachment,
  disabled
}: {
  binding: CanonicalGroupBinding
  eventId: string
  attachment: CanonicalGroupAttachment
  disabled: boolean
}) {
  const [src, setSrc] = useState('')
  const [near, setNear] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const { attachment_id: attachmentId, size } = attachment
  const { connectionId, profile, roomId } = binding
  const previewable = !!attachmentId && size !== undefined && size <= IMAGE_PREVIEW_MAX_BYTES

  // History loads the whole room: fetch only near the viewport. Leaving before its turn gives up the queued place;
  // a started download runs to completion and is shared if the preview returns.
  useEffect(() => {
    const el = box.current

    if (src || disabled || !el) {
      return
    }
    const observer = new IntersectionObserver(entries => setNear(entries[entries.length - 1].isIntersecting), {
      rootMargin: '200px'
    })
    observer.observe(el)

    return () => observer.disconnect()
  }, [src, disabled])

  useEffect(() => {
    if (disabled || !near || !attachmentId || !previewable) {
      return
    }
    let url = ''
    const key = JSON.stringify([connectionId, profile, roomId, eventId, attachmentId])

    // A failed preview leaves the Download button as the way to the file.
    const cancel = queuePreview(
      connectionId,
      key,
      () => fetchCanonicalGroupAttachment({ connectionId, profile, roomId }, eventId, attachmentId),
      ({ bytes, mime }) => {
        url = URL.createObjectURL(new Blob([bytes], { type: mime }))
        setSrc(url)
      }
    )

    // Dropping `near` makes a re-shown room wait on the observer again, not refetch every preview seen so far at once.
    return () => {
      cancel()
      URL.revokeObjectURL(url)
      setSrc('')
      setNear(false)
    }
  }, [connectionId, profile, roomId, eventId, attachmentId, disabled, near, previewable])

  return previewable ? (
    <div ref={box}>
      {src && <img alt={attachment.name} className="max-h-64 max-w-full rounded object-contain" src={src} />}
    </div>
  ) : null
}

export function CanonicalGroupHistory({
  avatarFor,
  binding,
  events,
  members = NO_MEMBERS,
  disabled = false,
  downloads = true,
  onReply,
  pause,
  scroller
}: CanonicalGroupHistoryProps) {
  // Every drawn event, mounted or not, feeds attribution, handoffs and tool records.
  const { drawn, showEarlier, start, waiting } = useHistoryWindow(events, disabled, scroller)
  const labels = useCanonicalGroupLabels()
  const b = botsText()
  const historical = drawn.flatMap(event =>
    event.kind === 'room.members_changed' && Array.isArray(event.payload.previous_members)
      ? (event.payload.previous_members as CanonicalRoomMember[])
      : []
  )

  const seats = new Map([...historical, ...members].map(member => [member.member_id, member]))
  const attributedMembers = useShownMembers(binding.connectionId, [...seats.values()])
  const roster = new Map(attributedMembers.map(member => [member.member_id, member]))
  const shownMembers = useShownMembers(binding.connectionId, members)
  const mentionText = useMemo(() => {
    if (!members.length) {
      return undefined
    }

    return groupMentionText(
      members.map(member => ({ name: member.handle || member.profile || member.member_id })),
      { mentionBot: b.group.mentionBot, mentionEveryone: b.group.mentionEveryone, mentionUser: labels.you },
      // A name that fits two members would read as the other one's address: those keep the handle.
      new Map(
        shownMembers.flatMap(member =>
          member.agent_name && !member.ambiguous && member.handle
            ? [[member.handle.toLowerCase(), member.agent_name]]
            : []
        )
      )
    )
  }, [b.group.mentionBot, b.group.mentionEveryone, labels.you, members, shownMembers])
  const maxContinues = pause?.maxContinues
  const pauses = useMemo(
    () => (typeof maxContinues === 'number' ? pausedDiscussions(drawn, maxContinues) : undefined),
    [drawn, maxContinues]
  )
  const toolRecords = useMemo(() => (ToolRecordRows ? toolRecordsByMessage(drawn) : undefined), [drawn])

  // One members × events scan per log or roster change, not per render.
  const handoffsAfter = useMemo(() => {
    const byEvent = new Map<number, RoomHandoff[]>()

    for (const handoff of roomHandoffs(drawn as RoomLogEvent[], members)) {
      const after = byEvent.get(handoff.afterSeq)

      if (after) {
        after.push(handoff)
      } else {
        byEvent.set(handoff.afterSeq, [handoff])
      }
    }

    return byEvent
  }, [drawn, members])

  const nameOf = (id: string) => {
    const member = roster.get(id)

    return member?.display_name || member?.handle || id
  }

  const { t } = sdk.useI18n()

  const pausedRow = (event: CanonicalGroupEvent) =>
    pause && (
      <CanonicalGroupPausedRow
        busy={pause.busy}
        event={event}
        onContinue={pause.onContinue}
        onStop={pause.onStop}
        paused={pauses?.get(event.seq) ?? { count: 0, actionable: false }}
        stopping={pause.stopping}
      />
    )

  return (
    <>
      {(start > 0 || waiting) && (
        <div className="contents" data-room-earlier="">
          <button
            className="mx-auto mb-2 rounded-full border border-border/65 bg-(--composer-fill) px-3 py-1 text-xs text-muted-foreground hover:text-foreground disabled:opacity-50"
            disabled={waiting}
            onClick={showEarlier}
            type="button"
          >
            {t.assistant.thread.showEarlier}
          </button>
          {/* A discussion still waiting for Continue or Stop stays in reach when it is older than the rows shown. */}
          {events
            .slice(0, start)
            .filter(event => pauses?.get(event.seq)?.actionable)
            .map(event => (
              <Fragment key={`waiting:${event.seq}`}>{pausedRow(event)}</Fragment>
            ))}
        </div>
      )}
      {events.slice(start).map(event => (
        <Fragment key={event.seq}>
          {event.kind === ASSIGNMENT_EVENT_KIND ? (
            <CanonicalGroupAssignmentRow event={event} members={attributedMembers} />
          ) : event.kind === ROUTED_EVENT_KIND ? (
            <CanonicalGroupRoutedRow event={event} members={attributedMembers} />
          ) : event.kind === CONTINUED_EVENT_KIND ? (
            <CanonicalGroupContinuedRow />
          ) : pause && pauses?.has(event.seq) ? (
            pausedRow(event)
          ) : (
            <HistoryRow
              avatarFor={avatarFor}
              binding={binding}
              decorateText={mentionText}
              disabled={disabled || !downloads}
              event={event}
              onReply={onReply}
              roster={roster}
              tools={event.event_id ? toolRecords?.get(event.event_id) : undefined}
            />
          )}
          {handoffsAfter.get(event.seq)?.map(handoff => (
            <RoomActivityRow key={`handoff:${event.seq}:${handoff.to}`}>
              {fill(labels.handoff, { from: nameOf(handoff.from), to: nameOf(handoff.to) })}
            </RoomActivityRow>
          ))}
        </Fragment>
      ))}
    </>
  )
}

function OutageRow({ event, roster }: { event: CanonicalGroupEvent; roster: Map<string, ShownRoomMember> }) {
  const labels = useCanonicalGroupLabels()
  const seat = roster.get(event.payload.member_id ?? '')

  return (
    <RoomNoticeRow kind={event.kind}>
      {fill(labels[OUTAGE_NOTICES.get(event.payload.reason_code ?? '') ?? 'peerOfflineUnnamed'], {
        name: seat?.display_name || seat?.handle || event.payload.member_id || ''
      })}
    </RoomNoticeRow>
  )
}

interface HistoryRowProps extends Pick<CanonicalGroupHistoryProps, 'avatarFor' | 'binding' | 'onReply'> {
  decorateText?: (children: ReactNode) => ReactNode
  disabled: boolean
  event: CanonicalGroupEvent
  roster: Map<string, ShownRoomMember>
  /** The reply's finished tool calls (``turn.tools``). */
  tools?: RecordedTools
}

function HistoryRow({ avatarFor, binding, decorateText, disabled, event, onReply, roster, tools }: HistoryRowProps) {
  const labels = useCanonicalGroupLabels()

  if (event.kind === 'room.members_changed') {
    const { previous_members: previous, members: next } = event.payload

    if (!Array.isArray(previous) || !Array.isArray(next)) {
      return null
    }
    const before = new Map((previous as CanonicalRoomMember[]).map(member => [member.member_id, member]))
    const after = new Map((next as CanonicalRoomMember[]).map(member => [member.member_id, member]))

    const nameOf = (member: CanonicalRoomMember) =>
      roster.get(member.member_id)?.agent_name || member.display_name || member.handle || member.member_id

    const removed = [...before.values()].filter(member => !after.has(member.member_id))
    const added = [...after.values()].filter(member => !before.has(member.member_id))

    return (
      <>
        {removed.map(member => (
          <RoomActivityRow icon="sign-out" key={member.member_id}>
            {fill(labels.memberRemoved, { name: nameOf(member) })}
          </RoomActivityRow>
        ))}
        {added.map(member => (
          <RoomActivityRow icon="person-add" key={member.member_id}>
            {fill(labels.memberAdded, { name: nameOf(member) })}
          </RoomActivityRow>
        ))}
      </>
    )
  }

  const noticeLabel = NOTICE_LABELS.get(event.kind as NoticeKind)
  const notice = isBoundedActivity(event) ? labels.workLimitReached : noticeLabel && labels[noticeLabel]
  const isMessage = MESSAGE_KINDS.has(event.kind)

  if (OUTAGE_NOTICES.has(event.payload.reason_code ?? '')) {
    return <OutageRow event={event} roster={roster} />
  }

  if (!notice && !isMessage) {
    return null
  }
  const author = eventAuthor(event, roster, isMessage, labels.you)
  const memberId = isMessage ? (event.actor?.kind === 'member' ? event.actor.id : undefined) : event.payload.member_id
  const member = roster.get(memberId ?? '')

  if (notice) {
    return (
      <RoomNoticeRow avatar={member && avatarFor?.(member.profile || member.handle, 16, member)} kind={event.kind}>
        {author && <span className="shrink-0 font-medium text-(--ui-text-secondary)">{author}</span>}
        <EventBody event={event} labels={labels} notice={notice} />
      </RoomNoticeRow>
    )
  }

  return (
    <MessageRow
      author={author}
      avatarFor={avatarFor}
      binding={binding}
      decorateText={decorateText}
      disabled={disabled}
      event={event}
      member={member}
      memberId={memberId}
      onReply={onReply}
      tools={tools}
    />
  )
}

function MessageRow({
  author,
  avatarFor,
  binding,
  decorateText,
  disabled,
  event,
  member,
  memberId,
  onReply,
  tools
}: Omit<HistoryRowProps, 'roster'> & {
  author?: string
  member?: CanonicalRoomMember
  memberId?: string
}) {
  const labels = useCanonicalGroupLabels()
  const isUser = event.actor?.kind !== 'member'
  const text = event.payload.text || event.payload.content || ''
  const canReply = !!onReply && !!text && (!!member || typeof event.payload.thread_id === 'string')
  const face = isUser
    ? undefined
    : avatarFor?.(member?.profile || member?.handle || memberId || author || 'bot', ROOM_AVATAR_SIZE, member)

  const badge = isScheduledPost(event) ? (
    <span className="shrink-0 rounded bg-(--ui-surface-2) px-1 text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] text-(--ui-text-secondary)">
      {labels.scheduledPost}
    </span>
  ) : undefined

  return (
    <RoomMessage
      actions={
        canReply ? (
          <ReplyAction
            author={author ?? ''}
            event={event}
            member={isUser ? undefined : member}
            onReply={onReply!}
            text={text}
          />
        ) : undefined
      }
      author={author}
      avatar={face}
      badge={badge}
      handle={isUser ? undefined : member?.handle}
      isUser={isUser}
      text={text}
      timestampMs={eventTimeMs(event.created_at)}
    >
      {!isUser && !!tools?.records.length && ToolRecordRows && (
        <ToolRecordRows id={`${binding.roomId}:${event.event_id}`} omitted={tools.omitted} records={tools.records} />
      )}
      <EventBody decorateText={decorateText} event={event} labels={labels} />
      <EventFiles binding={binding} disabled={disabled} event={event} />
    </RoomMessage>
  )
}

function EventFiles({
  binding,
  disabled,
  event
}: {
  binding: CanonicalGroupBinding
  disabled: boolean
  event: CanonicalGroupEvent
}) {
  const previewEventId = event.room_id === binding.roomId ? event.event_id : undefined

  return (
    <>
      {previewEventId &&
        event.payload.attachments
          ?.filter(a => a.kind === 'image')
          .map(a => (
            <ImagePreview
              attachment={a}
              binding={binding}
              disabled={disabled}
              eventId={previewEventId}
              key={a.attachment_id ?? a.name}
            />
          ))}
      {!!event.payload.attachments?.length && (
        <CanonicalGroupAttachments
          attachments={event.payload.attachments.map(attachment => ({ ...attachment, event_id: event.event_id }))}
          binding={binding}
          disabled={disabled || !event.event_id || event.room_id !== binding.roomId}
          readOnly
        />
      )}
    </>
  )
}

/** Hover Reply: continue this message's thread, addressed to its author. */
function ReplyAction({
  author,
  event,
  member,
  onReply,
  text
}: {
  author: string
  event: CanonicalGroupEvent
  member?: CanonicalRoomMember
  text: string
  onReply: NonNullable<CanonicalGroupHistoryProps['onReply']>
}) {
  const labels = useCanonicalGroupLabels()
  const label = fill(labels.replyTo, { name: author })
  const thread = typeof event.payload.thread_id === 'string' ? event.payload.thread_id : undefined

  return (
    <Tip label={label}>
      <sdk.Button
        aria-label={label}
        className="text-(--ui-text-tertiary)"
        onClick={() => onReply(member, text, thread, author)}
        size="icon-xs"
        variant="ghost"
      >
        <Codicon name="reply" />
      </sdk.Button>
    </Tip>
  )
}
