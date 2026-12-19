import * as sdk from '@hermes/plugin-sdk'
import { Codicon, Tip, type ToolRecord } from '@hermes/plugin-sdk'
import { Fragment, memo, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { type CanonicalGroupAttachment, CanonicalGroupAttachments, fetchCanonicalGroupAttachment } from './canonical-group-attachments'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { ASSIGNMENT_EVENT_KIND, CanonicalGroupAssignmentRow } from './canonical-group-lead'
import { CanonicalGroupContinuedRow, CanonicalGroupPausedRow, type CanonicalGroupPausedRowProps, CanonicalGroupRoutedRow, CONTINUED_EVENT_KIND, isBoundedActivity, pausedDiscussions, ROUTED_EVENT_KIND } from './canonical-group-routed'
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
  payload: { text?: string; content?: string; attachments?: CanonicalGroupAttachment[]; member_id?: string; error?: string; reason?: string; reason_code?: string; status?: string; [key: string]: unknown }
  actor?: { kind?: string; id?: string; display_name?: string }
  created_at?: number
}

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
}

/** The server stamps every `groups.send` from this Desktop as this principal, so it has no name of its own. */
const isOwnDesktopMessage = (event: CanonicalGroupEvent) =>
  event.kind === 'message.user' && event.actor?.kind === 'user' && event.actor.id === 'desktop' && !event.actor.display_name

function eventAuthor(event: CanonicalGroupEvent, roster: Map<string, CanonicalRoomMember>, isMessage: boolean, you: string) {
  if (isOwnDesktopMessage(event)) {return you}

  const memberId = isMessage
    ? event.actor?.kind === 'member' ? event.actor.id : undefined
    : event.payload.member_id

  const member = roster.get(memberId ?? '')

  // The log's label preserves who spoke even if the roster has since changed.
  return (isMessage ? event.actor?.display_name : undefined) || member?.display_name || member?.handle ||
    (isMessage ? event.actor?.id : memberId)
}

// The gateway stamps scheduler posts with a `cron:` / `cron-notice:` actor; a client cannot mint one.
const isScheduledPost = (event: CanonicalGroupEvent) => event.kind === 'message.user' && /^cron(-notice)?:/.test(event.actor?.id ?? '')

function eventTimeMs(timestamp?: number) {
  if (typeof timestamp !== 'number') {return undefined}
  const at = timestamp * 1000

  return Number.isFinite(new Date(at).getTime()) ? at : undefined
}

function EventBody({ decorateText, event, labels, notice }: {
  decorateText?: (children: ReactNode) => ReactNode; event: CanonicalGroupEvent; labels: GroupReasonMessages & { turnNoAnswer: string }; notice?: string
}) {
  if (notice) {
    const reason = event.payload.error || event.payload.reason || event.payload.reason_code
    const detail = reason === 'member_unavailable' ? labels.turnNoAnswer : groupReasonText(event.payload.error, labels) ||
      groupReasonText(event.payload.reason, labels) || groupReasonText(event.payload.reason_code, labels)

    return <p className="min-w-0 text-[length:calc(0.6875rem*var(--conversation-meta-scale,1))] text-(--ui-text-tertiary)" data-selectable-text="true">
      <strong className="font-medium text-(--ui-text-secondary)">{notice}</strong>{detail && <>: {detail}</>}
    </p>
  }

  const text = event.payload.text || event.payload.content || ''

  // Remote room text cannot resolve local files, images, directives or rich fences.
  // The shared preview renderer permits only explicit public web links, opened on a click.
  return MessageTextContent ? <MessageTextContent decorateText={decorateText} media={false} previewOnly text={text} /> : <>{text}</>
}

// Previews download the whole file over RPC; larger or unsized images keep only Download.
const IMAGE_PREVIEW_MAX_BYTES = 5 * 1024 * 1024

// Automatic previews share a small download budget per connection, in request order; a file already
// downloading is joined rather than requested again. Manual Download stays outside it. The budget is
// per connection because a remote whose dial hangs holds its slots for good, and must not stall others.
type Preview = Awaited<ReturnType<typeof fetchCanonicalGroupAttachment>>
interface PreviewQueue { slots: number; waiters: Array<() => void> }
const previewDownloads = new Map<string, Promise<Preview>>()
const previewQueues = new Map<string, PreviewQueue>()

function releasePreviewSlot(queue: PreviewQueue) {
  const next = queue.waiters.shift()

  if (next) {next()} else {queue.slots++}
}

function queuePreview(connectionId: string, key: string, fetch: () => Promise<Preview>, onPreview: (preview: Preview) => void) {
  const queue = previewQueues.get(connectionId) ?? { slots: 2, waiters: [] }
  previewQueues.set(connectionId, queue)
  let cancelled = false
  const deliver = (download: Promise<Preview>) => void download.then(preview => { if (!cancelled) {onPreview(preview)} }, () => undefined)

  const run = () => {
    let download = previewDownloads.get(key)

    if (download) {releasePreviewSlot(queue)} else {
      download = fetch().finally(() => { previewDownloads.delete(key); releasePreviewSlot(queue) })
      previewDownloads.set(key, download)
    }

    deliver(download)
  }

  const running = previewDownloads.get(key)

  if (running) {deliver(running)} else if (queue.slots > 0) {queue.slots--; run()} else {queue.waiters.push(run)}

  // A preview that leaves before its turn gives up its place without sending a request.
  return () => {
    cancelled = true
    const at = queue.waiters.indexOf(run)

    if (at >= 0) {queue.waiters.splice(at, 1)}
  }
}

function ImagePreview({ binding, eventId, attachment, disabled }: {
  binding: CanonicalGroupBinding; eventId: string; attachment: CanonicalGroupAttachment; disabled: boolean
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

    if (src || disabled || !el) {return}
    const observer = new IntersectionObserver(entries => setNear(entries[entries.length - 1].isIntersecting), { rootMargin: '200px' })
    observer.observe(el)

    return () => observer.disconnect()
  }, [src, disabled])

  useEffect(() => {
    if (disabled || !near || !attachmentId || !previewable) {return}
    let url = ''
    const key = JSON.stringify([connectionId, profile, roomId, eventId, attachmentId])

    // A failed preview leaves the Download button as the way to the file.
    const cancel = queuePreview(connectionId, key, () => fetchCanonicalGroupAttachment({ connectionId, profile, roomId }, eventId, attachmentId), ({ bytes, mime }) => {
      url = URL.createObjectURL(new Blob([bytes], { type: mime }))
      setSrc(url)
    })

    // Dropping `near` makes a re-shown room wait on the observer again, not refetch every preview seen so far at once.
    return () => { cancel(); URL.revokeObjectURL(url); setSrc(''); setNear(false) }
  }, [connectionId, profile, roomId, eventId, attachmentId, disabled, near, previewable])

  return previewable ? <div ref={box}>{src && <img alt={attachment.name} className="max-h-64 max-w-full rounded object-contain" src={src} />}</div> : null
}

const HISTORY_WINDOW_INITIAL = 50
const HISTORY_WINDOW_STEP = 50
const UNVIRTUALIZED_TAIL_COUNT = 12

const NOTICE_EVENT_KINDS = new Set([
  'turn.failed',
  'turn.cancelled',
  'turn.deferred',
  'member.unavailable',
  'room.stop_requested',
  'room.disbanded',
  'authority.lost'
])

function isRenderableEvent(event: CanonicalGroupEvent, hasPause: boolean): boolean {
  if (event.kind === ASSIGNMENT_EVENT_KIND || event.kind === ROUTED_EVENT_KIND || event.kind === CONTINUED_EVENT_KIND) {
    return true
  }

  if (hasPause && isBoundedActivity(event)) {
    return true
  }

  if (event.kind === 'room.members_changed') {
    return Array.isArray(event.payload.previous_members) && Array.isArray(event.payload.members)
  }

  if (event.kind === 'room.activity' && event.payload.status === 'bounded') {
    return true
  }

  return NOTICE_EVENT_KINDS.has(event.kind) || MESSAGE_KINDS.has(event.kind)
}

export const CanonicalGroupHistory = memo(function CanonicalGroupHistory({ avatarFor, binding, events, members = [], disabled = false, downloads = true, onReply, pause }: CanonicalGroupHistoryProps) {
  const labels = useCanonicalGroupLabels()
  const b = botsText()
  const [visibleCount, setVisibleCount] = useState(HISTORY_WINDOW_INITIAL)
  const anchorRef = useRef<HTMLDivElement>(null)
  const pendingScrollRef = useRef<{ scroller: HTMLElement; previousHeight: number; previousTop: number } | null>(null)
  const roomKey = `${binding.connectionId}:${binding.profile}:${binding.roomId}`
  const prevRoomKeyRef = useRef(roomKey)

  if (prevRoomKeyRef.current !== roomKey) {
    prevRoomKeyRef.current = roomKey
    setVisibleCount(HISTORY_WINDOW_INITIAL)
  }

  useLayoutEffect(() => {
    const pending = pendingScrollRef.current

    if (!pending) {return}
    pendingScrollRef.current = null
    const delta = pending.scroller.scrollHeight - pending.previousHeight
    pending.scroller.scrollTop = pending.previousTop + delta
  }, [visibleCount])

  const { attributedMembers, roster } = useMemo(() => {
    const historical = events.flatMap(event => event.kind === 'room.members_changed' && Array.isArray(event.payload.previous_members)
      ? event.payload.previous_members as CanonicalRoomMember[] : [])
    const map = new Map([...historical, ...members].map(member => [member.member_id, member]))

    return { attributedMembers: [...map.values()], roster: map }
  }, [events, members])

  const mentionText = useMemo(() => {
    if (!members.length) {return undefined}

    return groupMentionText(
      members.map(member => ({ name: member.handle || member.profile || member.member_id })),
      { mentionBot: b.group.mentionBot, mentionEveryone: b.group.mentionEveryone, mentionUser: labels.you }
    )
  }, [b.group.mentionBot, b.group.mentionEveryone, labels.you, members])
  const maxContinues = pause?.maxContinues
  const pauses = useMemo(() => typeof maxContinues === 'number' ? pausedDiscussions(events, maxContinues) : undefined, [events, maxContinues])
  const toolRecords = useMemo(() => ToolRecordRows ? toolRecordsByMessage(events) : undefined, [events])

  // One members × events scan per log or roster change, not per render.
  const handoffsAfter = useMemo(() => {
    const byEvent = new Map<number, RoomHandoff[]>()

    for (const handoff of roomHandoffs(events as RoomLogEvent[], members)) {
      const after = byEvent.get(handoff.afterSeq)

      if (after) {after.push(handoff)} else {byEvent.set(handoff.afterSeq, [handoff])}
    }

    return byEvent
  }, [events, members])

  const nameOf = (id: string) => { const member = roster.get(id);

 return member?.display_name || member?.handle || id }

  // Key on primitive label strings rather than the fresh `labels` object so memoized rows stay intact.
  const notices = useMemo(() => new Map([
    ['turn.failed', labels.turnFailed],
    ['turn.cancelled', labels.turnCancelled],
    ['turn.deferred', labels.turnDeferred],
    ['member.unavailable', labels.memberUnavailable],
    ['room.stop_requested', labels.roomStopped],
    ['room.disbanded', labels.roomDisbanded],
    ['authority.lost', labels.authorityLost]
  ]), [
    labels.authorityLost,
    labels.memberUnavailable,
    labels.roomDisbanded,
    labels.roomStopped,
    labels.turnCancelled,
    labels.turnDeferred,
    labels.turnFailed
  ])

  const hasPause = Boolean(pause && pauses)
  const renderableEvents = useMemo(
    () => events.filter(event => isRenderableEvent(event, hasPause)),
    [events, hasPause]
  )
  const hiddenCount = Math.max(0, renderableEvents.length - visibleCount)
  const visibleEvents = hiddenCount > 0 ? renderableEvents.slice(hiddenCount) : renderableEvents
  const virtualizeBefore = Math.max(0, visibleEvents.length - UNVIRTUALIZED_TAIL_COUNT)

  const showEarlier = () => {
    const scroller = anchorRef.current?.closest<HTMLElement>('[data-room-transcript]')

    if (scroller) {
      pendingScrollRef.current = {
        scroller,
        previousHeight: scroller.scrollHeight,
        previousTop: scroller.scrollTop
      }
    }

    setVisibleCount(count => count + HISTORY_WINDOW_STEP)
  }

  return <>
    <div className="contents" ref={anchorRef}>
      {hiddenCount > 0 && <div className="flex justify-center py-2">
        <sdk.Button onClick={showEarlier} size="sm" variant="text">
          {fill(labels.showEarlier, { count: hiddenCount })}
        </sdk.Button>
      </div>}
      {visibleEvents.map((event, index) => {
        const row = <Fragment key={event.seq}>
          {event.kind === ASSIGNMENT_EVENT_KIND ? <CanonicalGroupAssignmentRow event={event} members={attributedMembers} />
            : event.kind === ROUTED_EVENT_KIND ? <CanonicalGroupRoutedRow event={event} members={attributedMembers} />
              : event.kind === CONTINUED_EVENT_KIND ? <CanonicalGroupContinuedRow />
                : pause && pauses && isBoundedActivity(event)
                  ? <CanonicalGroupPausedRow busy={pause.busy} event={event} onContinue={pause.onContinue} onStop={pause.onStop} paused={pauses.get(event.seq) ?? { count: 0, actionable: false }} stopping={pause.stopping} />
                  : <HistoryRow avatarFor={avatarFor} binding={binding} decorateText={mentionText} disabled={disabled || !downloads} event={event} notices={notices} onReply={onReply} roster={roster} tools={event.event_id ? toolRecords?.get(event.event_id) : undefined} />}
          {handoffsAfter.get(event.seq)?.map(handoff =>
            <RoomActivityRow key={`handoff:${event.seq}:${handoff.to}`}>{fill(labels.handoff, { from: nameOf(handoff.from), to: nameOf(handoff.to) })}</RoomActivityRow>)}
        </Fragment>

        if (index < virtualizeBefore) {
          return <div className="[contain-intrinsic-size:auto_72px] [content-visibility:auto]" key={event.seq}>{row}</div>
        }

        return row
      })}
    </div>
  </>
})

interface HistoryRowProps extends Pick<CanonicalGroupHistoryProps, 'avatarFor' | 'binding' | 'onReply'> {
  decorateText?: (children: ReactNode) => ReactNode
  disabled: boolean
  event: CanonicalGroupEvent
  notices: Map<string, string>
  roster: Map<string, CanonicalRoomMember>
  /** The reply's finished tool calls (``turn.tools``). */
  tools?: RecordedTools
}

const HistoryRow = memo(function HistoryRow({ avatarFor, binding, decorateText, disabled, event, notices, onReply, roster, tools }: HistoryRowProps) {
  const labels = useCanonicalGroupLabels()

  if (event.kind === 'room.members_changed') {
    const { previous_members: previous, members: next } = event.payload

    if (!Array.isArray(previous) || !Array.isArray(next)) {return null}
    const before = new Map((previous as CanonicalRoomMember[]).map(member => [member.member_id, member]))
    const after = new Map((next as CanonicalRoomMember[]).map(member => [member.member_id, member]))
    const removed = [...before.values()].filter(member => !after.has(member.member_id))
    const added = [...after.values()].filter(member => !before.has(member.member_id))

    return <>
      {removed.map(member => <RoomActivityRow icon="sign-out" key={member.member_id}>
        {fill(labels.memberRemoved, { name: member.display_name || member.handle || member.member_id })}
      </RoomActivityRow>)}
      {added.map(member => <RoomActivityRow icon="person-add" key={member.member_id}>
        {fill(labels.memberAdded, { name: member.display_name || member.handle || member.member_id })}
      </RoomActivityRow>)}
    </>
  }

  const notice = event.kind === 'room.activity' && event.payload.status === 'bounded' ? labels.workLimitReached : notices.get(event.kind)
  const isMessage = MESSAGE_KINDS.has(event.kind)

  if (!notice && !isMessage) {return null}
  const author = eventAuthor(event, roster, isMessage, labels.you)
  const memberId = isMessage ? (event.actor?.kind === 'member' ? event.actor.id : undefined) : event.payload.member_id
  const member = roster.get(memberId ?? '')

  if (notice) {
    return <RoomNoticeRow avatar={member && avatarFor?.(member.profile || member.handle, 16, member)} kind={event.kind}>
      {author && <span className="shrink-0 font-medium text-(--ui-text-secondary)">{author}</span>}
      <EventBody event={event} labels={labels} notice={notice} />
    </RoomNoticeRow>
  }

  return <MessageRow author={author} avatarFor={avatarFor} binding={binding} decorateText={decorateText} disabled={disabled} event={event} member={member} memberId={memberId} onReply={onReply} tools={tools} />
})

const MESSAGE_KINDS = new Set(['message', 'message.user', 'message.member'])

const MessageRow = memo(function MessageRow({ author, avatarFor, binding, decorateText, disabled, event, member, memberId, onReply, tools }: Omit<HistoryRowProps, 'notices' | 'roster'> & {
  author?: string; member?: CanonicalRoomMember; memberId?: string
}) {
  const labels = useCanonicalGroupLabels()
  const isUser = event.actor?.kind !== 'member'
  const text = event.payload.text || event.payload.content || ''
  const canReply = !!onReply && !!text && (!!member || typeof event.payload.thread_id === 'string')
  const face = isUser ? undefined : avatarFor?.(member?.profile || member?.handle || memberId || author || 'bot', ROOM_AVATAR_SIZE, member)

  const badge = isScheduledPost(event)
    ? <span className="shrink-0 rounded bg-(--ui-surface-2) px-1 text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] text-(--ui-text-secondary)">{labels.scheduledPost}</span>
    : undefined

  return <RoomMessage actions={canReply ? <ReplyAction author={author ?? ''} event={event} member={isUser ? undefined : member} onReply={onReply!} text={text} /> : undefined}
    author={author} avatar={face} badge={badge} handle={isUser ? undefined : member?.handle} isUser={isUser} timestampMs={eventTimeMs(event.created_at)}>
    {!isUser && !!tools?.records.length && ToolRecordRows && <ToolRecordRows id={`${binding.roomId}:${event.event_id}`} omitted={tools.omitted} records={tools.records} />}
    <EventBody decorateText={decorateText} event={event} labels={labels} />
    <EventFiles binding={binding} disabled={disabled} event={event} />
  </RoomMessage>
})

function EventFiles({ binding, disabled, event }: { binding: CanonicalGroupBinding; disabled: boolean; event: CanonicalGroupEvent }) {
  const previewEventId = event.room_id === binding.roomId ? event.event_id : undefined

  return <>
    {previewEventId && event.payload.attachments?.filter(a => a.kind === 'image').map(a =>
      <ImagePreview attachment={a} binding={binding} disabled={disabled} eventId={previewEventId} key={a.attachment_id ?? a.name} />)}
    {!!event.payload.attachments?.length && <CanonicalGroupAttachments
      attachments={event.payload.attachments.map(attachment => ({ ...attachment, event_id: event.event_id }))}
      binding={binding} disabled={disabled || !event.event_id || event.room_id !== binding.roomId} readOnly />}
  </>
}

/** Hover Reply: continue this message's thread, addressed to its author. */
function ReplyAction({ author, event, member, onReply, text }: {
  author: string; event: CanonicalGroupEvent; member?: CanonicalRoomMember; text: string
  onReply: NonNullable<CanonicalGroupHistoryProps['onReply']>
}) {
  const labels = useCanonicalGroupLabels()
  const label = fill(labels.replyTo, { name: author })
  const thread = typeof event.payload.thread_id === 'string' ? event.payload.thread_id : undefined

  return <Tip label={label}>
    <sdk.Button aria-label={label} className="text-(--ui-text-tertiary)" onClick={() => onReply(member, text, thread, author)} size="icon-xs" variant="ghost">
      <Codicon name="reply" />
    </sdk.Button>
  </Tip>
}
