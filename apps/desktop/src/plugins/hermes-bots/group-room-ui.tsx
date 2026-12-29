/**
 * Presentational parts both room views share (gateway-owned `canonical-group-workspace.tsx`
 * and the Desktop-driven `group-chat-view.tsx`), so the two cannot drift apart. They read as
 * the app's own session chat: transcript rows with avatar + name + time, the main composer's
 * surface and icon buttons, and ghost/icon header actions with the app's tooltips.
 */

import {
  Button,
  cn,
  Codicon,
  composerInputBacking,
  composerSurfaceRing,
  firstStrongDirection,
  GHOST_ICON_BTN,
  GlyphSpinner,
  PRIMARY_ICON_BTN,
  relativeTime,
  Tip,
  useI18n
} from '@hermes/plugin-sdk'
import {
  type ComponentProps,
  type FormEvent,
  type ReactNode,
  useLayoutEffect,
  useReducer,
  useSyncExternalStore
} from 'react'

import type { GroupReasonMessages } from './group-reason-locales'
import { groupReasonText } from './group-reason-text'
import {
  busyAt,
  type BusyMember,
  formatElapsed,
  isBusyStatus,
  type MemberStatus,
  type RoomCycle
} from './group-room-status'

/** The Chat Text Size scope the session transcript and composer get from `styles.css`, for the room's
 *  own transcript and input (they sit outside those slots): text scales, surrounding chrome does not. */
export const ROOM_TEXT_SCALE =
  '[--conversation-text-font-size:calc(var(--conversation-text-base-size)*var(--chat-text-scale,1))]'

/** Plugin copy uses `{name}` style slots so one string table serves every locale. */
export const fill = (template: string, values: Record<string, number | string>) =>
  template.replace(/\{(\w+)\}/g, (_, key: string) => String(values[key] ?? ''))

export interface RoomStatusLabels extends GroupReasonMessages {
  statusWorking: string
  statusStalled: string
  memberQueued: string
  statusReplied: string
  statusPassed: string
  statusFailed: string
  statusCancelled: string
  statusUnavailable: string
  statusIdle: string
  roundOf: string
  round: string
  cycleWorking: string
  cycleSettled: string
  cycleBounded: string
  cycleMessageCap: string
  cycleStopped: string
  roomStopped: string
  typing: string
  typingTool: string
}

/** A member's status as shown right now: a busy member resolved against the clock (working or stalled). */
type ShownStatus = Exclude<MemberStatus, BusyMember> | ReturnType<typeof busyAt>
type ShownKind = ShownStatus['kind']

// Every view reads one published snapshot, including during unrelated renders between timer ticks.
const clock = {
  now: Date.now() / 1000,
  listeners: new Set<() => void>(),
  timer: undefined as ReturnType<typeof setInterval> | undefined
}
const clockSeconds = () => clock.now

const publishClock = () => {
  const now = Date.now() / 1000

  if (now === clock.now) {
    return
  }
  clock.now = now
  clock.listeners.forEach(notify => notify())
}

const subscribeClock = (listener: () => void) => {
  clock.listeners.add(listener)
  clock.timer ??= setInterval(publishClock, 1000)

  return () => {
    clock.listeners.delete(listener)

    if (!clock.listeners.size) {
      clearInterval(clock.timer)
      clock.timer = undefined
    }
  }
}

const noClock = () => () => undefined

/** Fractional epoch seconds, published once per tick and refreshed before a newly busy view paints. */
function useClockSeconds(live: boolean): number {
  const now = useSyncExternalStore(live ? subscribeClock : noClock, clockSeconds)
  const [, redraw] = useReducer((value: number) => value + 1, 0)

  useLayoutEffect(() => {
    if (!live) {
      return
    }
    publishClock()
    // useSyncExternalStore subscribes passively; the joining leaf must also reread before paint.
    redraw()
  }, [live])

  return now
}

/** `status` on the shared clock. A newly busy leaf refreshes the snapshot before its first paint. */
export function useShownStatus(status: MemberStatus): ShownStatus {
  const busy = isBusyStatus(status)
  const now = useClockSeconds(busy)

  return busy ? busyAt(status, now) : status
}

const isShownBusy = (status: ShownStatus): status is ReturnType<typeof busyAt> =>
  status.kind === 'working' || status.kind === 'stalled'

export const shownDetail = (status: ShownStatus) => ('detail' in status && status.detail) || undefined

const STATUS_TONE: Record<ShownKind, string> = {
  unknown: 'text-(--ui-text-quaternary)',
  idle: 'text-(--ui-text-tertiary)',
  queued: 'text-(--ui-text-tertiary)',
  working: 'text-(--ui-accent)',
  stalled: 'text-(--ui-warning,var(--ui-text-secondary))',
  replied: 'text-(--ui-text-tertiary)',
  passed: 'text-(--ui-text-tertiary)',
  failed: 'text-destructive',
  cancelled: 'text-(--ui-text-tertiary)',
  unavailable: 'text-destructive'
}

const STATUS_WORD: Record<Exclude<ShownKind, 'unknown'>, keyof RoomStatusLabels> = {
  idle: 'statusIdle',
  queued: 'memberQueued',
  working: 'statusWorking',
  stalled: 'statusStalled',
  replied: 'statusReplied',
  passed: 'statusPassed',
  failed: 'statusFailed',
  cancelled: 'statusCancelled',
  unavailable: 'statusUnavailable'
}

/** One grammar for every member: a status word or the tool, then time.
 *  `terminal · 1m20s`, `working · 12s`, `no progress for 2m05s`, `failed · <reason>`, `idle`. */
export function memberStatusText(status: ShownStatus, labels: RoomStatusLabels): string {
  if (isShownBusy(status)) {
    // A stalled member shows one timer: how long it has been quiet.
    const elapsed =
      status.kind === 'working' && status.elapsedS !== undefined ? formatElapsed(status.elapsedS) : undefined
    const lead =
      status.kind === 'stalled' ? fill(labels.statusStalled, { time: formatElapsed(status.quietS ?? 0) }) : ''

    return [lead, status.tool || (lead ? '' : labels.statusWorking), elapsed].filter(Boolean).join(' · ')
  }

  if (status.kind === 'unknown') {
    return '…'
  }

  const word = labels[STATUS_WORD[status.kind]]

  const reason =
    'reason' in status
      ? groupReasonText(status.reason, labels) || groupReasonText(status.detail?.split('\n')[0], labels)
      : ''

  return reason ? `${word} · ${reason}` : word
}

export function MemberStatusChip({
  avatar,
  badge,
  labels,
  name,
  phase,
  status: given
}: {
  avatar: ReactNode
  badge?: string
  labels: RoomStatusLabels
  name: string
  phase?: string
  status: MemberStatus
}) {
  const status = useShownStatus(given)
  const text = memberStatusText(status, labels)
  const detail = 'detail' in status ? groupReasonText(status.detail, labels) : ''

  return (
    <Tip label={detail ? `${name} · ${detail}` : `${name} · ${text}`}>
      <li
        className="inline-flex h-6 min-w-0 items-center gap-1.5 rounded-full bg-(--ui-bg-quaternary) pl-0.5 pr-2.5 text-xs"
        data-member-status={status.kind}
        data-phase={phase}
        tabIndex={0}
      >
        <span className="shrink-0">{avatar}</span>
        <span className="shrink-0 font-medium text-foreground">{name}</span>
        {badge && (
          <span
            className="shrink-0 rounded-sm bg-(--ui-accent)/15 px-1 text-[0.625rem] font-medium text-(--ui-accent)"
            data-member-badge=""
          >
            {badge}
          </span>
        )}
        <span aria-hidden="true" className="text-(--ui-text-quaternary)">
          ·
        </span>
        {isShownBusy(status) && (
          <span aria-hidden="true" className={STATUS_TONE[status.kind]}>
            <GlyphSpinner />
          </span>
        )}
        <span className={cn('min-w-0 truncate tabular-nums', STATUS_TONE[status.kind])}>{text}</span>
      </li>
    </Tip>
  )
}

/** Avatar column width shared by message, typing and notice rows, so every body starts on one edge. */
export const ROOM_AVATAR_SIZE = 28
const AVATAR_COLUMN = 'w-7 shrink-0'

/** One transcript row matching regular chat: the human user's bubble sits right-aligned
 *  (identical to regular chat's `.composer-human-message` with no left avatar gutter), while
 *  bots sit left-aligned with their circular orb avatar, display name, `@handle`, and bare
 *  markdown prose. */
// "3 minutes ago" moves on by itself: the transcript around it is not redrawn while a room is quiet.
const MESSAGE_TIME_REFRESH_MS = 10_000
const messageTimes = {
  listeners: new Set<() => void>(),
  timer: undefined as ReturnType<typeof setInterval> | undefined
}

const subscribeMessageTimes = (listener: () => void) => {
  messageTimes.listeners.add(listener)
  messageTimes.timer ??= setInterval(() => messageTimes.listeners.forEach(notify => notify()), MESSAGE_TIME_REFRESH_MS)

  return () => {
    messageTimes.listeners.delete(listener)

    if (!messageTimes.listeners.size) {
      clearInterval(messageTimes.timer)
      messageTimes.timer = undefined
    }
  }
}

function MessageTime({ timestampMs }: { timestampMs: number }) {
  const { locale } = useI18n()
  const text = useSyncExternalStore(subscribeMessageTimes, () => relativeTime(timestampMs, undefined, locale))

  return (
    <time
      className="shrink-0 text-[0.6875rem] tabular-nums text-(--ui-text-tertiary)"
      dateTime={new Date(timestampMs).toISOString()}
    >
      {text}
    </time>
  )
}

export function RoomMessage({
  actions,
  author,
  avatar,
  badge,
  children,
  handle,
  isUser = false,
  text,
  timestampMs
}: {
  actions?: ReactNode
  author?: ReactNode
  avatar?: ReactNode
  badge?: ReactNode
  children: ReactNode
  handle?: string
  isUser?: boolean
  text?: string
  timestampMs?: number
}) {
  const timeNode =
    typeof timestampMs === 'number' && Number.isFinite(timestampMs) ? <MessageTime timestampMs={timestampMs} /> : null
  // A room message holds rendered markdown whose blocks carry their own dir, so
  // `dir="auto"` here would see no text and resolve LTR — flipping an RTL
  // message's table. Resolve the message direction from its source text
  // instead (children as a fallback for callers that pass plain content).
  const messageDir = firstStrongDirection(text ?? children) ?? 'auto'

  if (isUser) {
    return (
      <div className="group/room-message flex flex-col items-end py-2.5" data-room-message="user">
        <div
          className="mb-1 flex max-w-[min(100%,max(23.75rem,60%))] items-center justify-end gap-1.5"
          data-room-message-meta=""
        >
          {actions && (
            <div
              className="flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover/room-message:opacity-100 focus-within:opacity-100"
              data-room-message-actions=""
            >
              {actions}
            </div>
          )}
          {author && (
            <span className="truncate text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-[calc(1rem*var(--conversation-meta-scale,1))] font-medium text-(--ui-text-tertiary)">
              {author}
            </span>
          )}
          {badge}
          {timeNode}
        </div>
        <div
          className={cn(
            ROOM_TEXT_SCALE,
            'composer-human-message wrap-anywhere w-fit max-w-[min(100%,max(23.75rem,60%))] min-w-0 rounded-xl border border-(--ui-stroke-tertiary) bg-(--dt-user-bubble) px-3 py-2 text-left text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground [&_pre]:whitespace-pre-wrap'
          )}
          data-selectable-text="true"
          dir={messageDir}
        >
          {children}
        </div>
      </div>
    )
  }

  const showHandle = Boolean(
    handle &&
    typeof author === 'string' &&
    author.trim().toLowerCase() !== handle.trim().toLowerCase() &&
    !author.includes(`@${handle}`)
  )

  return (
    <div className="group/room-message flex items-start gap-3 py-2.5" data-room-message="member">
      <div className={cn(AVATAR_COLUMN, 'mt-0.5')}>{avatar}</div>
      <div className="min-w-0 flex-1">
        <div className="flex min-h-5 items-center gap-2" data-room-message-meta="">
          {author && (
            <span className="truncate text-[0.8125rem] font-semibold text-foreground" data-room-speaker-name="">
              {author}
            </span>
          )}
          {showHandle && (
            <span className="shrink-0 text-xs text-(--ui-text-tertiary)" data-room-speaker-handle="">
              @{handle}
            </span>
          )}
          {badge}
          {timeNode}
          {actions && (
            <div
              className="ml-auto flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover/room-message:opacity-100 focus-within:opacity-100"
              data-room-message-actions=""
            >
              {actions}
            </div>
          )}
        </div>
        <div
          className={cn(
            ROOM_TEXT_SCALE,
            'wrap-anywhere mt-1 min-w-0 text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground [&_pre]:whitespace-pre-wrap'
          )}
          data-selectable-text="true"
          dir={messageDir}
        >
          {children}
        </div>
      </div>
    </div>
  )
}

/** A one-line notice in the transcript (a failed turn, Stop), on the message rows' left edge. */
export function RoomNoticeRow({ avatar, children, kind }: { avatar?: ReactNode; children: ReactNode; kind: string }) {
  return (
    <div className="flex min-w-0 items-center gap-3 py-1" data-room-notice={kind}>
      <div className={cn(AVATAR_COLUMN, 'flex justify-end')}>{avatar}</div>
      <div className="flex min-w-0 flex-1 items-center gap-2 text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-[calc(1rem*var(--conversation-meta-scale,1))]">
        {children}
      </div>
    </div>
  )
}

/** A compact centred activity row between messages (handoffs, notices). */
export function RoomActivityRow({
  children,
  icon = 'arrow-small-right',
  tone
}: {
  children: ReactNode
  icon?: string
  tone?: string
}) {
  return (
    <div
      className={cn('flex items-center justify-center gap-1.5 py-1 text-xs text-(--ui-text-tertiary)', tone)}
      data-room-activity=""
    >
      <Codicon className="shrink-0" name={icon} size="0.8125rem" />
      <span className="wrap-anywhere">{children}</span>
    </div>
  )
}

/** The in-progress message a working member gets at the end of the transcript: its avatar on
 *  the message rows' edge, then typing dots and the chip's own words (`scout · terminal · 7s`). */
export function RoomTypingRow({
  avatar,
  labels,
  name,
  status: given
}: {
  avatar: ReactNode
  labels: RoomStatusLabels
  name: string
  status: BusyMember
}) {
  const status = useShownStatus(given) as ReturnType<typeof busyAt> // a busy member always resolves busy
  const line = status.tool ? fill(labels.typingTool, { name, tool: status.tool }) : fill(labels.typing, { name })

  return (
    <div className="flex items-start gap-3 py-2" data-room-typing={status.kind}>
      <div className={cn(AVATAR_COLUMN, 'mt-0.5')}>{avatar}</div>
      <Tip label={line}>
        <div className="inline-flex min-w-0 items-center gap-2 rounded-2xl bg-(--ui-bg-quaternary) px-3 py-1.5">
          <span aria-hidden="true" className="inline-flex shrink-0 gap-1">
            {[0, 160, 320].map(delay => (
              <span
                className="size-1.5 animate-pulse rounded-full bg-(--ui-text-secondary)"
                key={delay}
                style={{ animationDelay: `${delay}ms` }}
              />
            ))}
          </span>
          <span
            className={cn(
              'min-w-0 truncate text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-[calc(1rem*var(--conversation-meta-scale,1))] tabular-nums',
              status.kind === 'stalled' ? STATUS_TONE.stalled : 'text-(--ui-text-secondary)'
            )}
          >
            {`${name} · ${memberStatusText(status, labels)}`}
          </span>
        </div>
      </Tip>
    </div>
  )
}

/** `Round 2 of 3 · Working: builder (terminal, 1m20s)` while members work, else how it ended. */
export function roomCycleText(cycle: RoomCycle, labels: RoomStatusLabels, working: string[]): string {
  if (cycle.kind !== 'working') {
    return labels[
      (
        {
          settled: 'cycleSettled',
          bounded: 'cycleBounded',
          messageCap: 'cycleMessageCap',
          stopped: 'cycleStopped',
          stopRequested: 'roomStopped'
        } as const
      )[cycle.kind]
    ]
  }

  const round = cycle.maxRounds
    ? fill(labels.roundOf, { n: cycle.round, max: cycle.maxRounds })
    : fill(labels.round, { n: cycle.round })

  return working.length ? `${round} · ${fill(labels.cycleWorking, { names: working.join(', ') })}` : round
}

export function RoomCycleFooter({
  cycle,
  labels,
  text,
  working
}: {
  cycle: null | RoomCycle
  labels: RoomStatusLabels
  text?: string
  working: string[]
}) {
  if (!cycle) {
    return null
  }

  // A slim strip docked on the composer (RoomComposer `status`), not a line floating in the transcript.
  return (
    <div
      className="flex min-w-0 items-center gap-1.5 px-2 pb-1.5 text-xs text-(--ui-text-tertiary)"
      data-room-cycle={cycle.kind}
      role="status"
    >
      {cycle.kind === 'working' ? (
        <span aria-hidden="true" className="text-(--ui-accent)">
          <GlyphSpinner />
        </span>
      ) : (
        <Codicon className="shrink-0" name={cycle.kind === 'settled' ? 'check' : 'circle-slash'} size="0.75rem" />
      )}
      <span className="min-w-0 truncate">{text ?? roomCycleText(cycle, labels, working)}</span>
    </div>
  )
}

/** The room header: title (opens details), member avatar stack + status chips, Stop while
 *  the room works, and the overflow/details trigger. */
export function RoomHeader({
  backLabel,
  children,
  onBack,
  onStop,
  onTitle,
  stopDisabled,
  stopLabel,
  title,
  titleExpanded,
  titleLabel,
  trailing,
  working
}: {
  backLabel?: string
  children?: ReactNode
  onBack?: () => void
  onStop?: () => void
  onTitle?: () => void
  stopDisabled?: boolean
  stopLabel: string
  title: ReactNode
  titleExpanded?: boolean
  titleLabel?: string
  trailing?: ReactNode
  working: boolean
}) {
  // Inner column matches the transcript and composer so every edge aligns with regular chat;
  // right padding keeps room for Simple mode's floating top-right panel toggle.
  return (
    <header className="shrink-0 border-b border-(--ui-stroke-secondary) px-4 pb-2.5 pt-2 pr-12" data-room-header="">
      <div
        className="mx-auto flex w-full max-w-[var(--portal-conversation-column,48rem)] min-w-0 flex-col gap-2"
        data-room-header-inner=""
      >
        <div className="flex min-w-0 items-center gap-1">
          {onBack && (
            <Tip label={backLabel}>
              <Button
                aria-label={backLabel}
                className="text-(--ui-text-tertiary)"
                onClick={onBack}
                size="icon-sm"
                variant="ghost"
              >
                <Codicon name="arrow-left" />
              </Button>
            </Tip>
          )}
          {onTitle ? (
            <Tip label={typeof title === 'string' ? title : titleLabel}>
              <Button
                aria-expanded={titleExpanded}
                aria-label={titleLabel}
                className="min-w-0 flex-1 shrink justify-start overflow-hidden rounded-md px-1 text-[0.9375rem] font-semibold text-foreground hover:bg-(--chrome-action-hover)"
                onClick={onTitle}
                size="inline"
                variant="text"
              >
                <span className="min-w-0 truncate" title={typeof title === 'string' ? title : undefined}>
                  {title}
                </span>
              </Button>
            </Tip>
          ) : (
            <h2 className="min-w-0 flex-1 truncate px-1 text-[0.9375rem] font-semibold text-foreground">{title}</h2>
          )}
          <div className="ml-auto flex shrink-0 items-center gap-0.5" data-room-header-actions="">
            {working && onStop && (
              <Tip label={stopLabel}>
                <Button
                  aria-label={stopLabel}
                  className="text-(--ui-accent)"
                  disabled={stopDisabled}
                  onClick={onStop}
                  size="icon-sm"
                  variant="ghost"
                >
                  <Codicon name="debug-stop" />
                </Button>
              </Tip>
            )}
            {trailing}
          </div>
        </div>
        {children}
      </div>
    </header>
  )
}

/** Up to `max` overlapping avatars, the rest as `+N`. */
export function AvatarStack({ avatars, max = 4 }: { avatars: { key: string; node: ReactNode }[]; max?: number }) {
  const shown = avatars.slice(0, max)

  return (
    <span className="inline-flex shrink-0 items-center -space-x-1.5" data-avatar-stack="">
      {shown.map(({ key, node }) => (
        <span
          className="inline-flex shrink-0 overflow-hidden rounded-full ring-2 ring-(--ui-bg-primary,var(--dt-background))"
          key={key}
        >
          {node}
        </span>
      ))}
      {avatars.length > max && (
        <span className="pl-2.5 text-[0.625rem] text-(--ui-text-tertiary)">+{avatars.length - max}</span>
      )}
    </span>
  )
}

/** The main composer's surface around a plugin input: ring, fill, ghost attach on the left,
 *  the round primary send on the right. Enter sends (the input owns that). `attach` renders
 *  straight into the surface grid: its parts pick `ROOM_COMPOSER_AREAS` (the attach button,
 *  the pending-file chips). */
export function RoomComposer({
  above,
  attach,
  canSend,
  children,
  onSubmit,
  sendLabel,
  status,
  ...form
}: {
  above?: ReactNode
  attach?: ReactNode
  canSend: boolean
  children: ReactNode
  onSubmit: () => void
  sendLabel: string
  /** The room's slim status strip (round, who works), docked on the surface's top edge. */
  status?: ReactNode
} & Omit<ComponentProps<'form'>, 'onSubmit'>) {
  return (
    <form
      {...form}
      className={cn('pb-3 pt-1', form.className)}
      data-room-composer=""
      onSubmit={(event: FormEvent) => {
        event.preventDefault()
        onSubmit()
      }}
    >
      {status}
      <div
        className={cn('relative isolate rounded-2xl', composerSurfaceRing)}
        data-room-composer-surface=""
        data-slot="room-composer-surface"
      >
        <span aria-hidden className="portal-composer-edge hidden" data-room-composer-edge="" />
        <div aria-hidden className={composerInputBacking} />
        <div
          className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-end gap-x-(--composer-control-gap) gap-y-1 px-(--composer-surface-pad-x) py-(--composer-surface-pad-y) [grid-template-areas:'reply_reply_reply''files_files_files''attach_input_send']"
          data-room-composer-grid=""
        >
          {above && (
            <div className="min-w-0 [grid-area:reply]" data-room-reply-slot="">
              {above}
            </div>
          )}
          {attach}
          <div className="min-w-0 [grid-area:input]">{children}</div>
          <Tip label={sendLabel}>
            <Button
              aria-label={sendLabel}
              className={cn(PRIMARY_ICON_BTN, 'room-composer-send mb-1 [grid-area:send]')}
              disabled={!canSend}
              type="submit"
            >
              <span aria-hidden="true" className="room-composer-send-label hidden min-w-0 truncate">
                {sendLabel}
              </span>
              <Codicon className="room-composer-send-icon-classic" name="arrow-up" size="0.875rem" />
              <Codicon className="room-composer-send-icon-portal hidden" name="newline" size="1rem" />
            </Button>
          </Tip>
        </div>
      </div>
    </form>
  )
}

/** Where an attachment control sits inside a `RoomComposer` surface. */
export const ROOM_COMPOSER_AREAS = { button: 'mb-1 [grid-area:attach]', files: 'min-w-0 [grid-area:files]' } as const

/** The ghost `+` the main composer uses for attachments. */
export function RoomAttachButton({
  disabled,
  label,
  onClick
}: {
  disabled?: boolean
  label: string
  onClick: () => void
}) {
  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className={GHOST_ICON_BTN}
        disabled={disabled}
        onClick={onClick}
        size="icon"
        type="button"
        variant="ghost"
      >
        <Codicon name="add" size="0.875rem" />
      </Button>
    </Tip>
  )
}

/** `Replying to Ada: first line…` above the composer, dismissible. */
export function RoomReplyChip({
  cancelLabel,
  label,
  onCancel,
  quote
}: {
  cancelLabel: string
  label: string
  onCancel: () => void
  quote?: string
}) {
  return (
    <div
      className="flex min-w-0 items-center gap-1.5 rounded-lg bg-(--chrome-action-hover) px-2 py-1 text-[0.6875rem]"
      data-room-reply=""
    >
      <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="reply" size="0.75rem" />
      <span className="shrink-0 font-medium text-foreground">{label}</span>
      {quote && <span className="min-w-0 truncate text-(--ui-text-tertiary)">{quote}</span>}
      <Button
        aria-label={cancelLabel}
        className="ml-auto"
        onClick={onCancel}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <Codicon name="close" />
      </Button>
    </div>
  )
}

/** Borderless input inside a `RoomComposer` surface (the surface owns the ring). */
export const ROOM_COMPOSER_INPUT_CLASS = `${ROOM_TEXT_SCALE} !border-transparent !bg-transparent !shadow-none min-h-(--composer-input-min-height) px-1 py-1 text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) placeholder:text-(--ui-text-tertiary)`
