import { useAui, useAuiState } from '@assistant-ui/react'
import { createContext, type ReactNode, use } from 'react'

import { ranOnUserDevice, UserDeviceMark } from '@/components/assistant-ui/tool/user-device-badge'
import { SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { isSilentTool, isVisibleWhenWorkFolded } from '@/lib/tool-render-class'

/**
 * A finished turn's work folds into one line.
 *
 * While the agent works, every thought and tool call is its own one-line row,
 * with whatever it said between them. Once the turn settles, all of that folds
 * into a single "Worked for 1m 3s" line above the answer; opening it brings the
 * rows back, and each row still opens onto its command and output.
 *
 * "Work" is everything up to the turn's last thought or tool call, across every
 * bubble the turn spans (the live view spreads one turn over several bubbles,
 * history folds it into one, and both have to agree). The prose after that is
 * the answer and stays put.
 */

/** One message of a response, as the fold needs it. */
export interface TurnWorkRow {
  id: string
  /** Index of the message's last reasoning or drawn tool-call part; -1 when it holds none. */
  lastWorkIndex: number
  /**
   * Index of the message's last non-empty text part; -1 when it holds none. The
   * turn's answer is the last row's post-work prose, which the fold must never
   * hide — even when work (a verify-on-stop pass, a post-answer call) trails it.
   */
  lastTextIndex: number
  /** Tool calls the fold hides: silent tools such as `todo` draw no row, and an image or a consent
   *  card stays outside the fold, so neither is work it can fold away. */
  tools: number
  /** A call acted on the user's computer: the folded line says so, like the row it hides. */
  userDevice: boolean
  /** Unix seconds: earliest part start, latest part end, and the measured turn length. */
  startedAt?: number
  completedAt?: number
  durationS?: number
}

/** Every part of a message that lies wholly before the turn's last piece of work. */
export const ALL_PARTS = Number.MAX_SAFE_INTEGER

export interface TurnWorkFold {
  /** Per message id: parts at or below this index are work, the rest are the answer. */
  cutoffs: Readonly<Record<string, number>>
  durationS?: number
  userDevice: boolean
}

/**
 * Where a response's work ends. A turn that called no tools has nothing to fold:
 * its thinking is already a single line, and folding that would only hide it.
 *
 * `promptAt` is when the user sent the turn's prompt: the work runs from there
 * to the last thing the response did, which is what "Worked for" reports when
 * the turn was not timed live (a reloaded chat).
 */
export function turnWorkFold(rows: readonly TurnWorkRow[], promptAt?: number): null | TurnWorkFold {
  const boundary = rows.findLastIndex(row => row.lastWorkIndex >= 0)

  if (boundary < 0 || !rows.some(row => row.tools > 0)) {
    return null
  }

  // The turn's answer is its last prose: the final text-bearing row. Work can
  // trail the answer — a verify-on-stop pass, a pre_verify nudge continuation,
  // any post-answer call — and the bubble holding the answer then sits before
  // the boundary. Folding it whole erased the reply the reader just watched
  // stream (it persisted in the store, painted nowhere). The answer row folds
  // at most up to its own last work part; its post-work prose always stays.
  const answerRow = rows.findLastIndex(row => row.lastTextIndex >= 0)

  const cutoffs: Record<string, number> = {}
  let startedAt = promptAt
  let completedAt: number | undefined
  let durationS: number | undefined

  rows.forEach((row, index) => {
    let cutoff = index < boundary ? ALL_PARTS : index === boundary ? row.lastWorkIndex : -1

    if (index === answerRow && cutoff > row.lastWorkIndex) {
      cutoff = row.lastWorkIndex
    }

    cutoffs[row.id] = cutoff

    if (row.startedAt !== undefined) {
      startedAt = startedAt === undefined ? row.startedAt : Math.min(startedAt, row.startedAt)
    }

    if (row.completedAt !== undefined) {
      completedAt = completedAt === undefined ? row.completedAt : Math.max(completedAt, row.completedAt)
    }

    durationS = row.durationS ?? durationS
  })

  if (durationS === undefined && startedAt !== undefined && completedAt !== undefined && completedAt > startedAt) {
    durationS = completedAt - startedAt
  }

  return {
    cutoffs,
    userDevice: rows.some(row => row.userDevice),
    ...(durationS !== undefined ? { durationS: Math.round(durationS) } : {})
  }
}

interface WorkPart {
  args?: unknown
  completedAt?: number
  text?: string
  timestamp?: number
  toolName?: string
  type: string
}

interface WorkMessageTimes {
  durationS?: unknown
  timelineCompletedAt?: unknown
  timelineTimestamp?: unknown
}

export const finiteSeconds = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined

/** The fold's view of one message: its parts, plus the times stamped on the message itself. */
export function turnWorkRow(id: string, parts: readonly WorkPart[], times: WorkMessageTimes = {}): TurnWorkRow {
  let lastWorkIndex = -1
  let lastTextIndex = -1
  let tools = 0
  let userDevice = false
  const starts: number[] = []
  const ends: number[] = []

  parts.forEach((part, index) => {
    // A silent call (a `todo` update) draws no row, so it is not where the work
    // ends: an answer written beside it is still the answer and stays out of the fold.
    const drawnCall = part.type === 'tool-call' && !isSilentTool(part.toolName ?? '')

    if (part.type === 'reasoning' || drawnCall) {
      lastWorkIndex = index
    }

    // Only prose the reader can see counts as the answer; an empty continuation
    // part (assistant-ui appends one after a tool starts) must not anchor it.
    if (part.type === 'text' && typeof part.text === 'string' && part.text.trim()) {
      lastTextIndex = index
    }

    if (drawnCall && !isVisibleWhenWorkFolded(part.toolName ?? '')) {
      tools += 1
      userDevice ||= ranOnUserDevice(part.args)
    }

    for (const value of [part.timestamp, part.completedAt]) {
      const at = finiteSeconds(value)

      if (at !== undefined) {
        ends.push(at)
      }
    }

    const start = finiteSeconds(part.timestamp)

    if (start !== undefined) {
      starts.push(start)
    }
  })

  for (const value of [times.timelineTimestamp, times.timelineCompletedAt]) {
    const at = finiteSeconds(value)

    if (at !== undefined) {
      ends.push(at)
    }
  }

  const ownStart = finiteSeconds(times.timelineTimestamp)

  if (ownStart !== undefined) {
    starts.push(ownStart)
  }

  const measured = finiteSeconds(times.durationS)

  return {
    id,
    lastWorkIndex,
    lastTextIndex,
    tools,
    userDevice,
    ...(starts.length ? { startedAt: Math.min(...starts) } : {}),
    ...(ends.length ? { completedAt: Math.max(...ends) } : {}),
    ...(measured !== undefined ? { durationS: measured } : {})
  }
}

/** "45s", "9m 54s", "1h 2m": a length read at a glance, like the line it heads. */
export function formatWorkDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))

  if (total < 60) {
    return `${total}s`
  }

  if (total < 3600) {
    const s = total % 60

    return s ? `${Math.floor(total / 60)}m ${s}s` : `${Math.floor(total / 60)}m`
  }

  const m = Math.floor((total % 3600) / 60)

  return m ? `${Math.floor(total / 3600)}h ${m}m` : `${Math.floor(total / 3600)}h`
}

interface FoldState {
  cutoffs: Readonly<Record<string, number>>
  folded: boolean
}

export const TurnWorkFoldContext = createContext<FoldState | null>(null)

function cutoffFor(fold: FoldState | null, messageId: string): number {
  return fold?.folded ? (fold.cutoffs[messageId] ?? -1) : -1
}

/** Whether the part (or part group) starting at `index` is folded away right now. */
export function useWorkFolded(messageId: string, index: number): boolean {
  return index <= cutoffFor(use(TurnWorkFoldContext), messageId)
}

/**
 * Marks a bubble that holds nothing but folded work, so it leaves no gap,
 * timestamp or notice behind (styles.css hides a root carrying the mark). A card
 * the fold keeps, or a failure, still shows. A leaf rather than a class on the
 * message root, so a turn settling never re-renders the root.
 */
export function FoldedMessageMark(): ReactNode {
  const messageId = useAuiState(s => s.message.id)
  const whole = cutoffFor(use(TurnWorkFoldContext), messageId) === ALL_PARTS

  const keepsSomething = useAuiState(
    s =>
      s.message.status?.type === 'incomplete' ||
      s.message.content.some(part => part.type === 'tool-call' && isVisibleWhenWorkFolded(part.toolName))
  )

  return whole && !keepsSomething ? <span aria-hidden className="hidden" data-slot="aui_work-folded-message" /> : null
}

/**
 * A text part's own index; assistant-ui hands it only to group components. A
 * part rendered outside an indexed provider (a quote, a standalone text) has
 * none and is never work.
 */
export function useTextPartFolded(messageId: string): boolean {
  const part = useAui().part
  const query = part.source ? (part.query as { index?: unknown } | null) : null
  const index = typeof query?.index === 'number' ? query.index : Number.POSITIVE_INFINITY

  return useWorkFolded(messageId, index)
}

/** The single line a finished turn's work folds into. */
export function TurnWorkSummary({
  durationS,
  onToggle,
  open,
  userDevice
}: {
  durationS?: number
  onToggle: () => void
  open: boolean
  userDevice: boolean
}): ReactNode {
  const { t } = useI18n()
  const copy = t.assistant.thread

  return (
    <div className="min-w-0" data-conversation-scaffold="" data-slot="aui_turn-work-summary">
      <ScaffoldRow onToggle={onToggle} open={open}>
        <span className={SCAFFOLD_LABEL_CLASS}>
          {durationS === undefined ? copy.worked : copy.workedFor(formatWorkDuration(durationS))}
        </span>
        {userDevice && <UserDeviceMark />}
      </ScaffoldRow>
    </div>
  )
}
