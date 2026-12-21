import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import {
  assistantTextPart,
  type ChatMessage,
  chatMessageText,
  keepWaitingToolCallsRunning,
  textPart
} from '@/lib/chat-messages'
import { withoutCoveredAssistantPrefix } from '@/lib/chat-messages/coverage'
import { parseErrorSurface } from '@/lib/error-surface'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { mergeLiveAssistantRun } from './live-turn-remainder'
import { reconcileDurableHistory } from './utils'

const rowId = (row: SessionMessage) => row.row_id ?? row.id
const userText = (text: string) => textWithoutReferenceLines(text).trim()
const hasTools = (row: SessionMessage) => Array.isArray(row.tool_calls) && row.tool_calls.length > 0

const renderedText = (raw: string) => {
  const part = assistantTextPart(raw)

  return part.type === 'text' ? part.text : ''
}

interface PersistedTurn {
  prompt: ChatMessage
  start: number
  rawIntervalTexts: string[][]
  messages: ChatMessage[]
}

/** Validate the current turn's source rows against the occurrences actually painted. */
function candidateTurn(
  rows: SessionMessage[],
  messages: ChatMessage[],
  start: number,
  corrections: string[]
): PersistedTurn | null {
  const promptId = rowId(rows[start])
  const displayStart = messages.findIndex(message => message.role === 'user' && message.rowId === promptId)

  if (promptId === undefined || displayStart < 0) {
    return null
  }

  const turnMessages = messages.slice(displayStart + 1)
  const intervals: string[][] = [[]]

  for (const row of rows.slice(start + 1)) {
    if (row.role === 'user') {
      const id = rowId(row)
      // REST keeps the provider envelope in content. Compare the actual
      // displayed occurrence, just as we do for the cached correction below.
      const steer = id === undefined
        ? undefined
        : turnMessages.find(message => message.role === 'user' && message.rowId === id)
      if (!steer || userText(chatMessageText(steer)) !== userText(corrections[intervals.length - 1] ?? '')) {
        return null
      }

      intervals.push([])
    } else if (row.role === 'assistant') {
      if (!hasTools(row) || typeof row.content !== 'string' || row.display_kind === 'hidden') {
        return null
      }

      const raw = row.content

      if (!raw.trim()) {
        continue
      }

      const id = rowId(row)

      // MEDIA rendering and folding change lengths. Only source-row provenance,
      // not equal prose elsewhere in the transcript, proves display coverage.
      const rendered = renderedText(raw).trim()

      if (
        id === undefined ||
        !turnMessages.some(message =>
          message.parts.some(part => part.type === 'text' && part.sourceRowId === id && part.text.trim() === rendered)
        )
      ) {
        return null
      }

      intervals.at(-1)!.push(raw)
    } else if (row.role !== 'tool') {
      return null
    }
  }

  return {
    prompt: messages[displayStart],
    start: displayStart,
    // Keep the persisted occurrences separate: the live stream joins them
    // with whatever separator the model emitted, not the '\n\n' used to
    // display them, so the suffix cut must match occurrences, not the
    // joined text.
    rawIntervalTexts: intervals,
    messages: turnMessages
  }
}

function locateTurn(
  rows: SessionMessage[],
  messages: ChatMessage[],
  inflight: NonNullable<SessionResumeResult['inflight']>
): PersistedTurn | null {
  let candidate: PersistedTurn | null = null

  for (let index = rows.length - 1; index >= 0; index--) {
    const row = rows[index]

    // A final reply is an actual boundary; durable tool commentary is not.
    if (row.role === 'assistant' && !hasTools(row) && typeof row.content === 'string' && row.content.trim()) {
      break
    }

    if (
      row.role === 'user' &&
      row.display_kind !== 'steer' &&
      userText(String(row.content ?? '')) === userText(inflight.user ?? '')
    ) {
      candidate = candidateTurn(rows, messages, index, inflight.corrections ?? []) ?? candidate
    }
  }

  return candidate
}

function splitAtUsers(messages: ChatMessage[]) {
  const intervals: ChatMessage[][] = [[]]
  const users: ChatMessage[] = []

  for (const message of messages) {
    if (message.role === 'user') {
      users.push(message)
      intervals.push([])
    } else {
      intervals.at(-1)!.push(message)
    }
  }

  return { intervals, users }
}

/**
 * Prefix races are symmetric; cuts address raw producer text, never rendered Markdown.
 *
 * The backend concatenates stream deltas as received, so the separator the
 * live stream used between two persisted occurrences is whatever the model
 * emitted — not necessarily the '\n\n' the persisted rows are joined with.
 * Match the occurrences in order at the current position, allowing only
 * whitespace between them; anything after the last matched occurrence is
 * the genuinely new suffix. Matching is positional, never a search, so
 * equal prose elsewhere in the transcript cannot collapse unrelated turns.
 */
function unrepresentedText(snapshot: string, stored: string[]): string {
  // Separators between rounds can lead an interval after a correction.
  const leading = snapshot.length - snapshot.trimStart().length
  let text = snapshot.slice(leading)

  const occurrences = stored.map(occurrence => occurrence.trim()).filter(Boolean)

  if (!occurrences.length) {
    return snapshot
  }

  for (const [index, occurrence] of occurrences.entries()) {
    if (index > 0) {
      // Only whitespace may separate occurrences in the live stream:
      // anything else is genuinely new text and aborts the match below.
      text = text.trimStart()
    }

    if (text.startsWith(occurrence)) {
      text = text.slice(occurrence.length)
    } else if (occurrence.startsWith(text)) {
      // The live stream ends inside this occurrence; nothing is
      // unrepresented yet.
      return ''
    } else {
      return snapshot
    }
  }

  return text
}

function snapshotIntervals(inflight: NonNullable<SessionResumeResult['inflight']>): string[] {
  const text = inflight.assistant ?? ''
  const corrections = inflight.corrections ?? []
  const offsets = inflight.correction_offsets

  if (!corrections.length) {
    return [text]
  }

  // Python's len() counts Unicode code points, unlike JS string offsets.
  const characters = Array.from(text)

  const usable =
    offsets?.length === corrections.length &&
    offsets.every(
      (offset, index) =>
        Number.isInteger(offset) &&
        offset >= 0 &&
        offset <= characters.length &&
        (!index || offset >= offsets[index - 1])
    )

  if (!usable) {
    return [text, ...corrections.map(() => '')]
  }

  return [...offsets, characters.length].map((end, index) =>
    characters.slice(index ? offsets[index - 1] : 0, end).join('')
  )
}

/**
 * Reconcile the anchored partial turn before role-ordinal pairing sees it.
 * Missing provenance takes the legacy path without subtracting any snapshot text.
 */
export function reconcilePersistedLiveTurn(
  messages: ChatMessage[],
  previous: ChatMessage[],
  rows: SessionMessage[],
  projection: Pick<SessionResumeResult, 'inflight' | 'queued' | 'session_id'>
): ChatMessage[] | null {
  const inflight = projection.inflight

  if (!inflight?.user) {
    return null
  }

  // A redirect with no visible output inserts a hidden assistant checkpoint
  // before the correction for model alternation. It is neither a final reply
  // nor a tool round. Both the backward scan and candidate validation must
  // see the same boundaries; the user row still needs an exact match.
  const source = rows.filter((row, index) => {
    const next = rows[index + 1]
    if (row.role !== 'assistant' || row.display_kind !== 'hidden' || hasTools(row) || next?.role !== 'user') {
      return true
    }
    // _apply_active_turn_redirect writes an empty checkpoint and an untagged
    // correction. Never cross a possible new opening prompt on that evidence.
    const plainRedirect = row.content === '' && next.display_kind == null &&
      userText(String(next.content ?? '')) !== userText(inflight.user ?? '')
    return next.display_kind !== 'steer' && !plainRedirect
  })
  const turn = locateTurn(source, messages, inflight)

  if (!turn) {
    return null
  }

  let localStart = previous.findIndex(message => message.role === 'user' && message.rowId === turn.prompt.rowId)

  if (localStart < 0) {
    const tools = new Set(
      turn.messages.flatMap(message =>
        message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : []))
      )
    )

    // Optimistic prompt rows have no durable id yet. Shared tool identity after
    // the matching prompt can anchor the turn, never the prompt text alone.
    localStart = previous.findLastIndex(
      (message, index) =>
        message.role === 'user' &&
        userText(chatMessageText(message)) === userText(chatMessageText(turn.prompt)) &&
        previous
          .slice(index + 1)
          .some(row => row.parts.some(part => part.type === 'tool-call' && tools.has(part.toolCallId)))
    )
  }

  const stored = splitAtUsers(turn.messages)
  const cached = splitAtUsers(localStart >= 0 ? previous.slice(localStart + 1) : [])
  const snapshots = snapshotIntervals(inflight)
  const corrections = inflight.corrections ?? []

  const result = reconcileDurableHistory(
    messages.slice(0, turn.start + 1),
    localStart >= 0 ? previous.slice(0, localStart + 1) : previous
  )

  const turnStart = result.length

  let pairedLocal = localStart >= 0
  let unpairedLocal: ChatMessage[] = []

  for (let index = 0; index < snapshots.length; index++) {
    const durable = stored.intervals[index] ?? []
    const raw = turn.rawIntervalTexts[index] ?? []
    // No usable correction offsets means only the complete initial prefix can
    // be proven; don't apply a later interval's normalized length to this dump.
    const text = unrepresentedText(snapshots[index], raw)

    const final = index === snapshots.length - 1
    const error = final ? inflight.error?.trim() : undefined
    const local = pairedLocal ? withoutCoveredAssistantPrefix(durable, cached.intervals[index] ?? []) : []

    // When the snapshot suffix is fully covered, the durable row can regain
    // liveness from the local pending tool call below. In that case the
    // final empty projection would be a second pending bubble, not the
    // stream's only placeholder.
    const waitingToolCallIds = new Set(
      previous
        .filter(message => message.pending)
        .flatMap(message =>
          message.parts.flatMap(part =>
            part.type === 'tool-call' && part.result === undefined && part.completedAt === undefined && part.toolCallId
              ? [part.toolCallId]
              : []
          )
        )
    )
    const durableCarriesLiveness = durable.some(
      message =>
        message.pending ||
        message.parts.some(
          part =>
            part.type === 'tool-call' &&
            part.result === undefined &&
            part.completedAt === undefined &&
            part.toolCallId !== undefined &&
            waitingToolCallIds.has(part.toolCallId)
        )
    )
    const localHasContent = local.some(
      message =>
        chatMessageText(message).trim() || message.parts.some(part => part.type !== 'text') || message.error
    )
    const suppressEmptyFinal = final && !text.trim() && !error && durableCarriesLiveness && !localHasContent

    const projected: ChatMessage[] =
      text.trim() || (final && !suppressEmptyFinal)
        ? [
            {
              id: final
                ? `assistant-stream-${projection.session_id}`
                : `inflight-assistant-segment-${index}-${projection.session_id}`,
              role: 'assistant',
              parts: text.trim() ? [assistantTextPart(text)] : [],
              pending: final && Boolean(inflight.streaming),
              ...(!final ? { interim: true } : {}),
              ...(error ? { error, errorSurface: parseErrorSurface(inflight.error_surface) ?? undefined } : {})
            }
          ]
        : []

    result.push(...durable, ...mergeLiveAssistantRun(projected, local))

    if (!final) {
      const correction = stored.users[index] ?? {
        id: `user-inflight-correction-${index}-${projection.session_id}`,
        role: 'user' as const,
        parts: [textPart(corrections[index])]
      }

      result.push(correction)

      if (
        pairedLocal &&
        (!cached.users[index] || userText(chatMessageText(cached.users[index])) !== userText(corrections[index]))
      ) {
        unpairedLocal = cached.users
          .slice(index)
          .flatMap((user, offset) => [user, ...cached.intervals[index + offset + 1]])
        pairedLocal = false
      }
    }
  }

  if (pairedLocal) {
    result.push(
      ...cached.users
        .slice(corrections.length)
        .flatMap((user, index) => [user, ...cached.intervals[corrections.length + index + 1]])
    )
  }

  result.push(...unpairedLocal)

  if (projection.queued?.user) {
    const id = `user-queued-${projection.session_id}`

    const queuedIndex = result.findIndex(
      (message, index) => index >= turnStart && message.role === 'user' && message.id === id
    )

    const parts = [textPart(projection.queued.user)]

    // The anchored turn has one next-turn queue slot. Refresh its projection
    // in place; equal correction/optimistic user text is a different occurrence.
    if (queuedIndex >= 0) {
      result[queuedIndex] = { ...result[queuedIndex], parts }
    } else {
      result.push({ id, role: 'user', parts })
    }
  }

  return keepWaitingToolCallsRunning(result, previous)
}
