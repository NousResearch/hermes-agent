import { isLiveTailReplyId } from '@/lib/spoken-reply'

import { chatMessageText, lastTextPartText, normalizeWs, partsText } from './parts'
import { textFromUnknown } from './text-coerce'
import type { ChatMessage } from './types'

/** One turn's reply as read-aloud speaks it. Voice Chat has its own reader (`collectUnspokenTurnSpeech`). */
export interface TurnSpeech {
  /** The turn's durable assistant row when it has one, else its first bubble. */
  id: string
  /** Whether the newest assistant bubble is still streaming. */
  pending: boolean
  /** The turn's assistant text in message order, bubbles joined on a blank line. */
  text: string
  /** Where each bubble (and each step after a tool call) starts in `text`, ascending. */
  starts: number[]
  /** Where the turn's final reply starts in `text`: the last bubble's last text part. */
  finalStart: number
}

/**
 * Where each later step of one bubble starts in its trimmed `text`: a text part that follows a tool
 * part. A live tool-call turn streams every step into ONE bubble, and read-aloud's Stop lifts at the
 * next start, so without these a Stop would silence the rest of the turn.
 */
function stepStarts(message: ChatMessage, text: string): number[] {
  const lead = partsText(message.parts).search(/\S/)
  const found: number[] = []
  let offset = 0
  let afterTool = false

  for (const part of message.parts) {
    if (part.type !== 'text') {
      afterTool = true

      continue
    }

    const at = offset - Math.max(lead, 0)

    if (afterTool && textFromUnknown(part.text).trim() && at > 0 && at < text.length) {
      found.push(at)
    }

    afterTool &&= !textFromUnknown(part.text).trim()
    offset += textFromUnknown(part.text).length
  }

  return found
}

interface SpeechEntry {
  durable: boolean
  id: string
  message: ChatMessage
  text: string
}

/** Fold `next` into the entry holding the same reply (a live row and its saved copy), if any. */
function foldTwin(entries: SpeechEntry[], next: SpeechEntry): boolean {
  const twin = entries.find(
    entry =>
      normalizeWs(entry.text) === normalizeWs(next.text) ||
      (entry.durable !== next.durable && (entry.text.startsWith(next.text) || next.text.startsWith(entry.text)))
  )

  if (!twin) {
    return false
  }

  if (next.text.length > twin.text.length || (next.text.length === twin.text.length && next.durable && !twin.durable)) {
    Object.assign(twin, next)
  }

  return true
}

/**
 * Where the turn anchored at `anchor` ends: the first user row after it.
 *
 * An assistant anchor whose next row is a user row sits just BEFORE the turn being read, so that
 * user row opens the turn and the one after it closes it. Any other assistant anchor is inside its
 * own turn. Without this bound a later turn's reply is read as part of this one.
 */
function turnBoundary(messages: readonly ChatMessage[], anchor: number): number {
  const opensNext = messages[anchor]?.role !== 'user' && messages[anchor + 1]?.role === 'user'
  const end = messages.findIndex((message, index) => index > anchor + (opensNext ? 1 : 0) && message.role === 'user')

  return end < 0 ? messages.length : end
}

/**
 * Collect every unspoken assistant bubble after `lastSpokenId`, in order.
 *
 * A turn with tool calls produces several assistant bubbles — narration
 * ("Let me check…") sealed as interims, then the final answer as a fresh
 * bubble. Voice conversation speaks a turn through ONE live session bound to
 * one response id, so it needs all of that text as a single growing string;
 * selecting only one bubble silently drops everything after it. The blank-line
 * join is a sentence boundary for the server's cutter, so a sealed bubble's
 * tail is flushed as soon as the next bubble starts.
 *
 * If `lastSpokenId` is missing or stale (session id assigned mid-turn,
 * live-tail rewrite missed), do **not** fall back to index -1 — that replays
 * every earlier assistant turn as one speech string. Bound to the current
 * turn (assistant bubbles after the last user message) instead. Hidden user
 * rows count: a widget intent (`display_kind: hidden`) is a real turn for the
 * agent even though no bubble renders. A slice with no user row (mid-turn
 * interims only) still collects those assistants.
 */
export function collectTurnSpeech(
  messages: ChatMessage[],
  lastSpokenId: string | null
): TurnSpeech | null {
  let spokenIndex = lastSpokenId ? messages.findLastIndex(m => m.id === lastSpokenId) : -1

  if (spokenIndex < 0) {
    const lastUser = messages.findLastIndex(m => m.role === 'user')

    if (lastUser >= 0) {
      spokenIndex = lastUser
    }
  }

  const boundary = turnBoundary(messages, spokenIndex)
  let pending = false
  // The live row (`assistant-stream-*`) and its durable twin carry the same text, so collecting both
  // would speak it twice. They fold into one entry: the longer text, the durable id.
  const entries: SpeechEntry[] = []

  for (const message of messages.slice(spokenIndex + 1, boundary)) {
    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    pending = Boolean(message.pending)
    const text = chatMessageText(message).trim()

    if (!text) {
      continue
    }

    const durable = !isLiveTailReplyId(message.id)

    // Fold against EVERY collected entry, not just the previous one: tool narration can put another
    // bubble between the live row and its twin. Only the twin shape folds (identical text, or a prefix
    // pair with exactly one side live), so equal prose in genuinely different bubbles is left alone.
    if (foldTwin(entries, { durable, id: message.id, message, text })) {
      continue
    }

    entries.push({ durable, id: message.id, message, text })
  }

  if (!entries.length) {
    return null
  }

  // The anchor is the turn's durable row when one exists (the live id form is
  // transient), else the first collected row.
  const anchor = entries.find(entry => entry.durable) ?? entries[0]
  const starts: number[] = []
  let offset = 0

  let lastBubbleStart = 0

  for (const entry of entries) {
    lastBubbleStart = offset
    starts.push(offset, ...stepStarts(entry.message, entry.text).map(step => offset + step))
    offset += entry.text.length + 2 // the '\n\n' join
  }

  // A hydrated tool-call turn folds its progress notes and its final reply into ONE bubble; the final
  // reply is that bubble's last text part.
  const last = entries[entries.length - 1]
  const finalPart = lastTextPartText(last.message)
  const finalInLast = finalPart ? last.text.lastIndexOf(finalPart) : -1
  const finalStart = lastBubbleStart + Math.max(finalInLast, 0)

  return { finalStart, id: anchor.id, pending, starts, text: entries.map(entry => entry.text).join('\n\n') }
}

/**
 * The newest turn that has assistant text to speak.
 *
 * `collectTurnSpeech(messages, null)` looks only after the last user row, so a message just sent, with
 * no reply yet, makes it return null and the previous turn's unread tail would go quiet. This walks
 * newest to oldest instead. Whether that text was already heard is the ledger's business: selecting a
 * fully read turn again speaks nothing.
 *
 * @param lastSpokenId when supplied, collect after that row instead.
 */
export function selectTurnToSpeak(messages: ChatMessage[], lastSpokenId: string | null = null): TurnSpeech | null {
  if (lastSpokenId) {
    return collectTurnSpeech(messages, lastSpokenId)
  }

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role !== 'user') {
      continue
    }

    // Anchoring on the user row returns exactly THAT row's turn (the window is
    // [row + 1, the next user row)), which is what makes a newest-first walk correct.
    const turn = collectTurnSpeech(messages, messages[index].id)

    if (turn) {
      return turn
    }
  }

  return null
}
