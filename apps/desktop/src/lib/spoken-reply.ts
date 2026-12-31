/**
 * Spoken-reply identity for Desktop auto-speak / Read Aloud.
 *
 * The live assistant row id (`assistant-stream-*`, `inflight-assistant-*`) is
 * not stable: hydrate rewrites that row under its durable backend id. Keying
 * "already spoken" on id alone then re-reads the same turn at the playback-idle
 * edge. A content fingerprint would swallow a later distinct turn that happens
 * to say the same thing ("Done.").
 *
 * Compaction can replace every physical row and shift both ordinals. A
 * retained reply keeps its message UID. A live reply has none until its first
 * history refresh: the stored row its completion named, else the user turn that
 * owns it, carries it there.
 */

import type { ChatMessagePart } from './chat-messages/types'

export interface SpokenReplyAnchor {
  id: string
  ordinal: number
  messageUid?: string
  /** The stored row of the reply's last text. */
  rowId?: number
  /** The last text that was spoken. A refresh can fold a later answer into the same bubble. */
  segmentText?: string
  /** User-turn index at mark time. Absent on anchors built before turn identity. */
  turnIndex?: number
}

export interface SpokenReplyMessage {
  hidden?: boolean
  id: string
  role: string
  pending?: boolean
  parts?: readonly ChatMessagePart[]
  /** Durable backend `messages.id` once the row is persisted (bound by the
   *  submit receipt's `user_row_id`, and by hydration). This is the ONE form of
   *  a user turn's identity that does not move when hydration rewrites the row's
   *  optimistic id. */
  rowId?: number
  /** The owning user row's logical uid (submit receipt and hydration). Compaction gives the row a
   *  new `rowId` but keeps this, so it outranks `rowId` as a turn's identity when known. */
  messageUid?: string
}

const NO_SESSION = '\0'

const lastSpokenBySession = new Map<string, SpokenReplyAnchor>()

export function isLiveTailReplyId(id: string): boolean {
  return id.startsWith('assistant-stream-') || id.startsWith('inflight-assistant-')
}

/** True for the optimistic, pre-persist user-row id the composer mints
 *  (`user-<ms>-<rand>` — submit.ts / session-tile-actions.ts). Hydration rewrites
 *  it to the durable `<sec>.<frac>-<idx>-user` form, so the live form is a MOVING
 *  component and must never key a claim. */
export function isTransientUserMessageId(id: string): boolean {
  return id.startsWith('user-')
}

function sessionKey(sessionId: string | null | undefined): string {
  return sessionId ?? NO_SESSION
}

/** The stored identity of a row's last text: a tool bubble keeps the first row's UID, even when it
 *  now includes a final answer. */
export function spokenUid(message: Pick<SpokenReplyMessage, 'messageUid' | 'parts'> | undefined): string | undefined {
  return message?.parts?.findLast(part => part.type === 'text')?.sourceMessageUid ?? message?.messageUid
}

const textOf = (part: ChatMessagePart | undefined): string | undefined =>
  part?.type === 'text' && typeof part.text === 'string' ? part.text.trim() : undefined

// A hidden user row (e.g. a widget intent) still starts a turn. Hidden assistant
// rows don't count towards the visible reply ordinal.
function replyAnchor(messages: readonly SpokenReplyMessage[], id: string): SpokenReplyAnchor | null {
  let ordinal = -1
  let turnIndex = -1

  for (const message of messages) {
    if (message.role === 'user') {
      turnIndex += 1
    }

    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    ordinal += 1

    if (message.id === id) {
      const lastText = message.parts?.findLast(part => part.type === 'text')

      return {
        id,
        ordinal,
        turnIndex,
        messageUid: spokenUid(message),
        rowId: lastText?.sourceRowId,
        segmentText: textOf(lastText)
      }
    }
  }

  return null
}

export function assistantReplyOrdinal(messages: readonly SpokenReplyMessage[], id: string): number {
  return replyAnchor(messages, id)?.ordinal ?? -1
}

export function assistantTurnIndex(messages: readonly SpokenReplyMessage[], id: string): number {
  return replyAnchor(messages, id)?.turnIndex ?? -1
}

/** The user row that owns `id` (the last user row before it), or null when no
 *  user row precedes it. Hidden user rows count — a widget intent is a real turn
 *  boundary. */
export function owningUserTurn(
  messages: readonly SpokenReplyMessage[],
  id: string
): SpokenReplyMessage | null {
  let owner: SpokenReplyMessage | null = null

  for (const message of messages) {
    if (message.role === 'user') {
      owner = message
    }

    if (message.id === id) {
      return message.role === 'assistant' ? owner : null
    }
  }

  return null
}

/** The ONE canonical identity a user turn's intent key may be minted from: its
 *  persisted backend row id. Both id forms of one turn resolve to the same row
 *  id, so the key no longer depends on whether hydration has rewritten the id
 *  yet. Null while the row still wears only the transient optimistic form — the
 *  caller must DEFER, never key on the live form. */
export function canonicalUserMessageRef(message: SpokenReplyMessage): string | null {
  if (typeof message.rowId === 'number' && Number.isSafeInteger(message.rowId) && message.rowId > 0) {
    return `#${message.rowId}`
  }

  return isTransientUserMessageId(message.id) ? null : message.id
}

/** Stable across a live-id rewrite, and the same in every window: only the sender knows its own
 *  submission, and an older gateway never echoes it. Session-scoped so two chats' first turns do
 *  not share a speech claim. */
export function assistantTurnKey(
  sessionId: string | null | undefined,
  messages: readonly SpokenReplyMessage[],
  id: string
): string {
  return `${sessionId ?? ''}:${assistantTurnIndex(messages, id)}`
}

// FNV-1a: a short, deterministic text fingerprint every window computes alike.
function textHash(text: string): string {
  let hash = 0x811c9dc5

  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }

  return (hash >>> 0).toString(36)
}

/** One spoken message of a turn. A turn with tool calls speaks several bubbles
 *  under one user turn (progress updates, then the final reply), so the turn
 *  key alone would let the first bubble's claim swallow the rest. Pass the
 *  bubble's last text part: a live-id rewrite and a hydration fold both keep
 *  it, so the key survives either. */
export function spokenSegmentKey(turnKey: string, text: string): string {
  return `${turnKey}:${textHash(text)}`
}

function sameReply(spoken: SpokenReplyAnchor, next: SpokenReplyAnchor): boolean {
  // A different durable reply can occupy the same slot, even within one tool turn.
  if (spoken.messageUid) {
    return spoken.messageUid === next.messageUid
  }

  if (!isLiveTailReplyId(spoken.id)) {
    return false
  }

  if (spoken.rowId !== undefined && spoken.rowId === next.rowId) {
    return true
  }

  return spoken.turnIndex !== undefined && spoken.turnIndex >= 0
    ? spoken.turnIndex === next.turnIndex
    : spoken.ordinal === next.ordinal
}

/** Rebind a vanished row to the retained reply after hydration or compaction. */
export function absorbSpokenReplyRewrite(
  spoken: SpokenReplyAnchor | null,
  messages: readonly SpokenReplyMessage[]
): SpokenReplyAnchor | null {
  if (!spoken || messages.some(m => m.id === spoken.id && m.role === 'assistant' && !m.hidden)) {
    return spoken
  }

  const last = messages.findLast(m => m.role === 'assistant' && !m.hidden)
  const next = last && replyAnchor(messages, last.id)

  if (!next || !sameReply(spoken, next)) {
    return spoken
  }

  // What was spoken stays what was spoken, even when the row now holds more. A legacy ordinal-only
  // anchor has no known owning user turn.
  return {
    ...next,
    segmentText: spoken.segmentText,
    ...(spoken.turnIndex === undefined && { turnIndex: undefined })
  }
}

/** The parts of `reply` still to be spoken. A tool turn's progress text is spoken as its own bubble;
 *  a refresh then folds it and the final answer into one, and only the answer is new. */
export function unspokenParts(
  spoken: SpokenReplyAnchor | null,
  reply: { id: string; parts: ChatMessagePart[] }
): ChatMessagePart[] {
  if (spoken?.id !== reply.id) {
    return reply.parts
  }

  const at = spoken.segmentText ? reply.parts.findLastIndex(part => textOf(part) === spoken.segmentText) : -1
  const rest = reply.parts.slice(at + 1)

  // Only an answer written after a further tool call: the spoken text itself may be split up.
  return at >= 0 && rest.some(part => part.type === 'tool-call') ? rest : []
}

export function spokenReplyOf(sessionId: string | null | undefined): SpokenReplyAnchor | null {
  return lastSpokenBySession.get(sessionKey(sessionId)) ?? null
}

function markSpokenReply(sessionId: string | null | undefined, anchor: SpokenReplyAnchor): void {
  lastSpokenBySession.set(sessionKey(sessionId), anchor)
}

export function markAssistantIdSpoken(
  sessionId: string | null | undefined,
  messages: readonly SpokenReplyMessage[],
  id: string
): void {
  const anchor = replyAnchor(messages, id)

  if (anchor) {
    markSpokenReply(sessionId, anchor)
  }
}

/**
 * Carry the spoken anchor when a chat gets a real session id (null → created)
 * mid voice-conversation. Do not copy across two real sessions — that would
 * leak "already spoken" into a different transcript. The null-session entry is
 * moved, not copied: left behind, it would mark the NEXT new chat's first reply
 * as already spoken.
 */
export function adoptSpokenReplySession(
  fromSessionId: string | null | undefined,
  toSessionId: string | null | undefined
): void {
  const fromKey = sessionKey(fromSessionId)
  const toKey = sessionKey(toSessionId)

  if (fromKey !== NO_SESSION || toKey === NO_SESSION) {
    return
  }

  const from = lastSpokenBySession.get(fromKey)

  if (!from) {
    return
  }

  // Dropped even when not adopted below: the anchor belongs to this chat.
  lastSpokenBySession.delete(fromKey)

  if (!lastSpokenBySession.has(toKey)) {
    lastSpokenBySession.set(toKey, from)
  }
}

/** Current spoken anchor, migrated in place when the row was rewritten. */
export function resolveSpokenReply(
  sessionId: string | null | undefined,
  messages: readonly SpokenReplyMessage[]
): SpokenReplyAnchor | null {
  const current = spokenReplyOf(sessionId)
  const next = absorbSpokenReplyRewrite(current, messages)

  if (next && next.id !== current?.id) {
    markSpokenReply(sessionId, next)
  }

  return next
}

export function clearSpokenRepliesForTests(): void {
  lastSpokenBySession.clear()
}

/** A play that never started must not consume the turn. Only clears the anchor
 *  still pointing at the turn we marked — a newer turn's mark stays. */
export function releaseUnplayedSpokenReply(
  sessionId: string | null | undefined,
  marked: SpokenReplyAnchor | null
): void {
  if (!marked) {
    return
  }

  const current = spokenReplyOf(sessionId)

  if (!current) {
    return
  }

  if (current.id === marked.id || sameReply(marked, current)) {
    lastSpokenBySession.delete(sessionKey(sessionId))
  }
}
