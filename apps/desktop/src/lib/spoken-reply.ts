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
 * retained reply keeps its message UID. Until a live reply gets a UID, the
 * prompt's submission id identifies its turn across a history refresh.
 */

import type { ChatMessagePart } from './chat-messages/types'

export interface SpokenReplyAnchor {
  id: string
  ordinal: number
  messageUid?: string
  submissionId?: string
  /** User-turn index at mark time. Absent on anchors built before turn identity. */
  turnIndex?: number
}

export interface SpokenReplyMessage {
  hidden?: boolean
  id: string
  role: string
  parts?: readonly ChatMessagePart[]
  messageUid?: string
  submissionId?: string
}

const NO_SESSION = '\0'

const lastSpokenBySession = new Map<string, SpokenReplyAnchor>()

export function isLiveTailReplyId(id: string): boolean {
  return id.startsWith('assistant-stream-') || id.startsWith('inflight-assistant-')
}

function sessionKey(sessionId: string | null | undefined): string {
  return sessionId ?? NO_SESSION
}

// A hidden user row (e.g. a widget intent) still starts a turn. Hidden assistant
// rows don't count towards the visible reply ordinal.
function replyAnchor(messages: readonly SpokenReplyMessage[], id: string): SpokenReplyAnchor | null {
  let ordinal = -1
  let turnIndex = -1
  let submissionId: string | undefined

  for (const message of messages) {
    if (message.role === 'user') {
      turnIndex += 1
      submissionId = message.submissionId
    }

    if (message.role !== 'assistant' || message.hidden) {
      continue
    }

    ordinal += 1

    if (message.id === id) {
      // A tool bubble keeps the first row's UID, even when it now includes a final answer.
      const lastText = message.parts?.findLast(part => part.type === 'text')
      const messageUid = lastText?.sourceMessageUid ?? message.messageUid

      return { id, ordinal, turnIndex, messageUid, submissionId }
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

/** A retained prompt can move, and a later prompt can reuse its old index while
 *  the cross-window claim still holds. Older transcripts have only the index. */
export function assistantTurnKey(
  sessionId: string | null | undefined,
  messages: readonly SpokenReplyMessage[],
  id: string
): string {
  const anchor = replyAnchor(messages, id)
  const turn = anchor?.submissionId ? `send:${anchor.submissionId}` : (anchor?.turnIndex ?? -1)

  return `${sessionId ?? ''}:${turn}`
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

  if (spoken.submissionId && next.submissionId) {
    return spoken.submissionId === next.submissionId
  }

  // Fall back to the pre-UID live-tail rules for older gateways.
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

  // A legacy ordinal-only anchor has no known owning user turn.
  return spoken.turnIndex === undefined ? { ...next, turnIndex: undefined } : next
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
