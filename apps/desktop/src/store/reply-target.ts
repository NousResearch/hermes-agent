import { atom } from 'nanostores'

/** A message the composer is currently replying to. Held per chat scope: a
 *  pending reply is presentation state for ONE composer, never a global. */
export interface ReplyTarget {
  /** The replied-to message's renderer id (fallback when no durable row is known). */
  messageId: string
  author: 'assistant' | 'user'
  /** One clean line, captured when Reply was chosen (selection or message text). */
  excerpt: string
  /** Durable `messages.id`, the identity that survives reload/compaction. */
  rowId?: number
}

/** The wire/display shape stored in `display_metadata.reply_to`. */
export interface ReplyToMetadata {
  author: 'assistant' | 'user'
  excerpt: string
  message_id?: string
  row_id?: number
}

const EXCERPT_LIMIT = 240

/** One-line quote for the bar, bubble header and model note. */
export function replyExcerpt(text: string): string {
  const line = text.replace(/\s+/g, ' ').trim()

  return line.length > EXCERPT_LIMIT ? `${line.slice(0, EXCERPT_LIMIT - 1)}…` : line
}

/** The submitted `reply_to` param: optional to every backend that predates it. */
export function replyToWire(target: ReplyTarget): ReplyToMetadata {
  return {
    author: target.author,
    excerpt: target.excerpt,
    message_id: target.messageId,
    ...(target.rowId !== undefined ? { row_id: target.rowId } : {})
  }
}

/** Parse a stored `display_metadata.reply_to`; malformed/older shapes are ignored. */
export function parseReplyTo(raw: unknown): ReplyTarget | undefined {
  if (!raw || typeof raw !== 'object') {
    return undefined
  }

  const value = raw as Record<string, unknown>
  const author = value.author === 'assistant' || value.author === 'user' ? value.author : null
  const excerpt = typeof value.excerpt === 'string' ? value.excerpt.trim() : ''

  if (!author || !excerpt) {
    return undefined
  }

  const messageId = typeof value.message_id === 'string' && value.message_id ? value.message_id : ''
  const rowId = typeof value.row_id === 'number' && Number.isInteger(value.row_id) ? value.row_id : undefined
  const id = messageId || (rowId !== undefined ? `history-synthetic-reply-row-${rowId}` : '')

  if (!id) {
    return undefined
  }

  return { author, excerpt, messageId: id, ...(rowId !== undefined ? { rowId } : {}) }
}

/** Pending reply per composer scope key (the durable chat key ChatView hands the
 *  composer). In memory on purpose: an unsent quote is window presentation. */
export const $replyTargets = atom<Record<string, ReplyTarget>>({})

export function replyTargetFor(sessionKey: null | string | undefined): ReplyTarget | undefined {
  return sessionKey ? $replyTargets.get()[sessionKey] : undefined
}

export function setReplyTarget(sessionKey: null | string | undefined, target: ReplyTarget): void {
  if (!sessionKey) {
    return
  }

  $replyTargets.set({ ...$replyTargets.get(), [sessionKey]: target })
}

export function clearReplyTarget(sessionKey: null | string | undefined): void {
  if (!sessionKey || !(sessionKey in $replyTargets.get())) {
    return
  }

  const next = { ...$replyTargets.get() }

  delete next[sessionKey]
  $replyTargets.set(next)
}

/** Move a pending reply from one stash key to another when a composer's scope
 *  key rotates (live runtime id → durable stored id). Only a real key change
 *  moves anything; an existing destination quote wins, and the source entry is
 *  always removed. */
export function migrateReplyTarget(fromKey: null | string | undefined, toKey: null | string | undefined): boolean {
  if (!fromKey || !toKey || fromKey === toKey) {
    return false
  }

  const targets = $replyTargets.get()
  const target = targets[fromKey]

  if (!target) {
    return false
  }

  const next = { ...targets }

  delete next[fromKey]

  if (!(toKey in next)) {
    next[toKey] = target
  }

  $replyTargets.set(next)

  return true
}
