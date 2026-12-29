import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

import { persistString } from '@/lib/storage'

import type { ReplyTarget } from './reply-target'

/** A passage selected in the transcript, resolved to its message and its chat. */
export interface ReplySelection {
  /** Focus-bus key of the composer under this transcript; absent for the main one. */
  composerTarget?: string
  /** The selected text, line breaks kept. */
  quote: string
  /** Where it sits in the transcript: anchors the comment box and its highlight. Dead once the message re-renders. */
  range?: Range
  reply: ReplyTarget
  sessionKey: string
}

export interface ReplyComment extends ReplySelection {
  /** May be empty: a quote alone is a valid comment. */
  comment: string
  id: string
}

const QUOTE_LIMIT = 4000

// One key per chat, as for a draft's retry identity: a window writes only the chat it changed, so it
// never drops what another window saved for a different one.
const STORAGE_PREFIX = 'hermes:reply-comments:v1:'

/** Saved comments per composer scope key, in the order they were added. Kept across a restart like the
 *  draft they will be sent with, minus each passage's place on screen. */
export const $replyComments = atom<Record<string, ReplyComment[]>>(readStoredComments())

/** The one open comment box. An id already in the list means that comment is being edited. */
export const $replyCommentBox = atom<null | ReplyComment>(null)

const NONE: ReplyComment[] = []

export function replyCommentsFor(sessionKey: null | string | undefined): ReplyComment[] {
  return (sessionKey && $replyComments.get()[sessionKey]) || NONE
}

/** Chats holding saved comments, for the sweep that forgets deleted sessions. */
export const replyCommentScopes = (): string[] => Object.keys($replyComments.get())

function parseComments(sessionKey: string, raw: null | string): ReplyComment[] {
  try {
    const stored: unknown = JSON.parse(raw ?? '[]')

    return (Array.isArray(stored) ? (stored as Partial<ReplyComment>[]) : []).flatMap(entry =>
      typeof entry?.id === 'string' &&
      typeof entry.quote === 'string' &&
      typeof entry.comment === 'string' &&
      typeof entry.reply?.excerpt === 'string'
        ? [{ ...entry, sessionKey } as ReplyComment]
        : []
    )
  } catch {
    return []
  }
}

function readStoredComments(): Record<string, ReplyComment[]> {
  try {
    const { localStorage } = window

    return Object.fromEntries(
      Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index) ?? '')
        .filter(key => key.startsWith(STORAGE_PREFIX))
        .map(key => key.slice(STORAGE_PREFIX.length))
        .map(scope => [scope, parseComments(scope, localStorage.getItem(STORAGE_PREFIX + scope))] as const)
        .filter(([, comments]) => comments.length)
    )
  } catch {
    // No storage here: comments last as long as the window.
    return {}
  }
}

function showComments(sessionKey: string, comments: ReplyComment[]): void {
  const { [sessionKey]: _previous, ...rest } = $replyComments.get()

  $replyComments.set(comments.length ? { ...rest, [sessionKey]: comments } : rest)
}

function setComments(sessionKey: string, comments: ReplyComment[]): void {
  showComments(sessionKey, comments)
  persistString(
    STORAGE_PREFIX + sessionKey,
    comments.length ? JSON.stringify(comments.map(({ range: _place, ...entry }) => entry)) : null
  )
}

if (typeof window !== 'undefined') {
  // Another window of the app saved, removed or sent comments in this chat.
  window.addEventListener('storage', event => {
    if (event.key?.startsWith(STORAGE_PREFIX)) {
      const sessionKey = event.key.slice(STORAGE_PREFIX.length)

      showComments(sessionKey, parseComments(sessionKey, event.newValue))
    }
  })

  // Words still in the open box when the window goes are saved with the rest.
  window.addEventListener('pagehide', () => {
    if ($replyCommentBox.get()?.comment.trim()) {
      saveReplyComment()
    }
  })
}

export function clipReplyQuote(text: string): string {
  const quote = text.replace(/\r\n?/g, '\n').replace(/^\s*\n|\s+$/g, '')
  const points = Array.from(quote)

  return points.length > QUOTE_LIMIT ? `${points.slice(0, QUOTE_LIMIT - 1).join('')}…` : quote
}

/** Open the box on a new passage. Words typed in a box that is still open are saved, never dropped. */
export function openReplyComment(selection: ReplySelection): void {
  if ($replyCommentBox.get()?.comment.trim()) {
    saveReplyComment()
  }

  $replyCommentBox.set({ ...selection, comment: '', id: randomUuid() })
}

export function editReplyComment(comment: ReplyComment): void {
  if ($replyCommentBox.get()?.comment.trim()) {
    saveReplyComment()
  }

  $replyCommentBox.set(comment)
}

export function setReplyCommentText(comment: string): void {
  const box = $replyCommentBox.get()

  if (box) {
    $replyCommentBox.set({ ...box, comment })
  }
}

export function closeReplyComment(): void {
  $replyCommentBox.set(null)
}

/** Put the open box's comment in the list (or back in its place there) and close the box. */
export function saveReplyComment(): void {
  const box = $replyCommentBox.get()

  if (!box) {
    return
  }

  const saved = { ...box, comment: box.comment.trim() }
  const comments = replyCommentsFor(box.sessionKey)
  const known = comments.some(entry => entry.id === saved.id)

  setComments(box.sessionKey, known ? comments.map(entry => (entry.id === saved.id ? saved : entry)) : [...comments, saved])
  closeReplyComment()
}

export function removeReplyComment(sessionKey: string, id: string): void {
  setComments(
    sessionKey,
    replyCommentsFor(sessionKey).filter(entry => entry.id !== id)
  )

  if ($replyCommentBox.get()?.id === id) {
    closeReplyComment()
  }
}

export function clearReplyComments(sessionKey: string): void {
  setComments(sessionKey, [])
}

/** Follow a composer whose scope key rotates (live runtime id → durable stored id). */
export function migrateReplyComments(fromKey: null | string | undefined, toKey: null | string | undefined): void {
  if (!fromKey || !toKey || fromKey === toKey) {
    return
  }

  const moved = replyCommentsFor(fromKey).map(entry => ({ ...entry, sessionKey: toKey }))
  const box = $replyCommentBox.get()

  if (moved.length) {
    setComments(fromKey, [])
    setComments(toKey, [...replyCommentsFor(toKey), ...moved])
  }

  if (box?.sessionKey === fromKey) {
    $replyCommentBox.set({ ...box, sessionKey: toKey })
  }
}

/** The backend's `inert_references()` rule (agent/context_references.py): a quoted `@file:` or `@url:` is
 *  something Hermes wrote, not a file to attach, so its `@` turns fullwidth and nothing expands. */
const REFERENCE_START_RE = /(?<![\w/])@(?=(?:diff|staged)(?![\w-])|[A-Za-z][\w-]*:(?=\S|$))/g

const quoteBlock = (quote: string): string =>
  quote
    .replace(REFERENCE_START_RE, '\uff20')
    .split('\n')
    .map(line => `> ${line}`.trimEnd())
    .join('\n')

/** The message comments go out as. One short comment is an ordinary quote reply, with its jump-back
 *  header. Several become Markdown, each quote followed by its comment, so every backend can read them;
 *  the composer's own words come first, where they cannot be taken for the last quote's comment. */
export function replyCommentsMessage(
  comments: ReplyComment[],
  draft: string,
  headerFree: boolean
): { replyTo?: ReplyTarget; text: string } {
  const [only] = comments
  const words = draft.trim()

  // The header holds one short line, so a long or multi-line quote goes as Markdown too.
  if (headerFree && comments.length === 1 && only?.comment && only.quote.trim() === only.reply.excerpt) {
    return { replyTo: only.reply, text: [only.comment, words].filter(Boolean).join('\n\n') }
  }

  const blocks = comments.flatMap(entry => [quoteBlock(entry.quote), entry.comment])

  return { text: [words, ...blocks].filter(Boolean).join('\n\n') }
}
