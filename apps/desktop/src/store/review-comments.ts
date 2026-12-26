import { atom } from 'nanostores'

import { anchorFor, reanchor, type ReviewAnchor, type ReviewSide, selectionDiffRows } from '@/lib/review-comment-anchors'

// Review-pane line comments: the notes, the open draft, the prompt they are
// sent as, and their re-check against a re-read diff. The review store
// (review.ts) loads diffs and passes them in; nothing here reads git.

// Line comments on the selected file's diff. Anchored to a file + line
// number (new-file side when the row survives, old-file side for removals)
// plus the diff revision (git blob pair) and the surrounding rows it was
// written against, with the row's text kept as a snippet. When the file's
// diff is re-read (the agent edited it, a refresh, before sending) each note
// is re-anchored to identical code or flagged `stale`; it is never moved onto
// a line that now says something else. Pane-session state only: comments are
// a review conversation sent to the agent, never posted anywhere.
export interface ReviewComment {
  /** Revision + context the note was written against; absent when the
   *  file's diff was not loaded (such a note cannot be re-checked). */
  anchor?: ReviewAnchor
  body: string
  /** Marked diff rows of a multi-line selection (shift-click). */
  diffRows?: string[]
  /** Last line of a multi-line selection, same side as `line`. */
  endLine?: number
  /** Kept back from the next send (stays in the list for a later one). */
  held?: boolean
  id: string
  kind: 'add' | 'context' | 'remove'
  line: number
  path: string
  side: ReviewSide
  snippet: string
  /** The code under the note changed after it was written. */
  stale?: boolean
}

export const $reviewComments = atom<ReviewComment[]>([])

let reviewCommentSeq = 0

export function addReviewComment(comment: Omit<ReviewComment, 'id'>): void {
  reviewCommentSeq += 1
  $reviewComments.set([...$reviewComments.get(), { ...comment, id: `rc-${reviewCommentSeq}` }])
  $reviewCommentDraft.set(null)
}

export function removeReviewComment(id: string): void {
  $reviewComments.set($reviewComments.get().filter(comment => comment.id !== id))
}

/** Keep a note out of the next send, or put it back in. */
export function toggleReviewCommentHeld(id: string): void {
  $reviewComments.set(
    $reviewComments.get().map(comment => (comment.id === id ? { ...comment, held: !comment.held } : comment))
  )
}

/** The notes the next send carries: every one not held back. */
export function reviewCommentBatch(): ReviewComment[] {
  return $reviewComments.get().filter(comment => !comment.held)
}

/** After a hand-off, drop exactly the notes that went out. Held notes stay
 *  (with the open draft) for a later send. */
export function removeSentReviewComments(ids: readonly string[]): void {
  const sent = new Set(ids)

  // The open editor is not one of the sent notes: an unfinished comment stays.
  $reviewComments.set($reviewComments.get().filter(comment => !sent.has(comment.id)))
}

// Notes and the open draft (its line AND its half-typed text) belong to one
// review owner (chat, agent, repo, checkout, scope). When the pane's owner
// changes, the queue on screen is put aside under its owner and the new
// owner's own queue (if any) comes back, so a Send or Edit never hands one
// chat's notes or words to another. `carry` keeps the queue on screen for
// the same conversation under its new identity (an unsaved chat's first save).

/** Which review a queue of notes belongs to. */
export interface ReviewCommentOwner {
  /** Composer target of the pane: 'main' or 'tile:<stored id>'. */
  target: string
  /** Stored id of the owning chat; '' while the main chat is an unsaved draft. */
  chatId: string
  /** The owning chat's agent (profile). */
  profile: string
  cwd: string
  /** Checked-out branch: a branch switch is a new review. */
  branch: string
  scope: string
}

/** Map key for an owner (parked queues, in-flight read checks). */
function ownerKey(owner: ReviewCommentOwner): string {
  return JSON.stringify([owner.target, owner.chatId, owner.profile, owner.cwd, owner.branch, owner.scope])
}

export function sameReviewCommentOwner(a: ReviewCommentOwner, b: ReviewCommentOwner): boolean {
  return ownerKey(a) === ownerKey(b)
}

interface ParkedReviewComments {
  comments: ReviewComment[]
  draft: null | ReviewCommentDraft
  text: string
}

const parkedReviewComments = new Map<string, ParkedReviewComments>()
let reviewCommentsOwner: null | ReviewCommentOwner = null
// Stored id announced for the unsaved main chat being saved
// (adoptDraftReviewComments); spent once that unsaved chat is left.
let adoptingChatId: null | string = null

/** The new chat `stored` is the unsaved main draft, now saved: its queue
 *  stays on screen when the pane's owner becomes that stored chat. */
export function adoptDraftReviewComments(stored: string): void {
  adoptingChatId = stored
}

// The unsaved main chat gained its announced stored id, nothing else about
// the review changed (the agent may be settled by the save itself).
function isFirstSave(prev: ReviewCommentOwner, next: ReviewCommentOwner): boolean {
  return (
    adoptingChatId !== null &&
    prev.target === 'main' &&
    next.target === 'main' &&
    prev.chatId === '' &&
    next.chatId === adoptingChatId &&
    prev.cwd === next.cwd &&
    prev.branch === next.branch &&
    prev.scope === next.scope
  )
}

export function bindReviewCommentsOwner(owner: ReviewCommentOwner): void {
  const prev = reviewCommentsOwner

  if (prev && sameReviewCommentOwner(prev, owner)) {
    return
  }

  const carry = prev !== null && isFirstSave(prev, owner)

  // The announcement is spent once the unsaved chat is left, saved or not.
  if (prev?.chatId === '' && owner.chatId !== '') {
    adoptingChatId = null
  }

  reviewCommentsOwner = owner

  // First owner seen: the notes on screen are its own.
  if (prev === null || carry) {
    return
  }

  const comments = $reviewComments.get()
  const draft = $reviewCommentDraft.get()
  const text = $reviewCommentDraftText.get()

  if (comments.length > 0 || draft) {
    parkedReviewComments.set(ownerKey(prev), { comments, draft, text })
  }

  const key = ownerKey(owner)
  const parked = parkedReviewComments.get(key)

  parkedReviewComments.delete(key)
  $reviewComments.set(parked?.comments ?? [])
  $reviewCommentDraft.set(parked?.draft ?? null)
  $reviewCommentDraftText.set(parked?.draft ? parked.text : '')
}

/** Drop every pending comment AND the open draft: both are anchored to the
 *  checkout they were written against. */
export function clearReviewComments(): void {
  if ($reviewComments.get().length > 0) {
    $reviewComments.set([])
  }

  $reviewCommentDraft.set(null)
}

const DIFF_MARKER: Record<ReviewComment['kind'], string> = { add: '+', context: ' ', remove: '-' }

function commentLocation(comment: ReviewComment): string {
  const range =
    comment.endLine && comment.endLine !== comment.line ? `${comment.line}-${comment.endLine}` : comment.line
  const what = comment.endLine && comment.endLine !== comment.line ? `${comment.side} lines` : `${comment.side} line`

  return `${comment.path}:${range} (${what}${comment.stale ? ', outdated: this code changed after the comment was written' : ''})`
}

/** The prompt handed to the agent: every comment with its file/line anchor
 *  and the diff row(s) it was left on. Outdated notes say so, quoting the
 *  code they were written against. */
export function formatReviewCommentsPrompt(comments: ReviewComment[]): string {
  const lines = comments.map(comment => {
    const diff = comment.diffRows?.length
      ? comment.diffRows.map(row => `\n    ${row}`).join('')
      : ` ${DIFF_MARKER[comment.kind]}${comment.snippet}`

    return `- ${commentLocation(comment)}\n  diff:${diff}\n  comment: ${comment.body}`
  })

  return [
    'Please address these review comments I left on the current diff:',
    '',
    ...lines,
    '',
    'Make the changes, then briefly summarize what you changed for each comment.'
  ].join('\n')
}

// The line a comment is being composed on (set by clicking a diff row in
// the review pane). Lives in the store so the diff panel and the comment
// list under it share one draft.
export type ReviewCommentDraft = Omit<ReviewComment, 'body' | 'id'>

export const $reviewCommentDraft = atom<null | ReviewCommentDraft>(null)

/** The open draft's half-typed text. Kept beside the draft (not in the
 *  editor) so it is parked and restored with the draft's owner. */
export const $reviewCommentDraftText = atom('')

// A cleared draft (sent, discarded, or the pane moved to another checkout)
// takes its half-typed text with it.
$reviewCommentDraft.listen(draft => {
  if (!draft && $reviewCommentDraftText.get()) {
    $reviewCommentDraftText.set('')
  }
})

/** Open the draft on a diff row (or, with `endLine`, a run of rows on one
 *  side). The anchor is taken from `diff`, the loaded diff of `draft.path`
 *  (null when it is not loaded: such a note cannot be re-checked). */
export function startReviewComment(draft: ReviewCommentDraft, diff: null | string): void {
  const endLine = draft.endLine ?? draft.line
  const anchor = draft.anchor ?? (diff ? anchorFor(diff, draft.side, draft.line, endLine) : null)
  const diffRows = diff && endLine > draft.line ? selectionDiffRows(diff, draft.side, draft.line, endLine) : undefined

  $reviewCommentDraft.set({
    ...draft,
    ...(anchor ? { anchor } : {}),
    ...(diffRows?.length ? { diffRows, endLine } : { diffRows: undefined, endLine: undefined })
  })
}

export function cancelReviewCommentDraft(): void {
  $reviewCommentDraft.set(null)
}

function reconcileComment<T extends ReviewCommentDraft>(comment: T, path: string, diff: string): T {
  if (comment.path !== path || !comment.anchor) {
    return comment
  }

  const next = reanchor(comment.anchor, diff)

  // Keep the ORIGINAL anchor on a stale note: if the agent puts the code
  // back, the note matches again.
  if (!next) {
    return comment.stale ? comment : { ...comment, stale: true }
  }

  if (next === comment.anchor && !comment.stale) {
    return comment
  }

  return {
    ...comment,
    anchor: next,
    endLine: comment.endLine == null ? undefined : next.endLine,
    line: next.line,
    stale: false
  }
}

/** Re-check every note (and the open draft) on `path` against its current
 *  diff (`''` = the file no longer differs: every note on it is stale). */
export function reconcileReviewComments(path: string, diff: string): void {
  const comments = $reviewComments.get()
  const next = comments.map(comment => reconcileComment(comment, path, diff))

  if (next.some((comment, i) => comment !== comments[i])) {
    $reviewComments.set(next)
  }

  const draft = $reviewCommentDraft.get()

  if (draft) {
    const reconciled = reconcileComment(draft, path, diff)

    if (reconciled !== draft) {
      $reviewCommentDraft.set(reconciled)
    }
  }
}

/** How the review store reads files for a re-check (`reviewCommentReader`). */
export interface ReviewCommentReader {
  /** Identity of the review on screen: chat, repo, checkout, diff scope. */
  owner: () => ReviewCommentOwner
  /** The current diff of `path` ('' = it no longer differs), null when unreadable. */
  read: (path: string) => Promise<null | string>
  /** Composer target of the chat the review belongs to. */
  target: string
}

/** Re-read the diff of every file that carries a note and re-check the
 *  notes against it, so a send never quotes a line the agent has since
 *  rewritten without saying so. A read that returns after the review moved
 *  to another chat, repo, checkout or scope is dropped. Returns the files
 *  that could not be re-read: their notes are unchecked, not current. */
export async function verifyReviewComments(reader: ReviewCommentReader): Promise<string[]> {
  const owner = reader.owner()
  const unreadable: string[] = []

  const paths = [
    ...new Set(
      $reviewComments
        .get()
        .filter(comment => comment.anchor)
        .map(comment => comment.path)
    )
  ]

  await Promise.all(
    paths.map(async path => {
      const diff = await reader.read(path)

      if (diff === null) {
        unreadable.push(path)
      } else if (sameReviewCommentOwner(reader.owner(), owner)) {
        reconcileReviewComments(path, diff)
      }
    })
  )

  return unreadable.sort()
}

export interface ReviewCommentHandoff {
  ids: string[]
  prompt: string
  target: string
}

/** The checked notes could not all be re-checked (a file's diff failed to
 *  read): nothing goes, every note stays queued for a retry. */
export interface ReviewCommentHandoffBlocked {
  unreadable: string[]
}

/** The checked notes, re-checked against their current diffs, as one prompt
 *  for the chat the review belongs to. The owner and the checked note ids
 *  are taken at the click: null when the review moved to another chat,
 *  repo, checkout or scope during the re-check, or when none of those notes
 *  is left, so a send never carries another review's notes or an empty
 *  wrapper. When a checked note's file could not be re-read, nothing goes
 *  (`unreadable`): its old snippet would otherwise be sent as current. */
export async function prepareReviewCommentHandoff(
  reader: ReviewCommentReader
): Promise<null | ReviewCommentHandoff | ReviewCommentHandoffBlocked> {
  const owner = reader.owner()
  const ids = new Set(reviewCommentBatch().map(comment => comment.id))

  if (ids.size === 0) {
    return null
  }

  const unreadable = await verifyReviewComments(reader)

  const batch = sameReviewCommentOwner(reader.owner(), owner) ? $reviewComments.get().filter(comment => ids.has(comment.id)) : []
  const blocked = unreadable.filter(path => batch.some(comment => comment.anchor && comment.path === path))

  if (blocked.length > 0) {
    return { unreadable: blocked }
  }

  return batch.length > 0
    ? { ids: batch.map(comment => comment.id), prompt: formatReviewCommentsPrompt(batch), target: reader.target }
    : null
}

/** Forget every parked queue and the current owner (test isolation). */
export function resetReviewCommentOwners(): void {
  parkedReviewComments.clear()
  reviewCommentsOwner = null
  adoptingChatId = null
}
