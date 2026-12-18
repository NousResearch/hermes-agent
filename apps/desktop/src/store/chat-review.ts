import { map } from 'nanostores'

/** How a `/refine` of one chat ended, as the backend reports it on `review.summary.refine`. */
export type RefineOutcome = 'failed' | 'saved' | 'staged' | 'stopped' | 'unchanged'

/** A "Review this chat" run, keyed by the chat's runtime session id. `pending` until the
 *  backend's report arrives; `not_started` when the backend refused to start one. */
export interface ChatReview {
  error?: null | string
  messages?: number
  /** The backend's reply when the review did not start ("Nothing to refine yet …"). */
  note?: string
  saved?: number
  staged?: number
  state: 'not_started' | 'pending' | RefineOutcome
  title: string
}

const OUTCOMES = new Set<string>(['failed', 'saved', 'staged', 'stopped', 'unchanged'])

export const $chatReviews = map<Record<string, ChatReview>>({})

export function markChatReviewPending(sessionId: string, title: string): void {
  $chatReviews.setKey(sessionId, { state: 'pending', title })
}

export function markChatReviewNotStarted(sessionId: string, note: string): void {
  const current = $chatReviews.get()[sessionId]

  $chatReviews.setKey(sessionId, { note, state: 'not_started', title: current?.title ?? '' })
}

const count = (value: unknown) => (typeof value === 'number' && Number.isFinite(value) ? value : 0)

/** Record a live `review.summary` frame's `refine` outcome for its chat. Frames without one (the
 *  automatic post-turn review) and replays leave the chat's review untouched. */
export function recordRefineOutcome(sessionId: null | string | undefined, payload: unknown, replayed?: boolean): void {
  const refine = payload && typeof payload === 'object' ? (payload as { refine?: unknown }).refine : undefined

  if (!sessionId || replayed || !refine || typeof refine !== 'object') {
    return
  }

  const row = refine as Record<string, unknown>
  const outcome = String(row.outcome ?? '')

  if (!OUTCOMES.has(outcome)) {
    return
  }

  const current = $chatReviews.get()[sessionId]

  $chatReviews.setKey(sessionId, {
    error: typeof row.error === 'string' ? row.error : null,
    messages: count(row.messages),
    saved: count(row.saved),
    staged: count(row.staged),
    state: outcome as RefineOutcome,
    title: current?.title ?? ''
  })
}

export function resetChatReviewsForTests(): void {
  $chatReviews.set({})
}
