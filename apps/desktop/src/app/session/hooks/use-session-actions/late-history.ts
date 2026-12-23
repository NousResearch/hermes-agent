/**
 * A resume that answered while the chat's history read is still out.
 *
 * On a saturated host `session.resume` answers in seconds while a long chat's
 * history page can outlast its 30 s timeout, attempt after attempt. A chat
 * whose rows are already on screen does not need that page to be live again:
 * it binds with those rows, as the warm reconnect path does, and the page is
 * merged by that same path once a read lands. A chat with nothing painted
 * still waits for its history.
 */

import { type ChatMessage } from '@/lib/chat-messages'
import type { OwnerPendingTurns } from '@/lib/inflight-turn-journal'
import type { SessionMessagesResponse, SessionResumeResult } from '@/types/hermes'

import { resumeRetryDelayMs } from './resume-latches'
import { appendLiveSessionProjection, removeRepresentedLocalLiveProjection } from './utils'

/** How long an answered resume waits for its page, so a healthy host still binds and paints once. */
export const LATE_HISTORY_GRACE_MS = 2_000

type HistoryRead = Promise<SessionMessagesResponse | null>

const delay = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

/** The page to bind with, or `late` when a painted chat should bind without one. An unanswered or refused
 *  resume never makes the page late: there is nothing to bind yet. */
export async function historyBeforeBind(
  history: HistoryRead | null,
  resume: Promise<unknown>,
  painted: boolean
): Promise<{ late: boolean; page: SessionMessagesResponse | null }> {
  const landed = (history ?? Promise.resolve(null)).then(
    page => ({ late: painted && history !== null && page === null, page }),
    () => ({ late: painted, page: null })
  )

  if (!painted) {
    return landed
  }

  const overdue = resume.then(
    () => delay(LATE_HISTORY_GRACE_MS).then(() => ({ late: true, page: null })),
    () => landed
  )

  return Promise.race([landed, overdue])
}

/** With no page read, a finished turn's reply may be missing: its journal still stands in for it. */
export const ownerWithoutHistory = (owner: OwnerPendingTurns | undefined, late: boolean) =>
  late && owner ? { ...owner, replyUnread: true } : owner

/** The painted rows plus the running turn the resume reported, each drawn once. */
export function paintedWithLiveTurn(painted: ChatMessage[], resumed: SessionResumeResult): ChatMessage[] {
  return appendLiveSessionProjection(removeRepresentedLocalLiveProjection(painted, resumed), resumed)
}

/** For a chat bound without its history: once the resume's own read settles, read the page again and hand it to `apply`, backing off between failures
 *  until one lands or the chat is no longer the one that was bound. The first read may have started before the
 *  resume bound the chat, so a reply finished in between can be missing from it; it is never applied. */
export async function applyHistoryWhenItLands(
  late: boolean,
  first: HistoryRead | null,
  read: () => Promise<SessionMessagesResponse>,
  isCurrent: () => boolean,
  apply: (page: SessionMessagesResponse) => void
): Promise<void> {
  if (!late) {
    return
  }

  await first?.catch(() => null)

  for (let attempt = 0; isCurrent(); attempt += 1) {
    const page = await read().catch(() => null)

    if (page) {
      if (isCurrent()) {
        apply(page)
      }

      return
    }

    await delay(resumeRetryDelayMs(attempt))
  }
}
