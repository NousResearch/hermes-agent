import { getSessionMessages, LATEST_SESSION_MESSAGES_LIMIT } from '@/hermes'
import { storedSubmissionIds } from '@/lib/chat-messages'
import { $sessions, resolveComposerSessionKey } from '@/store/session'
import { knownOwnerForSession } from '@/store/session-states'

import { ownerRestScope } from './stored-history'

/**
 * Images steered into a running turn, until that turn shows whether it took them.
 *
 * An accepted steer waits for the turn's next step. A Stop before then drops it unread, and the bubble was
 * its only copy. The stored row names the steer (`display_metadata.submission_id`), so once the stopped turn
 * has settled, a steer without a row goes back to its composer queue, paused like any message a Stop held.
 */
interface ImageSteer {
  bubbleId: string
  /** Put the message back in the queue at this key, held for the user. */
  onUnread: (queueKey: string) => void
  runtimeId: string
  storedSessionId: null | string
  submissionId: string | undefined
}

let waiting: ImageSteer[] = []

export const noteImageSteer = (steer: ImageSteer) => void waiting.push(steer)

const OLDER_PAGE_CAP = 25

/** The sends stored since the newest turn began, that turn's own prompt included. */
async function sendsOfNewestTurn(storedSessionId: string): Promise<Set<string>> {
  const scope = ownerRestScope(knownOwnerForSession(storedSessionId))
  const sends = new Set<string>()
  let beforeCursor: string | undefined

  for (let pages = 0; pages < OLDER_PAGE_CAP; pages += 1) {
    const { messages = [], pagination } = await getSessionMessages(storedSessionId, scope, {
      // A long turn can summarize away a steer it has read; only the display history still has that row.
      includeCompacted: true,
      limit: LATEST_SESSION_MESSAGES_LIMIT,
      order: 'latest',
      ...(beforeCursor ? { beforeCursor } : {})
    })

    const prompts = messages.filter(row => row.role === 'user')
    prompts.flatMap(row => storedSubmissionIds(row.display_metadata)).forEach(id => sends.add(id))

    if (prompts.some(row => !row.display_kind) || !pagination?.has_more || !pagination.next_cursor) {
      break
    }

    beforeCursor = pagination.next_cursor
  }

  return sends
}

/** A turn of the chat settled. `dropBubble` removes a bubble whose message went back to the queue. */
export async function settleImageSteers(
  turn: { runtimeId: string; stopped: boolean; storedSessionId: null | string },
  dropBubble: (bubbleId: string) => void
): Promise<void> {
  const { runtimeId, stopped, storedSessionId } = turn

  const mine = waiting.filter(
    steer => steer.runtimeId === runtimeId || (storedSessionId !== null && steer.storedSessionId === storedSessionId)
  )

  if (!mine.length) {
    return
  }

  waiting = waiting.filter(steer => !mine.includes(steer))

  // Unreadable history: hand it back rather than lose it. The queue holds it, so nothing is sent twice unasked.
  const stored = storedSessionId ? await sendsOfNewestTurn(storedSessionId).catch(() => new Set<string>()) : new Set()
  const unread = mine.filter(steer => !steer.submissionId || !stored.has(steer.submissionId))

  if (!stopped) {
    // The turn ended first and hands the steer on as its next prompt: that turn's end answers for it.
    waiting.push(...unread.filter(steer => steer.submissionId))

    return
  }

  for (const steer of unread) {
    steer.onUnread(resolveComposerSessionKey(storedSessionId, $sessions.get()) ?? storedSessionId ?? runtimeId)
    dropBubble(steer.bubbleId)
  }
}
