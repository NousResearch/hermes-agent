import { getSessionMessages } from '@/api/sessions'
import { storedSubmissionIds } from '@/lib/chat-messages/submission-ids'
import type { SessionMessage } from '@/types/hermes'

import { listedSubmissions } from './admitted-submissions'
import { isFreshDraftScope } from './composer'

// A window can close after the backend admitted a send but before the submit ack came back. Its
// outbox entry then outlives a send that DID land: re-offering it as the draft would show the words
// twice (in the chat and in the composer). The owner stamps the admission's `submission_id` on the
// user row the turn persists (gateway/session_display.py), so the stored transcript answers
// "did it land" for that exact send, never by matching text. A row the owner ran as a batch of
// waiting sends keeps the first one's id and lists all of them (`submission_ids`): membership counts. A send admitted but not run yet has no
// row: the owner's pending snapshot lists it by the same id instead.

const PAGE = 200
// Pages are read newest first until the send is found or the rows predate it. The margin absorbs
// clock skew between this machine and a remote backend; the page cap bounds a pathological transcript.
const SKEW_MS = 10 * 60_000
const MAX_PAGES = 20
// Opening the session resumes it, and the resume snapshot lists its pending admissions.
const SNAPSHOT_WAIT_MS = 5000

const predates = (message: SessionMessage, sentAt: number) =>
  typeof message.timestamp === 'number' && message.timestamp * 1000 < sentAt - SKEW_MS

/** The ones of `submissionIds` the owner holds for `scope`: listed pending (read first: an admission
 *  that leaves the pending set has persisted its row by then), or its user row stored. No snapshot, a
 *  failed read, a scope that is not a stored session yet, or an exhausted search leaves a send out: its
 *  entry is then re-offered as the draft, so an unknown outcome can show the words twice but never
 *  lose them. `sentAt` is when the oldest of them was sent. */
export async function landedSends(scope: string, submissionIds: string[], sentAt?: number): Promise<Set<string>> {
  const landed = new Set<string>()

  if (!submissionIds.length || !scope || isFreshDraftScope(scope)) {
    return landed
  }

  const pending = await listedSubmissions(scope, SNAPSHOT_WAIT_MS)
  const missing = new Set(submissionIds)

  const found = (id: string) => {
    if (missing.delete(id)) {
      landed.add(id)
    }
  }

  pending?.forEach(found)

  try {
    for (let page = 0; page < MAX_PAGES && missing.size; page += 1) {
      const { messages, pagination } = await getSessionMessages(
        scope,
        undefined,
        { includeCompacted: true, limit: PAGE, offset: page * PAGE, order: 'latest' },
        { passive: true }
      )

      for (const message of messages) {
        if (message.role === 'user') {
          storedSubmissionIds(message.display_metadata).forEach(found)
        }
      }

      const exhausted = !pagination || messages.length < PAGE

      if (exhausted || (sentAt !== undefined && messages.some(message => predates(message, sentAt)))) {
        break
      }
    }
  } catch {
    // Unread pages prove nothing: what was found so far still landed.
  }

  return landed
}

/** `landedSends` for one send. */
export async function sendLanded(scope: string, submissionId: string, sentAt?: number): Promise<boolean> {
  return (await landedSends(scope, [submissionId], sentAt)).has(submissionId)
}
