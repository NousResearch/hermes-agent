import { getLatestSessionMessages } from '@/hermes'
import { toChatMessages } from '@/lib/chat-messages'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { saveTranscriptTail, transcriptTailSavedAt } from '@/store/transcript-tail-cache'

import { transcriptRestScope } from './provisional-transcript'
import { ambientResumeConnectionId } from './resume-owner'

// sessions.changed can name many rows at once; reads stay sequential and few
// so a background warm never competes with the chat the user is looking at.
const MAX_READS_PER_PASS = 10

let generation = 0

/**
 * Refresh the durable tail cache for sidebar rows that changed, so a later
 * switch paints from cache instead of waiting on a round trip (#165760).
 * `null` means the notice could not name rows: warm the most recent instead.
 * A newer call supersedes this one and its in-flight read is dropped.
 */
export async function prewarmTranscriptTails(changedIds: Iterable<string> | null): Promise<void> {
  const pass = ++generation
  const named = changedIds ? new Set(changedIds) : null
  const ambientConnectionId = ambientResumeConnectionId()
  // Open chats are kept current by their live runtime and flush on release.
  const open = new Set([$selectedStoredSessionId.get(), ...$sessionTiles.get().map(tile => tile.storedSessionId)])
  let reads = 0

  const rows = $sessions
    .get()
    .filter(row => !open.has(row.id) && (!named || named.has(row.id)))
    .sort((a, b) => b.last_active - a.last_active)

  for (const row of rows) {
    if (pass !== generation || reads >= MAX_READS_PER_PASS) {
      return
    }

    // No owner on the row means no safe cache key (#94828); the resume path
    // would not paint it from cache either.
    if (!row.profile && !row.connection_id) {
      continue
    }

    const scope = transcriptRestScope(undefined, row, ambientConnectionId)

    if ((transcriptTailSavedAt(row.id, scope) ?? 0) >= row.last_active * 1000) {
      continue
    }

    reads += 1

    try {
      // passive: a background warm must never wake a sleeping backend or machine.
      const page = await getLatestSessionMessages(row.id, scope, { passive: true })

      if (pass === generation && (!page.session_id || page.session_id === row.id)) {
        saveTranscriptTail(row.id, toChatMessages(page.messages), scope)
      }
    } catch {
      // One unreachable owner must not starve the rest of the pass.
    }
  }
}
