import { getLatestSessionMessages, type SessionInfo } from '@/hermes'
import { toChatMessages } from '@/lib/chat-messages'
import { $sessions } from '@/store/session'
import { $openStoredSessionIds } from '@/store/session-states'
import { saveTranscriptTail, transcriptTailSavedAt, type TranscriptTailScope } from '@/store/transcript-tail-cache'

import { transcriptRestScope } from './provisional-transcript'
import { ambientResumeConnectionId } from './resume-owner'

// sessions.changed can name many rows at once; each notice queues at most this
// many, so a background warm never competes with the chat the user is looking at.
const MAX_READS_PER_NOTICE = 10

// One queue for every caller: a later notice adds work and never cancels a
// running read, and reads stay one at a time however many notices arrive.
const pending = new Set<string>()
let draining: null | Promise<void> = null

/** The cache scope to refresh, or undefined when the row needs no read. */
function staleScope(row: SessionInfo, open: Set<string>): TranscriptTailScope | undefined {
  // Open chats are kept current by their live runtime and flush on release.
  if (open.has(row.id)) {
    return undefined
  }

  // The scope resume paints with; undefined only when neither the row nor the
  // ambient connection names an owner, and then there is no safe key (#94828).
  const scope = transcriptRestScope(undefined, row, ambientResumeConnectionId())

  return scope && (transcriptTailSavedAt(row.id, scope) ?? 0) < row.last_active * 1000 ? scope : undefined
}

async function warm(id: string): Promise<void> {
  const row = $sessions.get().find(entry => entry.id === id)
  const scope = row && staleScope(row, $openStoredSessionIds.get())

  if (!scope) {
    return
  }

  const startedAt = Date.now()

  try {
    // passive: a background warm must never wake a sleeping backend or machine.
    const page = await getLatestSessionMessages(id, scope, { passive: true })

    // During the read the user may have opened the chat, or resume may have
    // saved a newer tail; the older page must not overwrite either.
    if (
      (!page.session_id || page.session_id === id) &&
      !$openStoredSessionIds.get().has(id) &&
      (transcriptTailSavedAt(id, scope) ?? 0) <= startedAt
    ) {
      saveTranscriptTail(id, toChatMessages(page.messages), scope, startedAt)
    }
  } catch {
    // One unreachable owner must not starve the rest of the queue.
  }
}

async function drain(): Promise<void> {
  // A Set iterator is live: ids queued while a read is in flight are still visited.
  for (const id of pending) {
    pending.delete(id)
    await warm(id)
  }

  // Same tick as the empty check, so a caller arriving now starts a new drain.
  draining = null
}

/**
 * Refresh the durable tail cache for sidebar rows that changed, so a later
 * switch paints from cache instead of waiting on a round trip (#165760).
 * `null` means the notice could not name rows: queue the most recent instead.
 * Resolves once the shared queue is empty.
 */
export function prewarmTranscriptTails(changedIds: Iterable<string> | null): Promise<void> {
  const named = changedIds ? new Set(changedIds) : null
  const open = $openStoredSessionIds.get()

  const candidates = $sessions
    .get()
    .filter(row => !named || named.has(row.id))
    .sort((a, b) => b.last_active - a.last_active)
  let queued = 0

  // Recency first, so the freshness probe (a JSON parse of a cached tail) stops at the cap.
  for (const row of candidates) {
    if (queued >= MAX_READS_PER_NOTICE) {
      break
    }

    if (staleScope(row, open)) {
      pending.add(row.id)
      queued += 1
    }
  }

  // Deferred a microtask so `draining` is assigned before drain can clear it.
  draining ??= Promise.resolve().then(drain)

  return draining
}

/** Warm the most recent rows once a full list refresh has landed. */
export function prewarmRecentTailsAfter(listRefresh: unknown): void {
  void Promise.resolve(listRefresh).then(() => prewarmTranscriptTails(null))
}

/** The queue outlives a test: one stuck read would stall every later test in the file. */
export function resetTranscriptTailPrewarmForTests(): void {
  pending.clear()
  draining = null
}
