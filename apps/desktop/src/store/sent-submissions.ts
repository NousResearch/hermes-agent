// The submission ids this window sent, in module memory: each Desktop window (and Webapp tab) has its
// own. The localStorage journals are shared by every window of the origin, so only this set can say
// which window typed a turn.
const sent = new Set<string>()
// A send that never starts (refused, or the window lost its socket) is never taken; the oldest go first.
const MAX_SENT = 200

/** Remember that this window sends `id` (before its `prompt.submit`; a retry re-notes the same id). */
export function noteSentSubmission(id: string): void {
  sent.delete(id)
  sent.add(id)

  while (sent.size > MAX_SENT) {
    sent.delete(sent.values().next().value as string)
  }
}

/** Whether this window sent `id` and its turn has not started yet. */
export function sentSubmissionWaits(id: string): boolean {
  return sent.has(id)
}

/** Whether this window sent `id`, answered once: the turn's start takes it. */
export function takeSentSubmission(id: string): boolean {
  return sent.delete(id)
}
