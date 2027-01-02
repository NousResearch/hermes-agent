// The submission ids this window sent, in module memory: each Desktop window (and Webapp tab) has its
// own. The localStorage journals are shared by every window of the origin, so only this set can say
// which window typed a turn.
const sent = new Set<string>()
// The bubble is visible during upload, but it cannot claim a turn until prompt.submit.
const staging = new Set<string>()
// A send that never starts (refused, or the window lost its socket) is never taken; the oldest go first.
const MAX_SENT = 200

/** Remember that this window sends `id` (before its `prompt.submit`; a retry re-notes the same id). */
export function noteSentSubmission(id: string): void {
  // An idle heartbeat during upload may have cleared awaitingResponse. Keep the
  // ordering marker until our start takes it or the submit's finally releases it.
  sent.delete(id)
  sent.add(id)

  while (sent.size > MAX_SENT) {
    sent.delete(sent.values().next().value as string)
  }
}

export function noteStagingSubmission(id: string): () => void {
  staging.add(id)

  return () => staging.delete(id)
}

export function submissionIsStaging(id: string): boolean {
  return staging.has(id)
}

/** Whether this window is preparing the send or still waiting for its turn to start. */
export function sentSubmissionWaits(id: string): boolean {
  return sent.has(id) || staging.has(id)
}

/** Whether this window sent `id`, answered once: the turn's start takes it. */
export function takeSentSubmission(id: string): boolean {
  const ours = sent.delete(id)
  if (ours) {
    staging.delete(id)
  }

  return ours
}
