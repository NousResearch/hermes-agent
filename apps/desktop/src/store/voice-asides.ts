/**
 * Words the user says to chained Voice Chat while a task runs, sent to that turn as an aside
 * (`session.steer`, the user's words as they are: the backend frames them for the model in its
 * copy only, agent/voice_turn_route.py `VOICE_ASIDE_NOTE`). An aside the turn could not take any
 * more (it was already finishing) runs as its own follow-up turn whose user row is those words;
 * voice speech and the spoken-line captions treat that row as continuing the voice turn, not as a
 * new prompt. The set is cleared when the next voice turn is submitted.
 */

const asides = new Set<string>()

const words = (text: string) => text.replace(/\s+/g, ' ').trim()

/** Remember an aside; returns the words to send. */
export function recordVoiceAside(transcript: string): string {
  const said = words(transcript)

  asides.add(said)

  return said
}

/** A user row whose text is an aside this app sent to the running voice turn. */
export function isVoiceAside(text: string): boolean {
  return asides.has(words(text))
}

export function clearVoiceAsides(): void {
  asides.clear()
}
