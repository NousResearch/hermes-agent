/**
 * What chained Voice Chat still owes the user once a turn finished under their words.
 *
 * - `held`: words said as the turn finished, while its answer was never heard. They wait while the
 *   loop speaks that answer and go out as the next turn after it (startListening). Submitting them
 *   at once marked the answer spoken and only the reply to the words was heard.
 * - `aside`: an aside was handed to the running turn. One that reached the turn as it was finishing
 *   runs as its own follow-up turn (the agent's leftover steer); its reply answers the user's words,
 *   so the loop waits for it like a turn it submitted.
 */
export interface OwedVoiceSpeech {
  aside: boolean
  held: null | string
}

export const owedNothing = (): OwedVoiceSpeech => ({ aside: false, held: null })

interface UnheardAnswerCheck {
  /** The loop submitted the turn and has not spoken its reply. */
  awaiting: boolean
  busy: boolean
  /** The reply the loop would speak now. */
  answer: null | { pending: boolean }
  /** The barge capture tripped while the turn was still running. */
  trippedMidTurn: boolean
}

/** The capture started while the turn ran, the turn has ended since, and its finished answer was
 *  never spoken: the words wait behind it. */
export function waitsForUnheardAnswer({ answer, awaiting, busy, trippedMidTurn }: UnheardAnswerCheck): boolean {
  return trippedMidTurn && !busy && awaiting && answer !== null && !answer.pending
}

/** The words to submit now: any held words first, then these. Clears the held words. */
export function takeOwedWords(owed: OwedVoiceSpeech, transcript: string): string {
  const words = [owed.held, transcript].filter(Boolean).join(' ')
  owed.held = null

  return words
}
