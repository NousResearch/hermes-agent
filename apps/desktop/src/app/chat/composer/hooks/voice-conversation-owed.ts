/**
 * What chained Voice Chat still owes the user once a turn finished under their words.
 *
 * - `aside`: an aside was handed to the running turn. One that reached the turn as it was finishing
 *   runs as its own follow-up turn (the agent's leftover steer); its reply answers the user's words,
 *   so the loop waits for it like a turn it submitted.
 *
 * Words said as the turn finished, while its answer was never heard (`waitsForUnheardAnswer`), go
 * out at once as that answer's follow-up (`onSubmit(text, true)`, framed like an aside): that turn
 * is told the answer was never heard and gives it again, as changed by what the user said. Speaking
 * the answer first read an answer a correction had just abandoned ("swap Paris for Rome").
 */
export interface OwedVoiceSpeech {
  aside: boolean
}

export const owedNothing = (): OwedVoiceSpeech => ({ aside: false })

interface UnheardAnswerCheck {
  /** The loop submitted the turn and has not spoken its reply. */
  awaiting: boolean
  busy: boolean
  /** The reply the loop would speak now. */
  answer: null | { pending: boolean }
  /** "Read replies aloud" is on. Off, the answer is read on screen, so nothing is owed. */
  readsAloud: boolean
  /** The barge capture tripped while the turn was still running. */
  trippedMidTurn: boolean
}

/** The capture started while the turn ran, the turn has ended since, and its finished answer was
 *  never spoken. */
export function waitsForUnheardAnswer({
  answer,
  awaiting,
  busy,
  readsAloud,
  trippedMidTurn
}: UnheardAnswerCheck): boolean {
  return readsAloud && trippedMidTurn && !busy && awaiting && answer !== null && !answer.pending
}

/** Submit what the user said; flagged only when it follows an unheard answer. A follow-up leaves
 *  that answer unspoken, not consumed: its row (flagged spoken) supersedes it in the selector, and
 *  when the follow-up ends with nothing to say the answer is heard after all. Any other submit
 *  marks the pending reply spoken first (`consumeAnswer`). */
export function submitSaid(
  submit: (text: string, followsUnheardAnswer?: boolean) => Promise<void> | void,
  text: string,
  followsUnheardAnswer: boolean,
  consumeAnswer: () => void
): Promise<void> | void {
  if (followsUnheardAnswer) {
    return submit(text, true)
  }

  consumeAnswer()

  return submit(text)
}

/** The user's words over the running turn are still being captured or transcribed. */
export function userBeingHeard(capturing: boolean, status: string): boolean {
  return capturing || status === 'transcribing'
}
