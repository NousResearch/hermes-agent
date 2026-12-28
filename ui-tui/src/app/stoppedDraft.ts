import type { ComposerToken } from './interfaces.js'

const MAX_SENT = 16

export interface SentDraft {
  /** The composer text as it was sent, with its `[[ Image N ]]` chips. */
  display: string
  sid: null | string
  /** What the model received, which is also what prompt history stores. */
  text: string
  tokens: readonly ComposerToken[]
}

// Prompt history stores text only, so a recalled prompt has no pictures. For the message the user just
// STOPPED that loses work: they stop it to fix the wording and send it again. These hold a sent message's
// chips until its turn ends, and past that only when the turn was stopped.
const sent = new Map<string, SentDraft>()
let running: null | SentDraft = null
let stopped: null | SentDraft = null

const travelsWithPrompt = (token: ComposerToken) => token.kind !== 'paste' && Boolean(token.mime)

/** A message leaves the composer. Its pictures are kept when they travel in the prompt itself; a standalone
 *  gateway holds them in its own queue, by session, and has already used them. */
export function noteSentDraft(draft: SentDraft): void {
  stopped = null
  sent.delete(draft.text)

  if (!draft.tokens.some(token => travelsWithPrompt(token) && draft.display.includes(token.label))) {
    return
  }

  sent.set(draft.text, draft)

  if (sent.size > MAX_SENT) {
    sent.delete(sent.keys().next().value as string)
  }
}

/** A turn starts on the message whose model text is `text` (at submit, or when the queue reaches it). */
export function noteTurnStarted(text: string, sid: null | string): void {
  const draft = sent.get(text)

  running = draft?.sid === sid ? draft : null

  if (running) {
    sent.delete(text)
  }
}

export const noteTurnEnded = () => {
  running = null
}

export const noteTurnStopped = () => {
  stopped = running
  running = null
}

/** The stopped message behind history entry `index`, in the chat it was sent in. */
export function stoppedDraft(history: readonly string[], index: number, sid: null | string): null | SentDraft {
  return stopped && stopped.sid === sid && index === history.lastIndexOf(stopped.text) ? stopped : null
}
