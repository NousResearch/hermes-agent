import type { ComposerToken } from './interfaces.js'

const MAX_SENT = 16

type SentAttachments = Array<{ mime: string; path: string }>

export interface SentDraft {
  attachments: SentAttachments
  /** The composer text as it was sent, with its `[[ Image N ]]` chips. */
  display: string
  sid: null | string
  /** What the model received, which is also what prompt history stores. */
  text: string
  tokens: readonly ComposerToken[]
}

// Prompt history stores text only, so a recalled prompt has no pictures. For the message the user just
// STOPPED that loses work: they stop it to fix the wording and send it again. These hold a sent message's
// chips by submission id (two messages may share a caption), and once its turn ends only when it was stopped.
const written = new WeakMap<SentAttachments, SentDraft>()
const sent = new Map<string, SentDraft>()
let running: SentDraft[] = []
let stopped: SentDraft[] = []

/** A message leaves the composer. Only pictures that travel in the prompt itself are kept; a standalone
 *  gateway holds them in its own queue, by session, and has already used them. */
export function noteSentDraft(draft: SentDraft): void {
  stopped = []

  if (draft.attachments.length) {
    written.set(draft.attachments, draft)
  }
}

/** The message carrying `attachments` got its submission id. */
export function bindSentDraft(submissionId: string, attachments?: SentAttachments): void {
  const draft = attachments && written.get(attachments)

  if (!draft) {
    return
  }

  sent.set(submissionId, draft)

  if (sent.size > MAX_SENT) {
    sent.delete(sent.keys().next().value as string)
  }
}

/** A turn starts on these submissions: one at submit, several when the queue merged them into one turn. */
export function noteTurnStarted(submissionIds: readonly string[], sid: null | string): void {
  running = submissionIds.flatMap(id => sent.get(id) ?? []).filter(draft => draft.sid === sid)
}

export const noteTurnEnded = () => {
  running = []
}

export const noteTurnStopped = () => {
  stopped = running
  running = []
}

/** The stopped message behind history entry `index`, in the chat it was sent in; the later of two with one caption. */
export function stoppedDraft(history: readonly string[], index: number, sid: null | string): SentDraft | undefined {
  return stopped.findLast(draft => draft.sid === sid && index === history.lastIndexOf(draft.text))
}
