import type { ComposerToken } from './interfaces.js'

const MAX_SENT = 64

type SentAttachments = Array<{ mime: string; path: string }>

export interface SentDraft {
  attachments: SentAttachments
  /** The composer text as it was sent, with its `[[ Image N ]]` chips. */
  display: string
  /** Its lasting position in the prompt history; none when it was not added there. */
  entry?: number
  sid: null | string
  tokens: readonly ComposerToken[]
}

// Prompt history stores text only, so a recalled prompt has no pictures. For the message the user just
// STOPPED that loses work: they stop it to fix the wording and send it again. These hold a sent message's
// chips by submission id, and once its turn ends only when it was stopped.
const written = new WeakMap<SentAttachments, SentDraft>()
const sent = new Map<string, SentDraft>()
const running = new Map<null | string, SentDraft[]>() // by chat: one keeps running while another is on screen
let stopped: SentDraft[] = []

/** A message leaves the composer. */
export function noteSentDraft(draft: SentDraft): void {
  stopped = []
  written.set(draft.attachments, draft)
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
  running.set(sid, submissionIds.flatMap(id => sent.get(id) ?? []).filter(draft => draft.sid === sid))
}

export const noteTurnEnded = (sid: null | string) => void running.delete(sid)

export const noteTurnStopped = (sid: null | string) => {
  stopped = running.get(sid) ?? []
  running.delete(sid)
}

/** The stopped message behind history entry `entry`, in the chat it was sent in. Two messages in a row with
 *  the same words are one entry, and the later one counts. Only pictures that travel in the prompt itself
 *  come back: a standalone gateway holds them in its own queue and has already used them. */
export function stoppedDraft(entry: number, sid: null | string): SentDraft | undefined {
  const draft = stopped.findLast(candidate => candidate.sid === sid && candidate.entry === entry)

  return draft?.attachments.length ? draft : undefined
}
