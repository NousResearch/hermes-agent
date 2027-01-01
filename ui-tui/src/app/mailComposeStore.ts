import { randomUUID } from 'node:crypto'

import { atom } from 'nanostores'

export const COMPOSE_FIELDS = ['to', 'subject', 'body', 'sendAt'] as const
export type ComposeField = (typeof COMPOSE_FIELDS)[number]

export interface ComposeDraft extends Record<ComposeField, string> {
  /** Names this exact message once it was submitted: a retry reuses it, an edit drops it. */
  idempotencyKey: string
}

const EMPTY: ComposeDraft = { body: '', idempotencyKey: '', sendAt: '', subject: '', to: '' }

/**
 * Unsent messages by inbox id. They live outside the overlay, so Esc, Ctrl+C or closing Mail while a
 * send is running never costs the words; only a confirmed send or an explicit clear removes one.
 */
export const $mailComposeDrafts = atom<Record<string, ComposeDraft>>({})

export const composeDraftFor = (inboxId: string): ComposeDraft => $mailComposeDrafts.get()[inboxId] ?? EMPTY

const putDraft = (inboxId: string, draft: ComposeDraft): ComposeDraft => {
  $mailComposeDrafts.set({ ...$mailComposeDrafts.get(), [inboxId]: draft })

  return draft
}

export function setComposeField(inboxId: string, field: ComposeField, value: string): void {
  const draft = composeDraftFor(inboxId)

  if (draft[field] !== value) {
    putDraft(inboxId, { ...draft, [field]: value, idempotencyKey: '' })
  }
}

/** The draft as it is about to be sent, with the key every unchanged retry of it reuses. */
export function submitComposeDraft(inboxId: string): ComposeDraft {
  const draft = composeDraftFor(inboxId)

  return draft.idempotencyKey ? draft : putDraft(inboxId, { ...draft, idempotencyKey: randomUUID() })
}

/** Forget a draft. With `sent`, only while it is still that message: words typed since are kept. */
export function clearComposeDraft(inboxId: string, sent?: ComposeDraft): void {
  if (sent && composeDraftFor(inboxId) !== sent) {
    return
  }

  const rest = { ...$mailComposeDrafts.get() }
  delete rest[inboxId]
  $mailComposeDrafts.set(rest)
}
