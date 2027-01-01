import { gatewayFailureKind, randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

/**
 * What one account (connection + profile) still has under way in Mail. It lives outside the page, so
 * a reply that lands after a profile switch or a remount still settles for the account that asked.
 */
export interface MailScopeMeta {
  /** Who was sent a trust code that is still to be entered. */
  trustCodeSentTo: null | string
  /** Why the last write may or may not have happened; kept until resolved or dismissed. */
  uncertainSend: null | string
  /** Writes still waiting for an answer. */
  writingCount: number
}

export interface ComposeDraftState {
  body: string
  /** Names this exact message once it was submitted: a retry reuses it, an edit drops it. */
  idempotencyKey: string
  sendAt: string
  subject: string
  to: string
}

export type ComposeField = Exclude<keyof ComposeDraftState, 'idempotencyKey'>

export const EMPTY_COMPOSE: ComposeDraftState = { body: '', idempotencyKey: '', sendAt: '', subject: '', to: '' }
export const EMPTY_META: MailScopeMeta = { trustCodeSentTo: null, uncertainSend: null, writingCount: 0 }

export const $mailComposeDrafts = atom<Record<string, ComposeDraftState>>({})
export const $mailScopeMeta = atom<Record<string, MailScopeMeta>>({})

const SEND_UNCERTAIN = 'Last send could not be confirmed — check Sent mail before resending.'
const ACTION_UNCERTAIN = 'Last Mail action could not be confirmed — check the current status before repeating it.'
const SEND_KINDS = new Set(['approve', 'compose'])

const metaFor = (scopeKey: string): MailScopeMeta => $mailScopeMeta.get()[scopeKey] ?? EMPTY_META
const composeDraftFor = (scopeKey: string): ComposeDraftState => $mailComposeDrafts.get()[scopeKey] ?? EMPTY_COMPOSE

function patchMeta(scopeKey: string, patch: Partial<MailScopeMeta>): void {
  $mailScopeMeta.set({ ...$mailScopeMeta.get(), [scopeKey]: { ...metaFor(scopeKey), ...patch } })
}

function dropDraft(scopeKey: string): void {
  const rest = { ...$mailComposeDrafts.get() }
  delete rest[scopeKey]
  $mailComposeDrafts.set(rest)
}

export function setScopedComposeField(scopeKey: string, field: ComposeField, value: string): void {
  const next = { ...composeDraftFor(scopeKey), idempotencyKey: '', [field]: value }

  if (!next.to && !next.subject && !next.body && !next.sendAt) {
    dropDraft(scopeKey)
  } else {
    $mailComposeDrafts.set({ ...$mailComposeDrafts.get(), [scopeKey]: next })
  }
}

/** The draft as it is about to be sent, with the key every unchanged retry of it reuses. */
export function submitScopedCompose(scopeKey: string): ComposeDraftState {
  const draft = composeDraftFor(scopeKey)
  const submitted = draft.idempotencyKey ? draft : { ...draft, idempotencyKey: randomUuid() }
  $mailComposeDrafts.set({ ...$mailComposeDrafts.get(), [scopeKey]: submitted })

  return submitted
}

/** Forget a sent message, unless the words were changed since it was submitted. */
export function clearScopedComposeIfUnchanged(scopeKey: string, submitted: ComposeDraftState): void {
  if (composeDraftFor(scopeKey).idempotencyKey === submitted.idempotencyKey) {
    dropDraft(scopeKey)
  }
}

export const isScopeWriting = (scopeKey: string): boolean => metaFor(scopeKey).writingCount > 0

export function adjustWriting(scopeKey: string, delta: -1 | 1): void {
  patchMeta(scopeKey, { writingCount: Math.max(0, metaFor(scopeKey).writingCount + delta) })
}

export function setTrustCodeSentTo(scopeKey: string, email: null | string): void {
  patchMeta(scopeKey, { trustCodeSentTo: email })
}

/** Record what a successful write settles for its own account, whichever one is on screen by now. */
export function settleWriteSuccess(scopeKey: string, action: Record<string, unknown>): void {
  if (action.kind === 'compose') {
    patchMeta(scopeKey, { uncertainSend: null })
  } else if (action.kind === 'request_trust_code') {
    setTrustCodeSentTo(scopeKey, String(action.email))
  } else if (action.kind === 'verify_trust_code') {
    setTrustCodeSentTo(scopeKey, null)
  }
}

export function markWriteUncertain(scopeKey: string, action: Record<string, unknown>): void {
  const isSend = SEND_KINDS.has(String(action.kind))

  // A possible duplicate email outranks any later doubt about a setting.
  if (isSend || metaFor(scopeKey).uncertainSend === null) {
    patchMeta(scopeKey, { uncertainSend: isSend ? SEND_UNCERTAIN : ACTION_UNCERTAIN })
  }
}

/** The person checked: drop the warning, and let the same words go out again as a new message. */
export function dismissUncertain(scopeKey: string): void {
  patchMeta(scopeKey, { uncertainSend: null })
  const draft = $mailComposeDrafts.get()[scopeKey]

  if (draft) {
    $mailComposeDrafts.set({ ...$mailComposeDrafts.get(), [scopeKey]: { ...draft, idempotencyKey: '' } })
  }
}

export const isUncertainCode = (code: null | string | undefined): boolean =>
  code === 'timeout' || code === 'outcome_unknown'

/** Whether a request that threw may still have reached Hermes. A refusal (no transport kind) did not run. */
export function mayHaveRun(error: unknown): boolean {
  const kind = gatewayFailureKind(error)

  return kind !== null && kind !== 'not_connected' && kind !== 'unreachable'
}
