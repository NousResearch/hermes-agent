import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'

/**
 * The serving gateway's relay refused a Hermes Cloud machine because this Hermes's Nous login
 * cannot open it (409 `cloud_signin_required`): only a new Nous sign-in helps. Every relayed
 * request parses into this one error (`browserApi`), so whichever request meets the refusal first
 * (the wake request, a profile read, a settings read) the user sees the same words and, for a
 * request the user made, the same sign-in prompt (`onCloudSignInRefused`), never a raw 409.
 */

/** The relay's `reason` (the portal's refusal code) → its words; any other reason reads as scope. */
const REASONS = {
  org_selection_required: 'org_selection_required',
  portal_signin_required: 'portal_signin_required'
} as const

export const cloudSignInNoticeId = (connectionId: string) => `cloud-signin:${connectionId}`

export class CloudSignInRequiredError extends Error {
  readonly status = 409
  /** Offered to the user as the sign-in prompt (a request the user made); a background read is not. */
  announced = false

  constructor(
    readonly connectionId: string,
    readonly reason = ''
  ) {
    const copy = cloudMachinesCopy(getRuntimeI18nLocale())
    const known = REASONS[reason as keyof typeof REASONS]
    super(known ? copy.errors[known] : copy.scopeRequiredHint)
    this.name = 'CloudSignInRequiredError'
  }
}

type Listener = (refusal: CloudSignInRequiredError) => void

const listeners = new Set<Listener>()

/** Offer the sign-in for every refusal a user's request meets; returns the unsubscribe. */
export function onCloudSignInRefused(listener: Listener): () => void {
  listeners.add(listener)

  return () => listeners.delete(listener)
}

/** The typed refusal a relayed response is, or null. A user's request (*announce*) offers the
 *  sign-in prompt; a background read only fails with it. */
export function cloudSignInRefusal(status: number, body: string, announce: boolean): CloudSignInRequiredError | null {
  if (status !== 409) {
    return null
  }

  let parsed: { connection_id?: unknown; error?: unknown; reason?: unknown } | null

  try {
    parsed = JSON.parse(body)
  } catch {
    return null
  }

  if (parsed?.error !== 'cloud_signin_required' || typeof parsed.connection_id !== 'string') {
    return null
  }

  const refusal = new CloudSignInRequiredError(parsed.connection_id, String(parsed.reason ?? ''))

  if (announce && listeners.size > 0) {
    refusal.announced = true
    listeners.forEach(listener => listener(refusal))
  }

  return refusal
}
