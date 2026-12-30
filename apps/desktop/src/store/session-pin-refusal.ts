import { isSessionNotFoundError } from '@/store/session-gone-latch'

/** The gateway did not take this edit: the read routes answer "Session not found" for a chat that is
 *  gone, the mutation route only its bare reason (`404: {"detail":"not_found"}`). */
export function isChatGoneForEdit(error: unknown): boolean {
  return isSessionNotFoundError(error) || /\bnot_found\b/.test(String((error as Error)?.message ?? error))
}

/** A verdict that no retry can change: the permission may not mutate this chat, this app is too old
 *  to fence it, or the row belongs to another profile. Every reconcile would resend the same doomed
 *  PATCH, so settle the intent once and surface the failure instead of oscillating on each refresh. */
const PERMANENT_PIN_REFUSALS: Record<string, true> = {
  client_upgrade_required: true,
  mutation_identity_required: true,
  permission_denied: true,
  profile_mismatch: true
}

/** Refusals that only say "try again later": owner discovery is a transient outage, not a verdict. */
const RETRYABLE_PIN_REFUSALS: Record<string, true> = { owner_unavailable: true }

/**
 * Whether the gateway's answer is final for this write. Only the OUTERMOST refusal code decides:
 * the standalone server answers `503: owner_unavailable: profile_mismatch: ...` while discovery
 * cannot identify the running owner, and that `profile_mismatch` is a nested reason, not the
 * verdict — treating it as permanent discarded an edit a later retry could apply (#148392).
 */
export function isPermanentPinRefusal(error: unknown): boolean {
  const message = String((error as Error)?.message ?? error)
  const status = Number(/^\s*(\d{3})\b/.exec(message)?.[1])

  // Any 5xx is the server's own trouble; nothing about this write is settled by it.
  if (Number.isFinite(status) && status >= 500) {
    return false
  }

  const code = message
    .toLowerCase()
    .match(/[a-z][a-z_]+/g)
    ?.find(token => PERMANENT_PIN_REFUSALS[token] === true || RETRYABLE_PIN_REFUSALS[token] === true)

  return code !== undefined && PERMANENT_PIN_REFUSALS[code] === true
}
