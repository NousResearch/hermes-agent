import type { ClientSessionState } from '@/app/types'

import { normalizeProfileKey } from './profile'
import { profileScopeForSessionOwner, type SessionOwnerScope } from './session-request-router'
import { saveTranscriptTail } from './transcript-tail-cache'

/**
 * Persist a settled display tail before its runtime state is released.
 *
 * Only settled, signed-out rows with a durable scope are safe to cache: a
 * busy/awaiting/user-blocked/pending tail would paint unfinished work as
 * durable. The scope is the exact owner of the runtime's events, falling back
 * to the ambient profile only for the local-primary runtime that proved no
 * composite owner — never an unscoped entry (#94828).
 */
export function flushSettledTranscriptTail(
  retained: ClientSessionState,
  runtimeId: string,
  owner: SessionOwnerScope,
  needsInput: boolean
): void {
  if (
    !retained.storedSessionId ||
    !Array.isArray(retained.messages) ||
    retained.messages.length === 0 ||
    retained.busy ||
    retained.awaitingResponse ||
    needsInput ||
    retained.messages.some(message => message.pending)
  ) {
    return
  }

  const ownerScope = profileScopeForSessionOwner(owner)

  // No PROVEN owner means no safe key: a fallback to the active profile would
  // cache machine A's tail under machine B's profile after a switch.
  if (!ownerScope) {
    return
  }

  const scope =
    typeof ownerScope === 'object'
      ? ownerScope
      : { profile: normalizeProfileKey(ownerScope) || 'default' }

  if (typeof scope === 'object' && !scope.connectionId && !scope.profile) {
    return
  }

  saveTranscriptTail(retained.storedSessionId, retained.messages, scope)
}

export { resetDurableStatusCaches } from './status-durable-reset'
