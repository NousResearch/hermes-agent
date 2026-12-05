import type { ClientSessionState } from '@/app/types'

import { $activeGatewayProfile, normalizeProfileKey } from './profile'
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
  const scope =
    ownerScope && typeof ownerScope === 'object'
      ? ownerScope
      : {
          profile:
            normalizeProfileKey(typeof ownerScope === 'string' ? ownerScope : $activeGatewayProfile.get()) || 'default'
        }

  saveTranscriptTail(retained.storedSessionId, retained.messages, scope)
}
