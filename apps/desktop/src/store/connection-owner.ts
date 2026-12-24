import { resolveSessionOwner } from '@/app/session/hooks/use-session-actions/utils'

import { $activeGatewayProfile } from './profile'
import { assertSessionOwnerResolved } from './session-owner-resolution'
import { isSessionOwnerRoute } from './session-request-router'
import { storedSessionIdForRuntimeId } from './session-states'

/** The gateway and agent a chat's connector calls go to. */
export interface ConnectionOwner {
  connectionId: null | string
  profile: string
}

export async function connectionOwnerFor(sessionId: string, method: string): Promise<ConnectionOwner | null> {
  const ambientProfile = $activeGatewayProfile.get()

  try {
    // The stored id has an owner before the first event names one for the runtime id.
    const scope = await resolveSessionOwner(storedSessionIdForRuntimeId(sessionId) ?? sessionId)
    assertSessionOwnerResolved(scope, { method, sessionId })

    return {
      connectionId: isSessionOwnerRoute(scope) ? scope.connectionId : null,
      profile: isSessionOwnerRoute(scope) ? scope.profile : scope || ambientProfile
    }
  } catch {
    return null
  }
}
