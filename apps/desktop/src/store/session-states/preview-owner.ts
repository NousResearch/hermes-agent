import { knownOwnerForSession, previewScopeForRuntime, storedSessionIdForRuntimeId } from '../session-states'

/** Who an agent's preview request acts for: its agent, its machine and its chat. */
export function previewOwnerForRuntime(runtimeId: string) {
  const owner = knownOwnerForSession(runtimeId)

  return {
    connectionId: owner && typeof owner === 'object' ? owner.connectionId : undefined,
    profile: previewScopeForRuntime(runtimeId),
    runtimeId,
    sessionId: storedSessionIdForRuntimeId(runtimeId)
  }
}
