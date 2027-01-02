import { activeGatewayConnectionId } from './gateway'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  composerScopeForOwner,
  getComposerSelectionScope,
  knownSessionOwner,
  ownerLookupSessionRows
} from './session'
import { isSessionOwnerRoute } from './session-request-router'
import { runtimeSessionOwner } from './session-runtime-owners'

/** Whose saved pick a model, effort or speed chosen in the main pane is: the open chat's own agent. With all
 *  agents listed, a chat opens without moving the window to its agent, so the window's agent is only the answer
 *  for a new chat, or while the chat's own is unknown (#174779, #171299). */
export function openChatPickScope(windowScope: null | string = getComposerSelectionScope()): null | string {
  const storedId = $selectedStoredSessionId.get()

  if (!storedId) {
    return windowScope
  }

  const listed = knownSessionOwner(ownerLookupSessionRows(), storedId)
  const owner = isSessionOwnerRoute(listed) ? listed : (runtimeSessionOwner($activeSessionId.get()) ?? listed)

  if (!owner) {
    return windowScope
  }

  const windowConnection = activeGatewayConnectionId() || 'local'
  const connectionId = (isSessionOwnerRoute(owner) && owner.connectionId.trim()) || windowConnection
  const profile = normalizeProfileKey(isSessionOwnerRoute(owner) ? owner.profile : owner)

  return connectionId === windowConnection && profile === normalizeProfileKey($activeGatewayProfile.get())
    ? windowScope
    : composerScopeForOwner(connectionId, profile)
}
