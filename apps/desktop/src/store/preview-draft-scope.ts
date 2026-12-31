import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { $launchRestore, $newChatShown } from './launch-restore'
import { setPreviewScope } from './preview'
import { $draftMachine } from './preview-ownership'
import { setDraftScope } from './preview-rail-scope'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  resolveNewChatOwnerRoute
} from './profile'
import { $activeSessionId, $connection, $freshDraftReady, $selectedStoredSessionId } from './session'

/** The agent this device's app is starting for, until its gateway has opened. The
 *  gateway stores still say `default` then, and a page can already be opened. */
function launchAgent(): null | string | undefined {
  const launching = !$freshDraftReady.get() && ($newChatShown.get() || $launchRestore.get() === 'pending')

  return launching && !$newChatRoute.get() && !$newChatProfile.get() ? window.hermesDesktop?.localProfile : null
}

/** The agent the new chat on screen will belong to. The gateway can still be on
 *  the agent whose chat was open before, or on another machine: a page opened in the draft would land
 *  with that agent (its tabs, its sign-ins) and vanish on the first message. */
function showDraftScope() {
  const launch = launchAgent()
  const route = launch ? { connectionId: LOCAL_CONNECTION_ID, profile: launch } : resolveNewChatOwnerRoute()
  const machine = route?.connectionId || $connection.get()?.connectionId?.trim() || $draftMachine.get()

  // Machine and agent change as one: between the two steps no agent's page shows.
  if (machine !== $draftMachine.get()) {
    $draftMachine.set('')
  }

  setPreviewScope(route?.profile || $newChatProfile.get() || $activeGatewayProfile.get())
  $draftMachine.set(machine)
}

let watching = false

/** Keep the preview rail on the agent and machine the new chat on screen is for. */
export function watchPreviewDraftScope(): void {
  if (watching) {
    return
  }

  watching = true
  setDraftScope(showDraftScope)

  const sync = () => {
    if (!$activeSessionId.get() && !$selectedStoredSessionId.get()) {
      showDraftScope()
    }
  }

  $newChatRoute.listen(sync)
  $newChatProfile.listen(sync)
  $newChatConnectionId.listen(sync)

  // A new chat nobody picked an agent for follows the gateway, which can settle after it opened.
  const syncReady = () => $newChatShown.get() && sync()

  $activeGatewayProfile.listen(syncReady)
  $connection.listen(syncReady)
  $newChatShown.listen(syncReady)
  sync()
}
