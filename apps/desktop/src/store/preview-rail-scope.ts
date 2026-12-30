import { getPreviewScope, setPreviewScope } from './preview'
import { $draftMachine } from './preview-ownership'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  resolveNewChatOwnerRoute
} from './profile'
import { $activeSessionId, $connection, $freshDraftReady, $selectedStoredSessionId } from './session'
import type { SessionOwnerScope } from './session-request-router'

/** The agent the new chat on screen will belong to. The gateway can still be on
 *  the agent whose chat was open before, or on another machine: a page opened in the draft would land
 *  with that agent (its tabs, its sign-ins) and vanish on the first message. */
function showDraftScope() {
  const route = resolveNewChatOwnerRoute()
  const machine = route?.connectionId || $connection.get()?.connectionId?.trim() || $draftMachine.get()

  // Machine and agent change as one: between the two steps no agent's page shows.
  if (machine !== $draftMachine.get()) {
    $draftMachine.set('')
  }

  setPreviewScope(route?.profile || $newChatProfile.get() || $activeGatewayProfile.get())
  $draftMachine.set(machine)
}

/** Keep the preview rail on the profile whose chat is on screen, so switching
 *  agents re-homes it. `session-states.ts` starts this with its own
 *  resolvers, and calls the returned sync when an owner resolves later.
 *
 *  NOT `$activeGatewayProfile`, except for a draft nobody picked an agent for:
 *  a focused tab does not swap the gateway socket, and every bot chat is served by one pooled backend, so the socket stays on
 *  the launch profile while you read another agent's chat. Keying the rail there
 *  showed one agent's previews in every agent's chat. `bot-row.tsx` documents
 *  the same trap for the roster highlight and resolves it the same way. */
export function watchPreviewScope(
  ownerOf: (sessionId: string) => SessionOwnerScope,
  scopeOf: (sessionId: string | undefined) => string
): () => void {
  const sync = () => {
    const runtimeId = $activeSessionId.get()
    const loading = runtimeId ? null : $selectedStoredSessionId.get()

    if (!runtimeId && !loading) {
      showDraftScope()

      return
    }

    // A chat still loading has no runtime, but its row already names its owner.
    // The gateway profile would show that agent's live pages beside this chat.
    // An owner not known yet changes nothing until the chat binds.
    setPreviewScope(loading && !ownerOf(loading) ? getPreviewScope() : scopeOf(runtimeId ?? loading ?? undefined))
  }

  $activeSessionId.subscribe(sync)
  $selectedStoredSessionId.listen(sync)
  $newChatRoute.listen(sync)
  $newChatProfile.listen(sync)
  $newChatConnectionId.listen(sync)

  // A new chat nobody picked an agent for follows the gateway, which can settle after it opened.
  const syncDraft = () => $freshDraftReady.get() && sync()

  $activeGatewayProfile.listen(syncDraft)
  $connection.listen(syncDraft)
  $freshDraftReady.listen(syncDraft)

  return sync
}
