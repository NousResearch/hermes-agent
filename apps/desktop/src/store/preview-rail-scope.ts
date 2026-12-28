import { getPreviewScope, setPreviewScope } from './preview'
import { $activeSessionId, $selectedStoredSessionId } from './session'
import type { SessionOwnerScope } from './session-request-router'

/** Keep the preview rail on the profile whose chat is on screen, so switching
 *  agents re-homes it. `session-states.ts` starts this with its own
 *  resolvers, and calls the returned sync when an owner resolves later.
 *
 *  NOT `$activeGatewayProfile`: a focused tab does not swap the gateway socket,
 *  and every bot chat is served by one pooled backend, so the socket stays on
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

    // A chat still loading has no runtime, but its row already names its owner.
    // The gateway profile would show that agent's live pages beside this chat.
    // An owner not known yet changes nothing until the chat binds.
    setPreviewScope(loading && !ownerOf(loading) ? getPreviewScope() : scopeOf(runtimeId ?? loading ?? undefined))
  }

  $activeSessionId.subscribe(sync)
  $selectedStoredSessionId.listen(sync)

  return sync
}
