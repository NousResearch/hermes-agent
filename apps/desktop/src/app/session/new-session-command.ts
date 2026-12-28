import {
  groupNewChatAgent,
  pageCoversChats,
  startSimplifiedAgentSession
} from '@/app/chat/sidebar/simplified-new-session-model'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import { $newChatProfile, $newChatRoute, requestFreshSession } from '@/store/profile'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { requestSimplifiedNewSession } from '@/store/simplified-new-session'

/**
 * The New session command: the shortcut, the right-click menus' row and the command palette's row.
 *
 * The redesigned sidebar's New-chat row claims it and starts the chat in the agent of the chat being
 * viewed. Its claim answers whether it opened one, so a row that is unmounted, a picker-only mount,
 * or a row still loading its roster falls through to a plain fresh draft: the command is never
 * swallowed by a sidebar that cannot service it. Either way the draft is brought to the front, which
 * a bare navigation to the new-chat route does not do over a plugin tab (#170923).
 */
export function runNewSessionCommand(startFreshSession: () => void = requestFreshSession): void {
  if (requestSimplifiedNewSession()) {
    return
  }

  // No row on screen (a narrow window): a group chat in front still answers for its own machine.
  const groupAgent = $portalShell.get() && !pageCoversChats() ? groupNewChatAgent() : null

  if (groupAgent) {
    startSimplifiedAgentSession(groupAgent)

    return
  }

  // A plain new chat targets the live profile, not an agent pinned for an earlier draft. A draft on
  // screen keeps its own agent.
  setWorkspaceScope('sessions')
  $newChatProfile.set(null)

  if ($focusedStoredSessionId.get()) {
    $newChatRoute.set(null)
  }

  startFreshSession()
}
