import { useStore } from '@nanostores/react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { botRosterKey } from '@/plugins/hermes-bots/data'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster, agentBackendProfile } from '@/store/fleet-roster'
import { frontPane } from '@/store/fronted-chat'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState, $selectedStoredSessionId } from '@/store/session'

import { $routeOverlayOpen, NEW_CHAT_ROUTE, sessionRoute } from '../routes'

import type { AgentRouteOwner } from './data'

/** Chat with an agent, from its page or its card: its own ongoing chat (made on the first open), on
 *  its own machine, brought in front of the page it was opened from. */
export async function openAgentChat(
  owner: AgentRouteOwner,
  connectionLabel: string,
  navigate: (to: string) => unknown,
  ...options: [] | [{ label: string }]
): Promise<boolean> {
  const targetProfile = agentBackendProfile(owner, $fleetRoster.get()) ?? owner.profile
  const from = window.location.href

  const opened = await openRosterBot(
    { name: owner.profile, connectionId: owner.connectionId, connectionLabel, targetProfile, sourceScoped: true },
    ...options
  )

  // A chat already loaded behind a full-screen page is brought to the front there without a route
  // change, so the page would keep covering it: go back to the chats.
  const covered = opened && $routeOverlayOpen.get() && window.location.href === from
  const main = $selectedStoredSessionId.get()
  const chat = $openBotChat.get()?.openedSessionId

  if (covered) {
    navigate(main ? sessionRoute(main, main === chat ? { ...owner, targetProfile } : null) : NEW_CHAT_ROUTE)
  }

  // Again now that the page is gone. A press or a key on it while the chat opened was not another
  // chat; a text field the user has reached since is theirs.
  if (covered || (opened && !isEditableTarget(document.activeElement))) {
    if (chat) {
      frontPane(main === chat ? 'workspace' : `session-tile:${chat}`)
    }

    requestComposerFocus()
  }

  return opened
}

/** Whether this agent's chat is on its way: its Chat button waits. */
export function useAgentChatOpening({ connectionId, profile }: AgentRouteOwner): boolean {
  const key = botRosterKey({ connectionId, name: profile })

  return useStoreSelector($pendingBotOpen, pending => pending?.key === key)
}

/** Whether an agent's machine is offline: this window's own machine by its gateway, another by
 *  the roster's last reach. A machine the roster only wakes on demand, or one waiting on sign-in,
 *  is not offline. `'selected'` names this window's machine so Retry also re-dials it. */
export function useMachineOffline(): (connectionId: null | string) => 'other' | 'selected' | false {
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)

  return connectionId => {
    const key = machineOrderKey(connectionId)

    if (key === machineOrderKey(active)) {
      return gatewayState === 'closed' || gatewayState === 'error' ? 'selected' : false
    }

    const source = roster?.sources.find(candidate => machineOrderKey(candidate.connectionId) === key)

    return source && !source.reachable && source.error !== 'connect-on-demand' && !source.needsSignIn ? 'other' : false
  }
}
