import { useStore } from '@nanostores/react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { botRosterKey } from '@/plugins/hermes-bots/data'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { bumpBotOpenGeneration } from '@/plugins/hermes-bots/shared'
import { $openConnectionSockets } from '@/store/connection-sockets'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster, agentBackendProfile } from '@/store/fleet-roster'
import { $frontedChat, frontPane } from '@/store/fronted-chat'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { currentUserSessionOpen } from '@/store/session-open-intent'

import { $routeOverlayOpen, chatAddressFor, sessionRoute } from '../routes'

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
  const fronted = $frontedChat.get()

  // An open counts itself (and any other chat the user picks) before the page goes. A page that goes
  // without one was closed by the user: the chat they no longer wait for must not replace theirs.
  const opens = currentUserSessionOpen()

  const stopWaiting = $routeOverlayOpen.listen(covering => {
    if (!covering && currentUserSessionOpen() === opens) {
      bumpBotOpenGeneration()
    }
  })

  const opened = await openRosterBot(
    { name: owner.profile, connectionId: owner.connectionId, connectionLabel, targetProfile, sourceScoped: true },
    ...options
  ).finally(stopWaiting)

  if (!opened) {
    return false
  }

  const main = $selectedStoredSessionId.get()
  const chat = $openBotChat.get()?.openedSessionId
  const inMain = main === chat

  // A chat already loaded behind a full-screen page is brought to the front there without a route
  // change, so the page would keep covering it: go back to the chats.
  const covered = $routeOverlayOpen.get() && window.location.href === from

  if (covered) {
    navigate(main && inMain ? sessionRoute(main, { ...owner, targetProfile }) : chatAddressFor(main))
  } else {
    // The open left the page itself, to its chat in the main pane. Anything else on screen is where
    // the user went meanwhile: another page, the chats behind this one, another chat, a text field.
    const now = $frontedChat.get()
    const elsewhere = $routeOverlayOpen.get() || !inMain || (now !== fronted && now?.target !== 'main')

    if (elsewhere || isEditableTarget(document.activeElement)) {
      return true
    }
  }

  // Again now that the page is gone. A press or a key on it while the chat opened was not another chat.
  if (chat) {
    frontPane(inMain ? 'workspace' : `session-tile:${chat}`)
  }

  requestComposerFocus()

  return true
}

/** Whether this agent's chat is on its way: its Chat button waits. */
export function useAgentChatOpening({ connectionId, profile }: AgentRouteOwner): boolean {
  const key = botRosterKey({ connectionId, name: profile })

  return useStoreSelector($pendingBotOpen, pending => pending?.key === key)
}

/** Whether an agent's machine is offline: this window's own machine by its gateway, another by
 *  the roster's last reach, unless this window holds an open socket to it (the newer word). A machine
 *  the roster only wakes on demand, or one waiting on sign-in, is not offline. `'selected'` names
 *  this window's machine so Retry also re-dials it. */
export function useMachineOffline(): (connectionId: null | string) => 'other' | 'selected' | false {
  const roster = useStore($fleetRoster)
  const active = useStore($activeConnectionId)
  const gatewayState = useStore($gatewayState)
  const sockets = useStore($openConnectionSockets)

  return connectionId => {
    const key = machineOrderKey(connectionId)

    if (key === machineOrderKey(active)) {
      return gatewayState === 'closed' || gatewayState === 'error' ? 'selected' : false
    }

    if (sockets.has(key)) {
      return false
    }

    const source = roster?.sources.find(candidate => machineOrderKey(candidate.connectionId) === key)

    return source && !source.reachable && source.error !== 'connect-on-demand' && !source.needsSignIn ? 'other' : false
  }
}
