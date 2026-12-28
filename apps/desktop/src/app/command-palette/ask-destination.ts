import { useStore } from '@nanostores/react'
import { useMemo } from 'react'
import { useLocation } from 'react-router'

import { defaultNewSessionTarget } from '@/app/session/new-session-route'
import type { SessionInfo } from '@/hermes'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import type { AskOwner } from '@/store/ask-hermes'
import { $hasMultipleConnections } from '@/store/connections'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { $activeGatewayProfile, defaultAgentDisplayName } from '@/store/profile'
import { $newSessionAgent, type NewSessionAgent } from '@/store/simplified-new-session'

import { agentMachine } from '../agent-settings/landing'
import { $frontWorkspaceAgent } from '../chat/sidebar/simplified-new-session-model'
import { agentKey, agentRowKey, type SimplifiedAgent, useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'
import { useRouteOverlayActive } from '../hooks/use-route-overlay-active'
import { $workspaceIsPage, SETTINGS_ROUTE } from '../routes'

const NO_SESSIONS: SessionInfo[] = []

type AgentRef = Pick<SimplifiedAgent, 'connectionId' | 'profile'>

const isLocal = (agent: Pick<NewSessionAgent, 'connectionId' | 'connectionKind'>) =>
  agent.connectionKind === 'local' || agentMachine(agent.connectionId) === 'local'

/** `ref` as the sidebar lists it, or under its own names while the roster does not list it. */
function listed(agents: readonly SimplifiedAgent[], ref: AgentRef): NewSessionAgent {
  return (
    agents.find(agent => agentRowKey(agent) === agentRowKey(ref)) ??
    agents.find(agent => agentKey(agent) === agentKey(ref)) ?? {
      ...ref,
      connectionId: ref.connectionId || null,
      gateway: ref.connectionId ?? '',
      label: defaultAgentDisplayName(ref.profile)
    }
  )
}

export interface AskDestination {
  /** Agent, and machine when it is not this device; undefined when there is only one to go to. */
  label?: string
  owner: AskOwner
}

/**
 * Who a question asked now goes to: the agent whose chat or page is on screen, else the agent New chat
 * starts from this screen. In front of a group chat both use the agent that chat names for its machine.
 */
export function useAskDestination(): AskDestination {
  const { agents, owner: windowConnection } = useSimplifiedAgents(NO_SESSIONS)
  const activeProfile = useStore($activeGatewayProfile)
  const chatOwner = useStore($focusedAgentOwner)
  const newChatAgent = useStore($newSessionAgent)
  const severalMachines = useStore($hasMultipleConnections)
  const workspaceAgent = useStore($frontWorkspaceAgent)
  const workspacePage = useStore($workspaceIsPage)
  const { pathname, search } = useLocation()
  const onPage = useRouteOverlayActive() || workspacePage

  // The shortcut's own fallback when no New-chat row can answer.
  const plain = () => {
    const target = defaultNewSessionTarget()

    return listed(
      agents,
      target
        ? { connectionId: target.route?.connectionId ?? null, profile: target.profile }
        : { connectionId: windowConnection, profile: activeProfile }
    )
  }

  const params = new URLSearchParams(pathname === SETTINGS_ROUTE ? search : '')
  const pageProfile = params.get('agentProfile')

  const agent =
    (pageProfile &&
      listed(agents, { connectionId: params.get('connection') || windowConnection, profile: pageProfile })) ||
    // New chat puts this first too. The published route is the target; the roster only names it.
    (workspaceAgent && { ...listed(agents, workspaceAgent), ...workspaceAgent }) ||
    (!onPage && chatOwner && listed(agents, chatOwner)) ||
    newChatAgent ||
    plain()

  const { connectionId, profile, targetProfile } = agent

  const label =
    agents.length > 1 || severalMachines || !isLocal(agent)
      ? qualifiedAgentLabel(agent.label, isLocal(agent) ? null : agent.gateway)
      : undefined

  return useMemo(
    () => ({ label, owner: { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) } }),
    [connectionId, label, profile, targetProfile]
  )
}
