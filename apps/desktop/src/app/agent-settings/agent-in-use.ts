import { useStore } from '@nanostores/react'

import type { SessionInfo } from '@/hermes'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { $activeConnectionId, $hasMultipleConnections } from '@/store/connections'
import { $activeGatewayProfile, defaultAgentDisplayName } from '@/store/profile'

import { agentKey, agentRowKey, useMachineLabel, useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'

const NO_SESSIONS: SessionInfo[] = []

/** The agent this window is on, under the name the sidebar gives it. Its machine is part of the name
 *  once there are several: every machine's default agent can be called "Hermes". */
export function useAgentInUse() {
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile) || 'default'
  const severalMachines = useStore($hasMultipleConnections)
  const { agents, owner: windowConnection } = useSimplifiedAgents(NO_SESSIONS)
  const machineLabel = useMachineLabel(windowConnection)
  const owner = { connectionId, profile }

  // Its own row first: an alias served by this profile has the same owner but another name.
  const listed =
    agents.find(agent => agentRowKey(agent) === agentRowKey(owner)) ??
    agents.find(agent => agentKey(agent) === agentKey(owner))

  return {
    label: qualifiedAgentLabel(
      listed?.label ?? defaultAgentDisplayName(profile),
      severalMachines ? (listed?.gateway ?? machineLabel(connectionId)) : null
    ),
    owner
  }
}
