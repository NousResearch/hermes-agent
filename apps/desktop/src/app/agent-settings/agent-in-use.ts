import { useStore } from '@nanostores/react'

import type { SessionInfo } from '@/hermes'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { $activeConnectionId, $hasMultipleConnections } from '@/store/connections'
import { $activeGatewayProfile, defaultAgentDisplayName } from '@/store/profile'

import { agentOwner, useSimplifiedAgents } from '../chat/sidebar/use-simplified-agents'

import { agentMachine } from './landing'

const NO_SESSIONS: SessionInfo[] = []

/** The agent this window is on, under the name the sidebar gives it. Its machine is part of the name
 *  once there are several: every machine's default agent can be called "Hermes". */
export function useAgentInUse() {
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile) || 'default'
  const severalMachines = useStore($hasMultipleConnections)
  const { agents } = useSimplifiedAgents(NO_SESSIONS)

  const listed = agents.find(agent => {
    const owner = agentOwner(agent)

    return owner.profile === profile && agentMachine(owner.connectionId) === agentMachine(connectionId)
  })

  return {
    label: qualifiedAgentLabel(
      listed?.label ?? defaultAgentDisplayName(profile),
      severalMachines ? listed?.gateway : null
    ),
    owner: { connectionId, profile }
  }
}
