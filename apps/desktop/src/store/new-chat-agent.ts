import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { computed } from 'nanostores'

import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from './profile'
import { $connection } from './session'

interface AgentRoute {
  connectionId?: string | null
  profile?: string | null
  targetProfile?: string | null
}

/** One agent on one machine, as a comparable key. */
export const agentKey = ({ connectionId, profile, targetProfile }: AgentRoute): string =>
  `${connectionId?.trim() || LOCAL_CONNECTION_ID}::${normalizeProfileKey(targetProfile ?? profile)}`

/** The agent the next new chat's first message goes to. */
export const newChatAgentKey = (): string =>
  agentKey(resolveNewChatOwnerRoute() ?? { profile: $newChatProfile.get() ?? $activeGatewayProfile.get() })

/** `newChatAgentKey`, for a view that must notice the open new chat changing agent. */
export const $newChatAgentKey = computed(
  [$newChatRoute, $newChatProfile, $newChatConnectionId, $activeGatewayProfile, $connection],
  newChatAgentKey
)
