import { computed } from 'nanostores'

import { agentKey } from './agent-key'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  resolveNewChatOwnerRoute
} from './profile'
import { $connection } from './session'

/** The agent the next new chat's first message goes to. */
export const newChatAgentKey = (): string =>
  agentKey(resolveNewChatOwnerRoute() ?? { profile: $newChatProfile.get() ?? $activeGatewayProfile.get() })

/** `newChatAgentKey`, for a view that must notice the open new chat changing agent. Null until the
 *  window is connected: before that the profile is a guess. */
export const $newChatAgentKey = computed(
  [$newChatRoute, $newChatProfile, $newChatConnectionId, $activeGatewayProfile, $connection],
  (_route, _profile, _connectionId, _active, connection) => (connection ? newChatAgentKey() : null)
)
