import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { normalizeProfileKey } from './profile'

interface AgentRoute {
  connectionId?: string | null
  profile?: string | null
  targetProfile?: string | null
}

/** One agent on one machine, as a comparable key. */
export const agentKey = ({ connectionId, profile, targetProfile }: AgentRoute): string =>
  `${connectionId?.trim() || LOCAL_CONNECTION_ID}::${normalizeProfileKey(targetProfile ?? profile)}`
