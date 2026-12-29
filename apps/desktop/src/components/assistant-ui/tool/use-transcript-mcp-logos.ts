import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import { useSessionView } from '@/app/chat/session-view'
import {
  profileScopeForTranscriptSession,
  resolveActiveTranscriptSession
} from '@/app/contrib/hooks/use-background-sync'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $mcpServerLogosByOwner,
  EMPTY_LOGO_MAP,
  type McpServerLogoMap,
  mcpServerLogoOwnerKey
} from '@/store/mcp-server-logos'
import { $activeGatewayProfile } from '@/store/profile'
import { transcriptTailState } from '@/store/transcript-tail'

/** Select the MCP logo map belonging to this transcript's owning (connection, profile)
 *  rather than borrowing the ambient socket profile's map for routed chats or tiles. */
export function useTranscriptMcpServerLogos(): McpServerLogoMap {
  const { $runtimeId, $storedId, $transcriptStoredId } = useSessionView()
  const transcriptStoredId = useStoreSelector($transcriptStoredId ?? $storedId, id => id)
  const selectedStoredId = useStoreSelector($storedId, id => id)
  const runtimeId = useStoreSelector($runtimeId, id => id)
  const storedSessionId = transcriptStoredId ?? selectedStoredId
  const apiScope = useStore($apiRequestScope)
  const activeProfile = useStore($activeGatewayProfile)
  const byOwner = useStore($mcpServerLogosByOwner)

  return useMemo(() => {
    if (storedSessionId) {
      const owner = resolveActiveTranscriptSession(storedSessionId, runtimeId ?? '')

      if (owner) {
        const scope = profileScopeForTranscriptSession(owner)
        const connectionId = typeof scope === 'object' && scope ? scope.connectionId : owner.connection_id
        const profile = typeof scope === 'string' ? scope : (scope?.profile ?? owner.profile)
        const key = mcpServerLogoOwnerKey(connectionId ?? null, profile)

        return byOwner[key] ?? EMPTY_LOGO_MAP
      }

      const tailProfile = transcriptTailState(storedSessionId)?.profile

      if (tailProfile) {
        const key = mcpServerLogoOwnerKey(apiScope.connectionId, tailProfile)

        return byOwner[key] ?? EMPTY_LOGO_MAP
      }
    }

    const ambientKey = mcpServerLogoOwnerKey(apiScope.connectionId, activeProfile)

    return byOwner[ambientKey] ?? EMPTY_LOGO_MAP
  }, [activeProfile, apiScope.connectionId, byOwner, runtimeId, storedSessionId])
}
