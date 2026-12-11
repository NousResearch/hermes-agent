import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { createContext } from 'react'

import { getHermesConfig } from '@/api/config'
import { useSessionView } from '@/app/chat/session-view'
import { queryClient } from '@/lib/query-client'
import { busyInputOwnerKey } from '@/store/busy-input-mode'
import { $activeConnectionId } from '@/store/connections'
import {
  $cronSessions, $messagingSessions, $sessionOwnerHintsVersion, $sessions, $unlistedSessionOwnerRows,
  knownSessionOwner, ownerLookupSessionRows
} from '@/store/session'
import { $sessionTiles, sessionTileOwnerRoute } from '@/store/session-states'

// Markdown outside a rendered session (e.g. a foreign room preview) has no owner.
export const ProseFenceRescueContext = createContext(true)

export function useSessionProseFenceRescue(): boolean {
  const storedId = useStore(useSessionView().$transcriptStoredId)
  const activeConnectionId = useStore($activeConnectionId)
  useStore($sessionTiles)
  useStore($sessions)
  useStore($cronSessions)
  useStore($messagingSessions)
  useStore($unlistedSessionOwnerRows)
  useStore($sessionOwnerHintsVersion)
  const route = storedId && (sessionTileOwnerRoute(storedId) ?? knownSessionOwner(ownerLookupSessionRows(), storedId))
  const connectionId = route && typeof route === 'object' ? route.connectionId : activeConnectionId
  const profile = route && typeof route === 'object' ? route.targetProfile || route.profile : route
  const owner = connectionId && profile ? busyInputOwnerKey(connectionId, profile) : null
  // Query results, including late replies, belong only to the requested pair.
  const result = useQuery({
    queryKey: ['prose-fence-rescue', owner],
    enabled: owner !== null,
    queryFn: async () => (await getHermesConfig({ connectionId, profile })).display?.rescue_prose_fences !== false
  }, queryClient)

  return result.data !== false
}
