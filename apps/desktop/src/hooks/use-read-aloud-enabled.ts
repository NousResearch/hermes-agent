import { useStore } from '@nanostores/react'

import { $apiRequestScope } from '@/api/client'
import { $readAloudOwners, type ReadAloudOwner, readAloudOwnerKey, readAloudValue } from '@/store/read-aloud'
import { $connection } from '@/store/session'
import { $autoSpeakReplies } from '@/store/voice-prefs'

/** "Read replies aloud" for one agent. Re-renders when that agent's switch, the machine
 *  default, or (for an unpinned owner) the window's active profile/connection changes. */
export function useReadAloudEnabled(owner?: ReadAloudOwner): boolean {
  const owners = useStore($readAloudOwners)
  const fallback = useStore($autoSpeakReplies)
  // Subscribed so an owner that means "the active one" follows a profile/connection switch.
  useStore($apiRequestScope)
  useStore($connection)

  return readAloudValue(
    readAloudOwnerKey({ connectionId: owner?.connectionId, profile: owner?.profile }),
    owners,
    fallback
  )
}
