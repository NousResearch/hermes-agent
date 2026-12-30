import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import { $savedMessagesEnabled, $savedMessagesVersion, readSavedMessages } from '@/store/saved-messages'

export function useSavedMessages(owner?: { connectionId?: string | null; profile?: string | null } | null) {
  const connectionId = owner?.connectionId
  const profile = owner?.profile

  const saved = useMemo(
    () =>
      computed([$savedMessagesEnabled, $savedMessagesVersion], enabled => {
        if (!enabled || !connectionId?.trim() || !profile?.trim()) {
          return null
        }
        const scope = { connectionId, profile }

        return { owner: scope, rows: readSavedMessages(scope) }
      }),
    [connectionId, profile]
  )

  return useStore(saved)
}
