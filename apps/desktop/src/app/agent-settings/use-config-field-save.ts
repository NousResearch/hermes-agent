import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { getHermesConfigSchema, saveHermesConfigRecord } from '@/hermes'
import { desktopMetricsEnabledFor, recordSettingsSaved } from '@/store/desktop-metrics'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigKey, useHermesConfigRecord } from '../hooks/use-config-record'
import { getNested, setNested } from '../settings/helpers'

import type { AgentRouteOwner } from './data'

/** One value this page writes the moment it is picked. */
export interface ConfigFieldWrite {
  key: string
  value: unknown
}

/** Counts a saved pick the way the full settings page counts the same edit (config-settings.tsx): only
 *  keys the owner's schema publishes go out. An edit of another agent than the one the statistics belong
 *  to is not counted: it would go out under the wrong agent's consent. Never awaited, so a slow or failed
 *  schema read cannot turn a finished save into an error. */
async function recordWrites(client: QueryClient, owner: AgentRouteOwner, writes: readonly ConfigFieldWrite[]) {
  if (!desktopMetricsEnabledFor(owner)) {
    return
  }

  try {
    const { fields } = await client.fetchQuery({
      queryKey: ['hermes-config-schema', owner.connectionId, owner.profile],
      queryFn: () => getHermesConfigSchema(owner),
      staleTime: 5 * 60 * 1000
    })

    // The window can move to another agent while the schema loads.
    if (!desktopMetricsEnabledFor(owner)) {
      return
    }

    recordSettingsSaved(
      writes.reduce<HermesConfigRecord>((patch, write) => setNested(patch, write.key, write.value), {}),
      fields,
      owner.profile
    )
  } catch {
    // An uncounted edit is the only loss.
  }
}

/** Save-on-change against the owner's own config record: the cache carries the new value at once, a
 *  failure puts the previous record back, and the caller decides what to say. Choice sheets and
 *  collection switches both write through this, so a revert is the same operation everywhere. */
export function useConfigFieldSave(owner: AgentRouteOwner) {
  const config = useHermesConfigRecord(owner)
  const client = useQueryClient()
  const key = hermesConfigKey(owner)

  const saveFields = useCallback(
    async (writes: readonly ConfigFieldWrite[]) => {
      const previous = client.getQueryData<HermesConfigRecord>(key)

      if (!previous) {
        throw new Error('The agent config is still loading.')
      }

      const next = writes.reduce<HermesConfigRecord>(
        (current, write) => setNested(current, write.key, write.value),
        previous
      )

      await client.cancelQueries({ queryKey: key, exact: true })
      client.setQueryData<HermesConfigRecord>(key, next)

      try {
        await saveHermesConfigRecord(next, owner)
      } catch (error) {
        client.setQueryData<HermesConfigRecord>(key, previous)
        throw error
      }

      void recordWrites(client, owner, writes)

      return next
    },
    [client, key, owner]
  )

  return {
    config,
    saveFields,
    get: (path: string) => getNested(config.data ?? {}, path)
  }
}
