import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { getHermesConfigSchema, saveHermesConfigRecord } from '@/hermes'
import { desktopMetricsEnabledFor, recordSettingsSaved } from '@/store/desktop-metrics'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigKey, useHermesConfigRecord } from '../hooks/use-config-record'
import { getNested, setNested } from '../settings/helpers'

import type { AgentRouteOwner } from './data'

/** One value this page writes the moment it is picked. Scalars only: a failed save compares the
 *  cached value with `Object.is` to tell whether a later pick has replaced it. */
export interface ConfigFieldWrite {
  key: string
  value: boolean | string
}

const applyWrites = (record: HermesConfigRecord, writes: readonly ConfigFieldWrite[]): HermesConfigRecord =>
  writes.reduce<HermesConfigRecord>((current, write) => setNested(current, write.key, write.value), record)

/** Put back `before`'s value for each written key that still holds this save's value. A key a later
 *  pick has changed since is left alone. */
const revertWrites = (
  current: HermesConfigRecord,
  writes: readonly ConfigFieldWrite[],
  before: HermesConfigRecord
): HermesConfigRecord =>
  writes.reduce<HermesConfigRecord>(
    (record, write) =>
      Object.is(getNested(record, write.key), write.value)
        ? setNested(record, write.key, getNested(before, write.key))
        : record,
    current
  )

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

    recordSettingsSaved(applyWrites({}, writes), fields, owner.profile)
  } catch {
    // An uncounted edit is the only loss.
  }
}

/** Save-on-change against the owner's own config record: the cache carries the new value at once, a
 *  failure puts back only the keys this save wrote, and the caller decides what to say. Choice sheets
 *  and collection switches both write through this, so a revert is the same operation everywhere. */
export function useConfigFieldSave(owner: AgentRouteOwner) {
  const config = useHermesConfigRecord(owner)
  const client = useQueryClient()
  const key = hermesConfigKey(owner)

  const saveFields = useCallback(
    async (writes: readonly ConfigFieldWrite[]) => {
      const loaded = client.getQueryData<HermesConfigRecord>(key)

      if (!loaded) {
        throw new Error('The agent config is still loading.')
      }

      await client.cancelQueries({ queryKey: key, exact: true })

      // Read the cache again after the await: another pick may have painted over it meanwhile.
      const before = client.getQueryData<HermesConfigRecord>(key) ?? loaded
      const next = applyWrites(before, writes)
      client.setQueryData<HermesConfigRecord>(key, next)

      try {
        // PUT /api/config deep-merges onto disk, so send only the picked keys. The cache holds the
        // default-filled record from when the page loaded: sending it whole would write back every
        // key another surface (CLI, another window, a phone) changed since then (#95460).
        await saveHermesConfigRecord(applyWrites({}, writes), owner)
      } catch (error) {
        client.setQueryData<HermesConfigRecord>(key, current => current && revertWrites(current, writes, before))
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
