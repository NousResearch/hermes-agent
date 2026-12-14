import { useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { saveHermesConfigRecord } from '@/hermes'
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
