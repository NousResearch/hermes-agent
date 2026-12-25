import type { ModelOptionProvider } from '@hermes/shared'
import { useCallback, useRef, useState } from 'react'

import { getGlobalModelOptions } from '@/hermes'
import type { ProfileScope } from '@/hermes'

/**
 * The Models page's provider list. Page actions can overlap its requests, so a response is shown only when it
 * knows more than what is already there. `error` covers this list alone; the page keeps its other errors.
 */
export function useModelCatalog(scopeProfile: ProfileScope | undefined, profileEpoch: { current: number }) {
  const [providers, setProviders] = useState<ModelOptionProvider[]>([])
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<unknown>(null)
  // Moments on one counter, so a request can tell what happened after it started.
  const clock = useRef(0)
  const last = useRef({ cachedStart: 0, keySaved: 0, liveShown: 0, liveStart: 0 })

  /** Fetch the normal list, where only the current provider is checked. The caller shows it once it has the rest. */
  const load = useCallback(async () => {
    const start = ++clock.current
    setError(null)
    const [result] = await Promise.allSettled([getGlobalModelOptions(undefined, scopeProfile)])

    const show = () => {
      // A live list that arrived meanwhile is newer than the cached models in this one.
      if (last.current.liveShown > start || last.current.cachedStart > start) {
        return
      }

      if (result.status === 'rejected') {
        setError(result.reason)

        return
      }

      last.current.cachedStart = start
      setProviders(result.value.providers || [])
    }

    return { options: result.status === 'fulfilled' ? result.value : null, show }
  }, [scopeProfile])

  /** Ask every configured provider for its current models and show the answer. */
  const discover = useCallback(async () => {
    const epoch = profileEpoch.current
    let start = 0
    let rows: ModelOptionProvider[] | undefined

    // A list requested before a key was saved lacks that provider's models, so ask again.
    do {
      start = ++clock.current
      rows = (await getGlobalModelOptions({ refresh: true }, scopeProfile)).providers
    } while (profileEpoch.current === epoch && last.current.keySaved > start)

    if (profileEpoch.current === epoch && last.current.liveStart < start) {
      last.current.liveStart = start
      last.current.liveShown = ++clock.current
      setProviders(rows || [])
      setError(null)
    }
  }, [profileEpoch, scopeProfile])

  /** `discover` for the Refresh models button, with progress and errors. */
  const refresh = useCallback(async () => {
    const epoch = profileEpoch.current
    setRefreshing(true)
    setError(null)

    try {
      await discover()
    } catch (err) {
      if (profileEpoch.current === epoch) {
        setError(err)
      }
    } finally {
      if (profileEpoch.current === epoch) {
        setRefreshing(false)
      }
    }
  }, [discover, profileEpoch])

  const keySaved = useCallback(() => {
    last.current.keySaved = ++clock.current
  }, [])

  const cancelRefresh = useCallback(() => setRefreshing(false), [])

  return { cancelRefresh, discover, error, keySaved, load, providers, refresh, refreshing }
}
