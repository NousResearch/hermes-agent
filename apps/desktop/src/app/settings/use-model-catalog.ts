import type { ModelOptionProvider } from '@hermes/shared'
import { useCallback, useEffect, useRef, useState } from 'react'

import { getGlobalModelOptions, profileScopeKey } from '@/hermes'
import type { ProfileScope } from '@/hermes'

/**
 * The Models page's provider list. Page actions can overlap its requests, so a response is shown only when it
 * knows more than what is already there. `error` covers this list alone; the page keeps its other errors.
 */
export function useModelCatalog(
  scopeProfile: ProfileScope | undefined,
  profileEpoch: { current: number },
  invalidate?: () => void
) {
  const [providers, setProviders] = useState<ModelOptionProvider[]>([])
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<unknown>(null)
  // Moments on one counter, so a request can tell what happened after it started.
  const clock = useRef(0)
  const refreshingList = useRef<Promise<void> | null>(null)
  const last = useRef({ cachedStart: 0, keySaved: 0, liveShown: 0, liveStart: 0, rows: [] as ModelOptionProvider[] })

  /** Fetch the normal list, where only the current provider is checked. The caller shows it once it has the rest. */
  const load = useCallback(async () => {
    const start = ++clock.current
    setError(null)
    const [result] = await Promise.allSettled([getGlobalModelOptions(undefined, scopeProfile)])

    /** Returns the list now on the page, or null when it reported a failure instead. */
    return () => {
      // A live list that arrived meanwhile is newer than the cached models in this one.
      if (last.current.liveShown > start || last.current.cachedStart > start) {
        return last.current.rows
      }

      if (result.status === 'rejected') {
        setError(result.reason)

        return null
      }

      setError(null)
      last.current.cachedStart = start
      last.current.rows = result.value.providers || []
      setProviders(last.current.rows)

      return last.current.rows
    }
  }, [scopeProfile])

  /** Ask every configured provider for its current models and show the answer. */
  const discover = useCallback(async () => {
    const epoch = profileEpoch.current
    let start = 0
    let rows: ModelOptionProvider[] | undefined

    // Either answer can be obsolete after activation, including an auth
    // failure for the old key. Try again only if a new key actually landed.
    do {
      start = ++clock.current
      try {
        rows = (await getGlobalModelOptions({ refresh: true }, scopeProfile)).providers
      } catch (err) {
        if (last.current.liveStart > start || profileEpoch.current !== epoch) {
          return
        }
        if (last.current.keySaved <= start) {
          throw err
        }
      }
    } while (profileEpoch.current === epoch && last.current.keySaved > start)

    if (profileEpoch.current === epoch && last.current.liveStart < start) {
      last.current.liveStart = start
      last.current.liveShown = ++clock.current
      last.current.rows = rows || []
      setProviders(last.current.rows)
      setError(null)
    }
  }, [profileEpoch, scopeProfile])

  /** `discover` for the Refresh models button, with progress and errors. */
  const refresh = useCallback(async () => {
    const epoch = profileEpoch.current
    setRefreshing(true)
    setError(null)

    const task = discover()
    refreshingList.current = task
    try {
      await task
      if (profileEpoch.current === epoch) {
        invalidate?.()
      }
    } catch (err) {
      if (profileEpoch.current === epoch) {
        setError(err)
      }
    } finally {
      if (refreshingList.current === task) {
        refreshingList.current = null
        if (profileEpoch.current === epoch) {
          setRefreshing(false)
        }
      }
    }
  }, [discover, invalidate, profileEpoch])

  const keySaved = useCallback(() => {
    last.current.keySaved = ++clock.current
  }, [])

  // Activation needs a default model. If its own catalog failed, an already
  // running full refresh can still supply the new provider's first model.
  const pendingList = useCallback(async () => {
    const task = refreshingList.current
    return task
      ? task.then(
          () => last.current.rows,
          () => null
        )
      : null
  }, [])

  const cancelRefresh = useCallback(() => {
    refreshingList.current = null
    setRefreshing(false)
  }, [])

  // A pinned page changes scope without a gateway profile switch, so drop the old scope's requests here. Tied to
  // the scope alone: a language change also reloads the page, and must not drop a save or refresh in progress.
  const scopeKey = profileScopeKey(scopeProfile)
  useEffect(
    () => () => {
      profileEpoch.current += 1
      cancelRefresh()
    },
    [cancelRefresh, profileEpoch, scopeKey]
  )

  return { cancelRefresh, discover, error, keySaved, load, pendingList, providers, refresh, refreshing }
}
