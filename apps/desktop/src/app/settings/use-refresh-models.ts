import type { ModelOptionsResult } from '@hermes/shared'
import { hashKey, type QueryKey, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { getGlobalModelOptions, type ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

// Every cached copy of a provider catalog: the pickers' own reads and the agent page's model sheet.
const CATALOG_ROOTS = new Set<unknown>(['model-options', 'agent-model-options'])

export function useInvalidateModelLists(own = '') {
  const queryClient = useQueryClient()

  return useCallback(() => {
    void queryClient.invalidateQueries({
      predicate: query => CATALOG_ROOTS.has(query.queryKey[0]) && query.queryHash !== own
    })
  }, [own, queryClient])
}

/**
 * The composer menu's "Refresh models" for a Settings model list: the backend drops its hour-long
 * model-id cache and asks each provider again, so a short built-in list becomes the provider's real
 * one and a model released today appears. `apply` receives the fresh catalog, unless `epoch` moved
 * on meanwhile (the page switched agents); `ownKey` names the query `apply` writes to, which is then
 * the one copy not read again.
 */
export function useRefreshModels(
  scope: ProfileScope | undefined,
  apply: (options: ModelOptionsResult) => void,
  { epoch, ownKey }: { epoch?: { readonly current: number }; ownKey?: QueryKey } = {}
): () => Promise<void> {
  const { t } = useI18n()
  const queryClient = useQueryClient()
  const failed = t.settings.model.loadFailed
  const own = ownKey ? hashKey(ownKey) : ''
  const invalidate = useInvalidateModelLists(own)

  return useCallback(async () => {
    const asked = epoch?.current

    try {
      const options = await getGlobalModelOptions({ refresh: true }, scope)
      // An older read of the same list must not answer after this one.
      await queryClient.cancelQueries({ predicate: query => query.queryHash === own })

      if (epoch?.current !== asked) {
        return
      }

      apply(options)
      invalidate()
    } catch (err) {
      notifyError(err, failed)
    }
  }, [apply, epoch, failed, invalidate, own, queryClient, scope])
}
