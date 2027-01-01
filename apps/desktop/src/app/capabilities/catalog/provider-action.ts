import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { capabilityScoped, type ProfileScope, profileScopeKey } from '@/api/client'
import { confirmProvider, reviewProvider } from '@/api/skill-catalog'
import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import { $providerActions, type ProviderAction, providerActionKey } from '@/store/provider-actions'
import type { CatalogAction, CatalogOperation } from '@/types/skill-catalog'

import type { CatalogEntry } from './catalog-data'
import { PROVIDER_CATALOG_KEY } from './provider-catalog'

export function useProviderAction(profile: ProfileScope) {
  const pin = capabilityScoped(profile)
  const scope = profileScopeKey(pin)
  const [view] = useState(() => Symbol())
  const [identifier, select] = useState<string | null>(null)
  const saved = useStore($providerActions)
  const selected = identifier ? saved[providerActionKey(scope, identifier)] : null
  const state = selected?.view === view ? selected : null

  // Navigation can unmount the catalog without closing its dialog. Only a busy
  // confirmation needs to stay available to a returning view.
  useEffect(
    () => () => {
      for (const [key, item] of Object.entries($providerActions.get())) {
        if (item?.view === view) {
          $providerActions.setKey(key, item.busy && item.review ? { ...item, view: undefined } : undefined)
        }
      }
    },
    [view]
  )

  const settleConfirm = (next: ProviderAction) => {
    const key = providerActionKey(scope, next.identifier)
    const owner = $providerActions.get()[key]?.view

    if (owner) {
      $providerActions.setKey(key, { ...next, view: owner })
    } else if (next.uncertain || next.operation?.state === 'pending' || next.operation?.state === 'unknown') {
      // Preserve the scoped outcome, never the abandoned review or its token.
      $providerActions.setKey(key, { ...next, review: undefined, view: undefined })
    } else {
      $providerActions.setKey(key, undefined)
    }
  }

  const refresh = () => {
    for (const key of ['skills-list', 'official-skills', 'skill-hub-sources', PROVIDER_CATALOG_KEY]) {
      void queryClient.invalidateQueries({ queryKey: [key] })
    }

    invalidateSlashCompletions()
  }

  // A reply belongs to the captured scope and operation, even after its view unmounts.
  const acceptOperation = (previous: ProviderAction, next: CatalogOperation) => {
    if (
      next.identifier !== previous.identifier ||
      next.action !== previous.action ||
      (previous.operation && next.operation_id !== previous.operation.operation_id)
    ) {
      settleConfirm({ ...previous, busy: false, uncertain: true, error: 'invalid_response' })

      return
    }

    settleConfirm({ ...previous, operation: next, busy: false, uncertain: false, error: undefined })
    refresh()
  }

  // Every action, including resuming a pending or unknown outcome, starts from a fresh provider
  // review: the provider binds that review to its own pending operation. Nothing replays a token.
  const review = async (target: string, action: CatalogAction, version?: string | null) => {
    if (state?.busy) {
      return
    }
    const key = providerActionKey(scope, target)
    const previous = $providerActions.get()[key]

    select(target)

    if (previous?.busy) {
      if (!previous.view) {
        $providerActions.setKey(key, { ...previous, view })
      }

      return
    }

    const request = { identifier: target, action, busy: true, view }
    $providerActions.setKey(key, request)

    // Unlike a confirm, a review can be abandoned and replaced before it returns.
    const finish = (result: Partial<ProviderAction>) => {
      if ($providerActions.get()[key] === request) {
        $providerActions.setKey(key, { ...request, busy: false, ...result })
      }
    }

    try {
      const next = await reviewProvider(pin, target, action, version || undefined)

      if (next.identifier !== target || next.action !== action) {
        throw new Error('invalid_response')
      }

      finish({ review: next })
    } catch (error) {
      finish({ error: String(error) })
    }
  }

  const begin = (entry: CatalogEntry, action: CatalogAction) =>
    review(entry.identifier, action, action === 'update' ? entry.management?.latest_version : entry.version)

  const confirm = async (acknowledgements: string[]) => {
    const snapshot = state && $providerActions.get()[providerActionKey(scope, state.identifier)]

    if (!snapshot?.review || snapshot !== state || snapshot.busy || snapshot.operation || snapshot.uncertain) {
      return
    }
    const confirming = { ...snapshot, busy: true, error: undefined }
    $providerActions.setKey(providerActionKey(scope, snapshot.identifier), confirming)

    try {
      const result = await confirmProvider(pin, snapshot.review, acknowledgements)

      if ('error' in result) {
        throw new Error(JSON.stringify(result.error))
      }
      acceptOperation(confirming, result)
    } catch (error) {
      const message = String(error)
      const needsReview =
        /review_changed|review_expired|ownership_conflict|policy_denied|permission_denied|consent_required/.test(
          message
        )
      settleConfirm({
        ...confirming,
        busy: false,
        review: needsReview ? undefined : snapshot.review,
        uncertain: !needsReview,
        error: message
      })

      // An unknown outcome may still have changed files: show the inventory as it now is.
      if (!needsReview) {
        refresh()
      }
    }
  }

  const resume = async () => {
    if (!state || state.busy) {
      return
    }
    refresh()
    await review(state.identifier, state.action, state.review?.version)
  }

  const close = () => {
    if (!state) {
      return
    }
    const key = providerActionKey(scope, state.identifier)

    if (state.busy || $providerActions.get()[key] !== state) {
      return
    }
    $providerActions.setKey(key, undefined)
    select(null)
  }

  return { state, begin, confirm, resume, close }
}
