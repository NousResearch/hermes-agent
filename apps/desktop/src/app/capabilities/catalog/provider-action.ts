import { useStore } from '@nanostores/react'
import { useState } from 'react'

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
  const [identifier, select] = useState<string | null>(null)
  const saved = useStore($providerActions)
  const state = identifier ? saved[providerActionKey(scope, identifier)] ?? null : null

  const save = (next: ProviderAction) => $providerActions.setKey(providerActionKey(scope, next.identifier), next)

  const refresh = () => {
    for (const key of ['skills-list', 'official-skills', 'skill-hub-sources', PROVIDER_CATALOG_KEY]) {
      void queryClient.invalidateQueries({ queryKey: [key] })
    }

    invalidateSlashCompletions()
  }

  // A reply belongs to the captured scope and operation, even after its view unmounts.
  const acceptOperation = (previous: ProviderAction, next: CatalogOperation) => {
    if (next.identifier === previous.identifier && next.action === previous.action && (!previous.operation || next.operation_id === previous.operation.operation_id)) { save({ ...previous, operation: next, busy: false, uncertain: false, error: undefined }) }
    else { save({ ...previous, busy: false, uncertain: true, error: 'invalid_response' });

 return }

    refresh()
  }

  // Every action, including resuming a pending or unknown outcome, starts from a fresh provider
  // review: the provider binds that review to its own pending operation. Nothing replays a token.
  const review = async (target: string, action: CatalogAction, version?: string | null) => {
    if (state?.busy) { return }
    const previous = $providerActions.get()[providerActionKey(scope, target)]
    select(target)

    if (previous?.busy) { return }

    save({ identifier: target, action, busy: true })

    try {
      const next = await reviewProvider(pin, target, action, version || undefined)

      if (next.identifier !== target || next.action !== action) { throw new Error('invalid_response') }

      save({ identifier: target, action, busy: false, review: next })
    } catch (error) {
      save({ identifier: target, action, busy: false, error: String(error) })
    }
  }

  const begin = (entry: CatalogEntry, action: CatalogAction) =>
    review(entry.identifier, action, action === 'update' ? entry.management?.latest_version : entry.version)

  const confirm = async (acknowledgements: string[]) => {
    const snapshot = identifier ? $providerActions.get()[providerActionKey(scope, identifier)] : undefined

    if (!snapshot?.review || snapshot.busy) { return }
    const exactAcknowledgements = snapshot.acknowledgements ?? acknowledgements
    const confirming = { ...snapshot, acknowledgements: exactAcknowledgements, busy: true, error: undefined }
    save(confirming)

    try {
      const result = await confirmProvider(pin, snapshot.review, exactAcknowledgements)

      if ('error' in result) { throw new Error(JSON.stringify(result.error)) }
      acceptOperation(confirming, result)
    } catch (error) {
      const message = String(error)
      const needsReview = /review_changed|review_expired|ownership_conflict|policy_denied|permission_denied|consent_required/.test(message)
      save({ ...confirming, busy: false, review: needsReview ? undefined : snapshot.review, uncertain: !needsReview, error: message })

      // An unknown outcome may still have changed files: show the inventory as it now is.
      if (!needsReview) { refresh() }
    }
  }

  const resume = async () => {
    if (!state || state.busy) { return }
    refresh()
    await review(state.identifier, state.action, state.review?.version)
  }

  // Only an in-flight confirm outlives its dialog; reopening any settled or uncertain state
  // reviews afresh, so nothing else needs to be kept.
  const close = () => {
    if (state?.busy) { return }

    if (state) { $providerActions.setKey(providerActionKey(scope, state.identifier), undefined) }
    select(null)
  }

  return { state, begin, confirm, resume, close }
}
