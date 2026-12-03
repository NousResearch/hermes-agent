import { map } from 'nanostores'

import type { CatalogAction, CatalogOperation, CatalogReview } from '@/types/skill-catalog'

export interface ProviderAction {
  identifier: string
  action: CatalogAction
  review?: CatalogReview
  operation?: CatalogOperation
  busy: boolean
  uncertain?: boolean
  acknowledgements?: string[]
  error?: string
}

// Window-lifetime action state, never discovery data or disk-persisted tokens: a confirm in
// flight outlives its view and stays bound to its captured scope. The identifier includes the
// provider's owner-qualified source id.
export const $providerActions = map<Record<string, ProviderAction | undefined>>({})

export const providerActionKey = (scope: string, identifier: string) => JSON.stringify([scope, identifier])
