import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useMemo } from 'react'

import { $apiRequestScope } from '@/api/client'
import { disconnectOAuthProvider, listOAuthProviders, type ProfileScope, profileScopeKey } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { $desktopOnboarding, startManualProviderOAuth } from '@/store/onboarding'
import type { OAuthProvider } from '@/types/hermes'

import type { ConnectorCardModel } from '../types'

import { CONNECTORS_QUERY_ROOT } from './keys'

/** A model provider shown on the Connections page as an app. Its sign-in is the Providers page's, so the
 *  account it adds is a model provider the model picker offers, not a hosted connector account. */
interface ProviderApp {
  /** `/api/providers/oauth` id. */
  provider: string
  /** The Connections taxonomy slug (`redesign/taxonomy.ts`, Model providers). */
  slug: string
  name: string
}

const PROVIDER_APPS: readonly ProviderApp[] = [
  {
    name: 'ChatGPT',
    provider: 'openai-codex',
    slug: 'chatgpt'
  }
]

const providerAppsQueryKey = (scope: ProfileScope) =>
  [CONNECTORS_QUERY_ROOT, profileScopeKey(scope), 'provider-apps'] as const

export interface ProviderAppsView {
  cards: ConnectorCardModel[]
  /** The last read failed, even over older data: the login state is unconfirmed (no count, no Disconnect). */
  failed: boolean
  /** The one agent and machine every read, sign-in and sign-out here targets, pinned when the page drew. */
  owner: ProfileScope
  /** Enabled and not answered yet, for a count that must wait. */
  pending: boolean
  refetch: () => void
  /** The provider rows behind `cards`, by provider id. */
  providers: ReadonlyMap<string, OAuthProvider>
}

/** The logged-in account's name for the drawer: its address when the backend knows one. */
export function providerAccountLabel(provider: OAuthProvider | undefined): string | undefined {
  return provider?.status?.email?.trim() || undefined
}

/** Hermes can clear this login from here: not a CLI-owned login, not an env key, not the default profile's. */
export function providerCanDisconnect(provider: OAuthProvider | undefined): boolean {
  if (!provider?.status?.logged_in) {
    return false
  }

  const { inherited, source } = provider.status

  return (provider.disconnectable ?? provider.flow !== 'external') && inherited !== true && source !== 'env_var'
}

export function providerAppCard(app: ProviderApp, provider: OAuthProvider | undefined): ConnectorCardModel {
  const connected = provider?.status?.logged_in === true
  const state = connected ? 'connected' : 'available'

  return {
    inCatalog: true,
    name: app.name,
    provider: app.provider,
    residency: 'hosted',
    slug: app.slug,
    state,
    stateWord: state,
    verb: connected ? undefined : 'connect',
    ways: {
      hosted: {
        accountLabel: providerAccountLabel(provider),
        accounts: [],
        connected,
        retiredAccounts: [],
        state,
        verb: connected ? undefined : 'connect'
      },
      local: null
    }
  }
}

/** A bare profile resolves its machine at call time: pin both halves from the render's request scope, so
 *  the account the drawer shows and the one Disconnect signs out are on the same machine across a switch.
 *  Pure on purpose (the compiler memoizes calls on their arguments, so no ambient atom read in here). */
function pinProviderOwner(scope: ProfileScope, connectionId: null | string, profile: null | string): ProfileScope {
  const own = scope && typeof scope === 'object' ? scope : { profile: scope }

  return {
    ...(own.authHost ? { authHost: true as const } : {}),
    connectionId: own.connectionId || connectionId,
    profile: own.profile || profile
  }
}

/** The provider apps for this profile, re-read when a sign-in the overlay ran for them closes. */
export function useProviderApps(scope: ProfileScope, enabled: boolean): ProviderAppsView {
  const request = useStore($apiRequestScope)

  const owner = useMemo(
    () => pinProviderOwner(scope, request.connectionId, request.profile),
    [scope, request.connectionId, request.profile]
  )

  // The app's one client, named so the count's hook (mounted beside the page) needs no provider.
  const query = useQuery(
    {
      enabled,
      networkMode: 'always',
      queryFn: () => listOAuthProviders(owner),
      queryKey: providerAppsQueryKey(owner),
      // The Providers page signs in and out through its own list: a page that opens re-reads.
      refetchOnMount: 'always',
      refetchOnReconnect: true
    },
    queryClient
  )

  const { refetch } = query

  useEffect(() => {
    let open = $desktopOnboarding.get().manual

    return $desktopOnboarding.listen(state => {
      if (open && !state.manual) {
        void queryClient.invalidateQueries({ queryKey: providerAppsQueryKey(owner) })
      }

      open = state.manual
    })
  }, [owner])

  return useMemo(() => {
    const rows = query.data?.providers ?? []
    const providers = new Map(rows.map(row => [row.id, row]))

    // An older backend that does not offer the provider shows no app for it.
    const cards = enabled
      ? PROVIDER_APPS.filter(app => providers.has(app.provider)).map(app =>
          providerAppCard(app, providers.get(app.provider))
        )
      : []

    return {
      cards,
      failed: enabled && query.isError,
      owner,
      pending: enabled && !query.data && !query.isError,
      providers,
      refetch: () => void refetch()
    }
  }, [enabled, owner, query.data, query.isError, refetch])
}

/** Connect opens the same sign-in the Providers page runs for this provider. */
export function startProviderAppSignIn(card: ConnectorCardModel, scope: ProfileScope): void {
  if (card.provider) {
    startManualProviderOAuth(card.provider, scope)
  }
}

export async function disconnectProviderApp(card: ConnectorCardModel, scope: ProfileScope): Promise<boolean> {
  if (!card.provider) {
    return false
  }

  const result = await disconnectOAuthProvider(card.provider, scope)
  void queryClient.invalidateQueries({ queryKey: providerAppsQueryKey(scope) })
  // The model picker caches its catalog per agent: drop the signed-out provider's models now.
  void queryClient.invalidateQueries({ queryKey: ['model-options'] })

  return result?.ok === true
}
