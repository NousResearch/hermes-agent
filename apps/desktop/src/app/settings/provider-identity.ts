import type { ModelOptionProvider } from '@hermes/shared'

export type CatalogProviderRow = Pick<ModelOptionProvider, 'slug'> &
  Partial<Pick<ModelOptionProvider, 'aliases' | 'api_url' | 'name'>>

/** Endpoint URL normalized for catalog and backend comparison: trimmed, no trailing slash, lower case. */
export function endpointKey(url: string | null | undefined): string {
  return url ? url.trim().replace(/\/+$/, '').toLowerCase() : ''
}

function uniqueMatch<T extends CatalogProviderRow>(matches: readonly T[], baseUrl?: string | null): T | undefined {
  if (matches.length === 1) {
    return matches[0]
  }

  if (matches.length > 1) {
    const endpoint = endpointKey(baseUrl)

    if (!endpoint) {
      return undefined
    }

    const byEndpoint = matches.filter(provider => endpointKey(provider.api_url) === endpoint)

    return byEndpoint.length === 1 ? byEndpoint[0] : undefined
  }

  return undefined
}

/**
 * Resolve a saved provider string to its catalog row without guessing across ambiguous names.
 * Precedence: exact slug -> case-insensitive slug -> exact alias -> case-insensitive alias ->
 * exact display name -> case-insensitive display name. Multi-row matches resolve only when
 * `baseUrl` uniquely identifies one candidate's `api_url`.
 */
export function resolveCatalogProvider<T extends CatalogProviderRow>(
  providers: readonly T[],
  savedProvider: string,
  baseUrl?: string | null
): T | undefined {
  if (!savedProvider) {
    return undefined
  }

  const lowered = savedProvider.toLowerCase()
  const rungs: ReadonlyArray<(provider: T) => boolean> = [
    provider => provider.slug === savedProvider,
    provider => provider.slug.toLowerCase() === lowered,
    provider => provider.aliases?.includes(savedProvider) ?? false,
    provider => provider.aliases?.some(alias => alias.toLowerCase() === lowered) ?? false,
    provider => provider.name === savedProvider,
    provider => provider.name?.toLowerCase() === lowered
  ]

  for (const matchesRung of rungs) {
    const matches = providers.filter(matchesRung)

    if (matches.length > 0) {
      return uniqueMatch(matches, baseUrl)
    }
  }

  return undefined
}

/** Keep a saved provider string visible in a Select using its already-resolved catalog row. */
export function providerSelectOptions(
  providers: readonly ModelOptionProvider[],
  currentProvider: string,
  resolved: ModelOptionProvider | undefined
): readonly ModelOptionProvider[] {
  if (!currentProvider || providers.some(provider => provider.slug === currentProvider)) {
    return providers
  }

  return [
    { name: resolved?.name ?? currentProvider, slug: currentProvider, models: resolved?.models ?? [] },
    ...providers
  ]
}
