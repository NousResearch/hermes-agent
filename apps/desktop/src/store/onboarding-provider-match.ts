import type { ModelOptionProvider } from '@hermes/shared'

/** Candidate provider slugs/identities derived from a saved API-key env var, label, and optional provider id. */
export function onboardingApiKeySlugCandidates(envKey: string, label: string, providerId?: string): string[] {
  const candidates = [providerId ?? '', envKey.replace(/_API_KEY$/, ''), envKey, label]
  const seen = new Set<string>()
  const out: string[] = []

  for (const raw of candidates) {
    const normalized = raw.trim().toLowerCase()

    if (!normalized || seen.has(normalized)) {
      continue
    }

    seen.add(normalized)
    out.push(normalized)
  }

  return out
}

/** Match the newly connected provider row by slug, alias, or key_env (falling back to the first row). */
export function matchOnboardingProvider(
  providers: readonly ModelOptionProvider[],
  preferredSlugs: readonly string[]
): ModelOptionProvider {
  const lower = preferredSlugs.map(slug => slug.toLowerCase())

  return (
    providers.find(provider => {
      const identities = [provider.slug, provider.key_env ?? '', ...(provider.aliases ?? [])]
        .filter(Boolean)
        .map(value => String(value).toLowerCase())

      return identities.some(identity => lower.includes(identity))
    }) ?? providers[0]
  )
}
