import type { ModelOptionProvider } from '@hermes/shared'

const ENV_KEY_PROVIDER_ALIASES: Readonly<Record<string, readonly string[]>> = {
  GEMINI_API_KEY: ['gemini', 'google', 'google-ai-studio'],
  GOOGLE_API_KEY: ['gemini', 'google', 'google-ai-studio'],
  OPENAI_API_KEY: ['openai-api', 'openai']
}

/** Candidate provider slugs/identities derived from a saved API-key env var and display label. */
export function onboardingApiKeySlugCandidates(envKey: string, label: string): string[] {
  return [
    ...(ENV_KEY_PROVIDER_ALIASES[envKey] ?? []),
    envKey.replace(/_API_KEY$/, '').toLowerCase(),
    envKey.toLowerCase(),
    label.toLowerCase()
  ]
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
