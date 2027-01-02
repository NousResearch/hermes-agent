import type { ModelOptionProvider } from '@hermes/shared'

import { useI18n } from '@/i18n'
import { foldIncludes } from '@/lib/text'

/** Split before building favorites, current-model fallbacks, keyboard rows or custom slug targets.
 * An expired provider can have no models at all, but still needs a way back in. */
export function splitExpiredProviders(providers: readonly ModelOptionProvider[], query: string) {
  const available: ModelOptionProvider[] = []
  const expired: ModelOptionProvider[] = []
  for (const provider of providers) {
    if (provider.reauth_required !== true) {
      available.push(provider)
    } else if (!query || foldIncludes(`${provider.name} ${provider.slug} ${provider.models?.join(' ') ?? ''}`, query)) {
      expired.push(provider)
    }
  }
  return { available, expired }
}

export function ExpiredProviderLabel({ provider }: { provider: ModelOptionProvider }) {
  const { t } = useI18n()
  const email = typeof provider.reauth_email === 'string' ? provider.reauth_email : ''

  return (
    <>
      <span className="grid min-w-0 gap-0.5">
        <span className="truncate font-medium">{provider.name}</span>
        <span className="truncate text-xs text-muted-foreground" title={email}>
          <span className="text-ds-warning">{t.shell.modelMenu.sessionExpired}</span>
          {email && ` · ${email}`}
        </span>
      </span>
      <span className="ms-auto shrink-0 text-xs font-medium text-primary">{t.shell.modelMenu.poolUnavailable}</span>
    </>
  )
}
