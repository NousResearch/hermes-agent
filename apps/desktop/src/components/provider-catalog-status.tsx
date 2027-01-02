import type { ModelOptionProvider } from '@hermes/shared'

import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

interface ProviderCatalogStatusProps {
  className?: string
  provider: ModelOptionProvider
}

export function ProviderCatalogStatus({ className, provider }: ProviderCatalogStatusProps) {
  const { t } = useI18n()
  const status = provider.catalog_status

  if (!status) {
    return null
  }

  return (
    <div
      className={cn(
        'px-2 pb-1 text-xs leading-snug text-pretty whitespace-normal',
        status === 'fallback' ? 'text-ds-warning' : 'text-muted-foreground',
        className
      )}
      role="status"
    >
      <span className="sr-only">{provider.name} </span>
      {t.shell.modelMenu.catalogStatus[status]}
    </div>
  )
}
