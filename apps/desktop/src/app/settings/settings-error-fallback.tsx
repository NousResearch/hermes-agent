import { AlertTriangle, RefreshCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

interface SettingsErrorFallbackProps {
  error: Error
  reset: () => void
  componentStack?: string | null
}

/** The fallback for a crash inside a settings section.
 *
 *  Without a boundary of its own, a crash in the settings page reaches the
 *  root boundary and takes the whole window over — including the sidebar the
 *  user needs to leave the page. A boundary here keeps the blast radius to
 *  the section that broke.
 */
export function SettingsErrorFallback({ error, reset, componentStack }: SettingsErrorFallbackProps) {
  const { t } = useI18n()

  return (
    <div className="px-2 py-6" data-slot="settings-error-fallback">
      <div className="flex max-w-md flex-col items-center gap-3 text-center">
        <AlertTriangle aria-hidden className="size-5 text-(--ui-warning, #d29922)" />
        <div className="space-y-1">
          <p className="text-sm font-medium text-(--ui-foreground)">{t.errors.boundaryTitle}</p>
          <p className="text-xs text-(--ui-muted-foreground)">{t.errors.boundaryDesc}</p>
        </div>
        <Button onClick={reset} size="sm" variant="outline">
          <RefreshCw aria-hidden className="size-3.5" />
          {t.common.retry}
        </Button>
        <details className="w-full text-left">
          <summary className="cursor-pointer text-xs text-(--ui-muted-foreground)">
            {t.errors.boundaryDetails}
          </summary>
          <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded border border-(--ui-border) bg-(--ui-muted) p-2 text-[11px] leading-relaxed text-(--ui-muted-foreground)">
            {error.message}
          </pre>
        </details>
        {componentStack ? (
          <details className="w-full text-left">
            <summary className="cursor-pointer text-xs text-(--ui-muted-foreground)">
              {t.errors.boundaryComponentStack}
            </summary>
            <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded border border-(--ui-border) bg-(--ui-muted) p-2 text-[11px] leading-relaxed text-(--ui-muted-foreground)">
              {componentStack}
            </pre>
          </details>
        ) : null}
      </div>
    </div>
  )
}
