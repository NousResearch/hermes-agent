import { AlertTriangle, RefreshCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

interface ThreadTranscriptErrorFallbackProps {
  error: Error
  reset: () => void
  componentStack?: string | null
}

/** The fallback for a crash inside the transcript.
 *
 *  The root boundary's fallback takes over the whole window, so a race that
 *  hits the transcript while the user is scrolling blanks the entire
 *  interface for a moment. A boundary around the transcript keeps the blast
 *  radius to the transcript itself: the sidebar, the composer and the rest
 *  of the interface stay on screen.
 *
 *  The recovery is automatic, so this is deliberately quiet — a short notice
 *  in the transcript's own space rather than a full-screen page.
 */
export function ThreadTranscriptErrorFallback({ error, reset, componentStack }: ThreadTranscriptErrorFallbackProps) {
  const { t } = useI18n()

  return (
    <div
      className="flex min-h-0 flex-1 items-center justify-center px-6 py-10"
      data-slot="thread-transcript-error-fallback"
    >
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
