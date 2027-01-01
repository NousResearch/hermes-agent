import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { isCodeSkewRestartRequired } from '@/lib/code-skew-error'
import { Loader2 } from '@/lib/icons'
import { readableError } from '@/store/notifications'

export function modelErrorMessage(err: unknown, fallback: string, restartRequired: string): string {
  return isCodeSkewRestartRequired(err) ? restartRequired : readableError(err, fallback).message
}

interface ModelErrorNoticeProps {
  catalogError: unknown
  onRestart: () => void
  pageError: string
  pageNeedsRestart: boolean
  restarting: boolean
}

/** The page's own error and the model list's. Either can stand alone, so retrying one never hides the other. */
export function ModelErrorNotice({
  catalogError,
  onRestart,
  pageError,
  pageNeedsRestart,
  restarting
}: ModelErrorNoticeProps) {
  const { t } = useI18n()
  const m = t.settings.model
  const messages = new Set(pageError ? [pageError] : [])

  if (catalogError) {
    messages.add(modelErrorMessage(catalogError, m.loadFailed, m.restartRequired))
  }

  if (messages.size === 0) {
    return null
  }

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-destructive">
      {[...messages].map(message => (
        <span key={message}>{message}</span>
      ))}
      {((pageError && pageNeedsRestart) || isCodeSkewRestartRequired(catalogError)) && (
        <Button disabled={restarting} onClick={onRestart} size="sm" variant="textStrong">
          {restarting && <Loader2 className="size-3.5 animate-spin" />}
          {restarting ? m.restartingBackend : m.restartBackend}
        </Button>
      )}
    </div>
  )
}
