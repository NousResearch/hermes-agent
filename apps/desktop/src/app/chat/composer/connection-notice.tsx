import type { HistorySignIn } from '@/app/session/hooks/use-session-actions/transcript-reauth'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { AlertCircle, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'

/**
 * Compact status above the composer while this chat's machine cannot answer.
 * It never covers the transcript: the chat stays painted, the draft stays
 * editable, and only Send (and its controls) are held.
 */
export function ComposerConnectionNotice({
  historySignIn,
  machine,
  message,
  onRetry,
  reconnecting = false
}: {
  historySignIn?: HistorySignIn
  machine: null | string
  /** The connection's own line when it has one (a failed resume is not always an
   *  unreachable machine); otherwise the machine-unreachable copy. */
  message?: null | string
  onRetry?: (() => void) | undefined
  /** A re-attach in progress on a reachable machine: calm, not an error. */
  reconnecting?: boolean
}) {
  const { t } = useI18n()
  const retry = historySignIn?.signIn ?? onRetry

  return (
    <div
      className={cn(
        'flex min-w-0 max-w-full items-center gap-2 rounded-lg border border-border/65 bg-(--composer-fill) px-2.5 py-1 text-xs backdrop-blur-[0.75rem] [-webkit-backdrop-filter:blur(0.75rem)]',
        reconnecting ? 'text-muted-foreground' : 'text-destructive'
      )}
      data-slot="composer-connection-notice"
      data-state={reconnecting ? 'reconnecting' : 'failed'}
      role="status"
    >
      {reconnecting ? (
        <Loader2 aria-hidden="true" className="size-3.5 shrink-0 animate-spin" />
      ) : (
        <AlertCircle aria-hidden="true" className="size-3.5 shrink-0" />
      )}
      <span className="min-w-0 flex-1 text-pretty">
        {message || t.desktop.machineUnreachable(machine ?? '')}
        {!reconnecting && message !== t.desktop.chatUpdatesPaused && ` · ${t.desktop.chatUpdatesPaused}`}
      </span>
      {retry && (
        <Button
          className="h-6 shrink-0 px-2 text-xs"
          disabled={historySignIn?.pending}
          onClick={retry}
          size="sm"
          type="button"
          variant="outline"
        >
          {historySignIn ? t.boot.errors.signInAgain : t.desktop.resumeRetry}
        </Button>
      )}
    </div>
  )
}
