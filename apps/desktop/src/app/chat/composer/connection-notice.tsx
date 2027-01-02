import { useStore } from '@nanostores/react'

import type { ChatSignIn } from '@/app/chat/connection-status'
import { useDelayedLoading } from '@/components/assistant-ui/thread/use-delayed-loading'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { AlertCircle, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $hermesStarting } from '@/store/boot'
import { $windowMachineUpdating } from '@/store/machine-updating'
import { $remoteLaunchActive } from '@/store/remote-launch'
import { $gatewayState } from '@/store/session'

import { useStartingText } from './hooks/use-starting-text'
import { SLOW_START_MS } from './portal/portal-placeholder'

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
  reconnecting = false,
  startsGateway = false
}: {
  historySignIn?: ChatSignIn
  machine: null | string
  /** The connection's own line when it has one (a failed resume is not always an
   *  unreachable machine); otherwise the machine-unreachable copy. */
  message?: null | string
  onRetry?: (() => void) | undefined
  /** A re-attach in progress on a reachable machine: calm, not an error. */
  reconnecting?: boolean
  /** *onRetry* starts the machine's stopped gateway. */
  startsGateway?: boolean
}) {
  const { t } = useI18n()
  const updating = useStore($windowMachineUpdating)

  // Its own update, not a fault: wait calmly, with no Retry or sign-in that could only be refused.
  if (updating && machine === updating.machine && !reconnecting) {
    return <ComposerConnectionNotice machine={null} message={t.boot.errors.machineUpdating(machine)} reconnecting />
  }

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
          {historySignIn
            ? t.boot.errors.signInAgain
            : startsGateway
              ? t.boot.errors.startStoppedGateway
              : t.desktop.resumeRetry}
        </Button>
      )}
    </div>
  )
}

/**
 * Calm status above the composer while Hermes is still starting and a text draft hides the
 * placeholder. Attachments alone leave the editor's placeholder visible, so they do not show it.
 * Stays mounted so the slow-start delay ticks from boot rather than resetting on the first keystroke.
 */
export function ComposerStartingNotice({ visible }: { visible: boolean }) {
  const { t } = useI18n()
  const startingText = useStartingText()
  const remoteActive = useStore($remoteLaunchActive)
  const gatewayState = useStore($gatewayState)
  const remoteLaunchActive = remoteActive && gatewayState !== 'open'
  const slowStart = useDelayedLoading(useStore($hermesStarting), SLOW_START_MS)

  if (!visible || (!slowStart && !remoteLaunchActive)) {
    return null
  }

  return (
    <ComposerConnectionNotice
      machine={null}
      message={remoteLaunchActive ? t.shell.gatewayMenu.connecting : startingText}
      reconnecting
    />
  )
}
