import { useStore } from '@nanostores/react'

import { useSessionView } from '@/app/chat/session-view'
import { SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { StopReceipt } from '@/store/subagents'
import { openSessionInNewWindow } from '@/store/windows'

import { stopReceiptDetail } from './delegate-model'

export interface StoppedChild {
  cleanupPending?: boolean
  /** The child's own session id: where its recorded calls live. */
  sessionId?: string
  stopReceipt?: StopReceipt
  stopRequestedAt?: number
}

/** After a stop: what the child's tool calls did, from their recorded outcomes. Never offers a replay. */
export function stopSettledText(child: StoppedChild, agents: ReturnType<typeof useI18n>['t']['agents']): string[] {
  const receipt = child.stopReceipt

  if (!receipt) {
    return child.cleanupPending && !child.stopRequestedAt ? [agents.stopLeftRunning] : []
  }

  return [
    agents.stopReceipt(receipt.succeeded, receipt.failed, receipt.skipped, receipt.unknown),
    ...stopReceiptDetail(receipt, agents),
    ...(receipt.omitted ? [agents.stopCallsOmitted(receipt.omitted, receipt.calls.length)] : [])
  ]
}

/**
 * A settled stopped child's receipt and its "Open its recorded calls" control. Shared by the
 * transcript's delegate card and the composer's task panel (the only one Simple mode shows).
 */
export function StopReceiptBlock({ child, className }: { child: StoppedChild; className?: string }) {
  const parentSessionId = useStore(useSessionView().$storedId)
  const { t } = useI18n()
  const lines = stopSettledText(child, t.agents)
  const { sessionId } = child

  if (lines.length === 0) {
    return null
  }

  return (
    <div className={cn('min-w-0 max-w-full', className)} data-slot="delegate-stop-receipt">
      {lines.map(line => (
        <p
          className={cn(SCAFFOLD_LABEL_CLASS, 'text-(--conversation-scaffold-meta)')}
          data-selectable-text="true"
          key={line}
        >
          {line}
        </p>
      ))}
      {sessionId ? (
        <button
          className={cn(
            SCAFFOLD_LABEL_CLASS,
            'text-left underline-offset-2 hover:text-foreground hover:underline focus-visible:text-foreground'
          )}
          data-slot="delegate-stop-evidence"
          onClick={() => void openSessionInNewWindow(sessionId, { watch: true, parentSessionId })}
          type="button"
        >
          {t.agents.stopReceiptEvidence}
        </button>
      ) : null}
    </div>
  )
}
