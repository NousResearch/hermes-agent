import { memo, useCallback, useState } from 'react'

import { StatusControlRow } from '@/components/chat/status-control-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { useI18n } from '@/i18n'
import {
  runSessionControlAction,
  type SessionControlAction,
  type SessionControlActionArgs,
  type SessionControlHeartbeat
} from '@/store/session-control'

import { type ControlAction, ControlActionButtons, ControlActionMenuItems } from './session-control-actions'
import {
  type ConfirmState,
  controlFailureMessage,
  formatCountdown,
  formatHeartbeatInterval,
  useCountdownClock
} from './session-control-utils'

interface HeartbeatSectionProps {
  heartbeat: SessionControlHeartbeat
  sessionId: string
  pendingAction: SessionControlAction | null
  onFeedback: (error: string | null, success: string | null) => void
}


export const SessionControlHeartbeatSection = memo(function SessionControlHeartbeatSection({
  heartbeat,
  sessionId,
  pendingAction,
  onFeedback
}: HeartbeatSectionProps) {
  const { t } = useI18n()
  const s = t.statusStack
  const ctrl = s.control

  const [confirmState, setConfirmState] = useState<ConfirmState | null>(null)
  const isBusy = Boolean(pendingAction)

  const handleAction = useCallback(
    async (action: SessionControlAction, args?: SessionControlActionArgs): Promise<boolean> => {
      onFeedback(null, null)

      try {
        await runSessionControlAction(sessionId, action, args)
        onFeedback(null, ctrl.actionSucceeded)

        return true
      } catch (err) {
        onFeedback(controlFailureMessage(ctrl, err), null)

        return false
      }
    },
    [sessionId, onFeedback, ctrl]
  )

  const stateLabel = heartbeat.status === 'paused' ? ctrl.heartbeatPaused : ctrl.heartbeatActive
  const now = useCountdownClock(heartbeat.status === 'active')
  const intervalLabel = formatHeartbeatInterval(heartbeat.interval_seconds, t)
  const nextDueTimestamp = (heartbeat.last_fired_at || heartbeat.created_at) + heartbeat.interval_seconds
  const nextDueMs = nextDueTimestamp > 1e11 ? nextDueTimestamp : nextDueTimestamp * 1_000
  const isDue = heartbeat.status === 'active' && nextDueMs <= now

  const nextRunLabel =
    heartbeat.status === 'active'
      ? ` · ${isDue ? ctrl.dueWaitingForIdle : ctrl.heartbeatNext(formatCountdown(nextDueTimestamp, now))}`
      : ''

  const iconClass = heartbeat.status === 'paused' ? 'text-ds-danger' : isDue ? 'text-ds-warning' : 'text-ds-success'

  const headerLabel = `${stateLabel} · ${intervalLabel}${nextRunLabel}`

  const confirmClearHeartbeat = () => {
    setConfirmState({
      title: ctrl.clearHeartbeatConfirmTitle,
      description: ctrl.clearHeartbeatConfirmBody,
      destructive: true,
      confirmLabel: ctrl.clearHeartbeat,
      onConfirm: async () => {
        await handleAction('heartbeat.clear')
      }
    })
  }

  const actions: ControlAction[] = [
    heartbeat.status === 'paused'
      ? { icon: 'play', label: ctrl.resumeHeartbeat, run: () => void handleAction('heartbeat.resume') }
      : { icon: 'debug-pause', label: ctrl.pauseHeartbeat, run: () => void handleAction('heartbeat.pause') },
    { icon: 'trash', label: ctrl.clearHeartbeat, run: confirmClearHeartbeat, destructive: true }
  ]

  return (
    <>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <div data-slot="session-control-heartbeat">
            <StatusSection
              accessory={<ControlActionButtons actions={actions} disabled={isBusy} label={ctrl.heartbeatActions} />}
              defaultCollapsed={true}
              icon={<Codicon className={iconClass} name="pulse" size="0.8rem" />}
              label={headerLabel}
            >
              <div>
                <StatusControlRow className="text-[0.73rem] leading-4 text-foreground/92 break-words" copyText={heartbeat.prompt} icon="bell">
                  {heartbeat.prompt}
                </StatusControlRow>
                <StatusControlRow icon="history">{ctrl.heartbeatFiredCount(heartbeat.fire_count)}</StatusControlRow>
              </div>
            </StatusSection>
          </div>
        </ContextMenuTrigger>
        <ContextMenuContent className="w-44">
          <ControlActionMenuItems actions={actions} disabled={isBusy} />
        </ContextMenuContent>
      </ContextMenu>

      {confirmState && (
        <ConfirmDialog
          cancelLabel={t.common.cancel}
          confirmLabel={confirmState.confirmLabel}
          description={confirmState.description}
          destructive={confirmState.destructive}
          onClose={() => setConfirmState(null)}
          onConfirm={confirmState.onConfirm}
          open={Boolean(confirmState)}
          title={confirmState.title}
        />
      )}
    </>
  )
})
