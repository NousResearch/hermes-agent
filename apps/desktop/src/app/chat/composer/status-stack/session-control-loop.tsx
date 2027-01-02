import { memo, useCallback, useState } from 'react'

import { StatusControlRow } from '@/components/chat/status-control-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { type Translations, useI18n } from '@/i18n'
import {
  runSessionControlAction,
  type SessionControlAction,
  type SessionControlActionArgs,
  type SessionControlLoop
} from '@/store/session-control'

import { type ControlAction, ControlActionButtons, ControlActionMenuItems } from './session-control-actions'
import {
  type ConfirmState,
  controlFailureMessage,
  formatCountdown,
  formatInterval,
  useCountdownClock
} from './session-control-utils'

interface LoopSectionProps {
  loop: SessionControlLoop
  sessionId: string
  pendingAction: SessionControlAction | null
  onFeedback: (error: string | null, success: string | null) => void
}

// The gateway re-publishes next_due_at when a wakeup fires and completes; between those the
// countdown runs on the local clock (it used to be computed once per render and sat frozen).
const isCountingDown = (loop: SessionControlLoop) =>
  loop.status === 'active' && !loop.deferred_by_goal && !loop.awaiting_response && loop.next_due_at > 0

const nextRun = (dueAt: number, now: number, ctrl: Translations['statusStack']['control']) =>
  dueAt * 1_000 <= now ? ctrl.dueWaitingForIdle : ctrl.loopNext(formatCountdown(dueAt, now))

export const SessionControlLoopSection = memo(function SessionControlLoopSection({
  loop,
  sessionId,
  pendingAction,
  onFeedback
}: LoopSectionProps) {
  const { t } = useI18n()
  const s = t.statusStack
  const ctrl = s.control

  const [confirmState, setConfirmState] = useState<ConfirmState | null>(null)
  const isBusy = Boolean(pendingAction)

  const iconClass =
    loop.status === 'done'
      ? 'text-muted-foreground/70'
      : loop.status === 'paused' || loop.deferred_by_goal
        ? 'text-ds-warning'
        : 'text-ds-success'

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

  const stateLabel = loop.deferred_by_goal
    ? ctrl.loopDeferred
    : loop.status === 'paused'
      ? ctrl.loopPaused
      : loop.status === 'done'
        ? ctrl.loopFinished
        : loop.awaiting_response
          ? `${ctrl.loopActive} · ${ctrl.loopAwaitingResponse}`
          : ctrl.loopActive

  const runCountLabel =
    loop.times > 0 ? ctrl.loopRunCount(loop.ticks_fired, loop.times) : ctrl.loopRuns(loop.ticks_fired)

  const counting = isCountingDown(loop)
  const now = useCountdownClock(counting)
  const nextRunLabel = counting ? ` · ${nextRun(loop.next_due_at, now, ctrl)}` : ''

  const headerLabel = `${stateLabel} · ${runCountLabel}${nextRunLabel}`

  const confirmStopLoop = () => {
    setConfirmState({
      title: ctrl.stopLoopConfirmTitle,
      description: ctrl.stopLoopConfirmBody,
      destructive: true,
      confirmLabel: ctrl.stopLoop,
      onConfirm: async () => {
        await handleAction('loop.stop')
      }
    })
  }

  const actions: ControlAction[] = []

  if (loop.status === 'active') {
    actions.push({ icon: 'debug-pause', label: ctrl.pauseLoop, run: () => void handleAction('loop.pause') })
  } else if (loop.status === 'paused') {
    actions.push({ icon: 'play', label: ctrl.resumeLoop, run: () => void handleAction('loop.resume') })
  }

  actions.push(
    loop.status === 'done'
      ? { icon: 'close', label: ctrl.dismissLoop, run: () => void handleAction('loop.stop') }
      : { icon: 'debug-stop', label: ctrl.stopLoop, run: confirmStopLoop, destructive: true }
  )

  return (
    <>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <div data-slot="session-control-loop">
            <StatusSection
              accessory={<ControlActionButtons actions={actions} disabled={isBusy} label={ctrl.loopActions} />}
              defaultCollapsed={true}
              icon={<Codicon className={iconClass} name="sync" size="0.8rem" />}
              label={headerLabel}
            >
              <div>
                <StatusControlRow className="text-[0.73rem] leading-4 text-foreground/92 break-words" copyText={loop.prompt} icon="comment">
                  {loop.prompt}
                </StatusControlRow>
                <StatusControlRow icon="clock">
                  <span>
                    {ctrl.loopCadenceLabel}:{' '}
                    {loop.mode === 'self_paced' ? ctrl.loopSelfPaced : formatInterval(loop.interval_seconds, t)}
                  </span>
                </StatusControlRow>
                {loop.until && (
                  <StatusControlRow icon="flag">
                    <span>
                      {ctrl.loopUntilLabel}: {loop.until}
                    </span>
                  </StatusControlRow>
                )}
                {loop.deferred_by_goal && <StatusControlRow>{ctrl.loopDeferredNotice}</StatusControlRow>}
                {loop.awaiting_response && <StatusControlRow>{ctrl.loopAwaitingResponse}</StatusControlRow>}
                {loop.paused_reason && <StatusControlRow>{loop.paused_reason}</StatusControlRow>}
                {loop.last_stop_reason && <StatusControlRow>{loop.last_stop_reason}</StatusControlRow>}
              </div>
            </StatusSection>
          </div>
        </ContextMenuTrigger>
        <ContextMenuContent className="w-40">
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
