import { memo } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import type { SessionControlGoal } from '@/store/session-control'

interface GoalDetailsDialogProps {
  goal: SessionControlGoal
  onClose: () => void
  open: boolean
}

/** The goal card's "View details" dialog: objective, contract, wait condition and quality gates. */
export const GoalDetailsDialog = memo(function GoalDetailsDialog({ goal, onClose, open }: GoalDetailsDialogProps) {
  const { t } = useI18n()
  const ctrl = t.statusStack.control

  return (
    <Dialog onOpenChange={next => !next && onClose()} open={open}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{ctrl.goalDetailsTitle}</DialogTitle>
        </DialogHeader>
        <div className="space-y-3 py-2 text-xs" data-selectable-text="true">
          <div>
            <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
              {ctrl.objectiveLabel}
            </div>
            <div className="mt-0.5 text-foreground leading-relaxed break-words">{goal.title}</div>
          </div>

          {/* Contract fields */}
          {goal.contract.outcome && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.contractOutcome}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">{goal.contract.outcome}</div>
            </div>
          )}
          {goal.contract.verification && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.contractVerification}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">{goal.contract.verification}</div>
            </div>
          )}
          {goal.contract.constraints && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.contractConstraints}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">{goal.contract.constraints}</div>
            </div>
          )}
          {goal.contract.boundaries && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.contractBoundaries}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">{goal.contract.boundaries}</div>
            </div>
          )}
          {goal.contract.stop_when && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.contractStopWhen}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">{goal.contract.stop_when}</div>
            </div>
          )}

          {/* Wait Barrier */}
          {goal.wait_barrier && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.waitBarrierTitle}
              </div>
              <div className="mt-0.5 text-foreground/90 leading-relaxed">
                {goal.wait_barrier.type === 'until' &&
                  ctrl.waitUntil(new Date(goal.wait_barrier.until_at * 1000).toLocaleTimeString())}
                {goal.wait_barrier.type === 'session' && ctrl.waitSession(goal.wait_barrier.target)}
                {goal.wait_barrier.type === 'pid' && ctrl.waitPid(goal.wait_barrier.target)}
                {goal.wait_barrier.reason && (
                  <div className="italic text-muted-foreground/80 mt-0.5">{goal.wait_barrier.reason}</div>
                )}
              </div>
            </div>
          )}

          {/* Quality Gates */}
          {goal.gates.length > 0 && (
            <div>
              <div className="font-semibold text-muted-foreground/75 uppercase tracking-wider text-[0.68rem]">
                {ctrl.qualityGatesTitle}
              </div>
              <div className="mt-1 space-y-1.5">
                {goal.gates.map((gate, i) => (
                  <div
                    className="rounded border border-(--ui-stroke-tertiary)/60 bg-(--ui-control-active-background)/20 p-2"
                    key={`${i}-${gate.command}`}
                  >
                    <div className="font-mono text-[0.7rem] text-foreground/95">{gate.command}</div>
                    <div className="mt-1 flex items-center gap-2 text-[0.68rem] text-muted-foreground/80">
                      <span>{ctrl.gateAttempts(gate.attempts, gate.max_retries)}</span>
                      <span className="text-muted-foreground/40">·</span>
                      <span>{ctrl.gateTimeout(gate.timeout_seconds)}</span>
                      <span className="text-muted-foreground/40">·</span>
                      <span>{ctrl.gateLastExit(gate.last_exit_code)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
        <DialogFooter>
          <Button onClick={onClose} type="button">
            {t.common.close}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
})
