import { memo, useCallback, useState } from 'react'

import { queueKickoffIfSessionBusy } from '@/app/session/hooks/use-prompt-actions/queue-if-busy'
import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { StatusControlRow } from '@/components/chat/status-control-row'
import { StatusPendingIcon } from '@/components/chat/status-pending-icon'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import {
  runSessionControlAction,
  type SessionControlAction,
  type SessionControlActionArgs,
  type SessionControlGoal
} from '@/store/session-control'

import {
  GOAL_STATE_ICON_CLASS,
  GOAL_STATE_LABEL_KEY,
  goalActionState,
  goalBudgetSpent,
  goalDisplayState,
  goalIdleMs,
  goalIsDismissable
} from './goal-display-state'
import { GoalDetailsDialog } from './session-control-goal-details'
import type { ConfirmState } from './session-control-utils'

interface GoalSectionProps {
  goal: SessionControlGoal
  sessionId: string
  pendingAction: SessionControlAction | null
  /** A turn is running in this session: the goal is being worked, so it is never stale. */
  sessionBusy: boolean
  onSubmit?: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  onFeedback: (error: string | null, success: string | null) => void
}

export const SessionControlGoalSection = memo(function SessionControlGoalSection({
  goal,
  sessionId,
  pendingAction,
  sessionBusy,
  onSubmit,
  onFeedback
}: GoalSectionProps) {
  const { t } = useI18n()
  const s = t.statusStack
  const ctrl = s.control

  const [detailsOpen, setDetailsOpen] = useState(false)
  const [addCriterionOpen, setAddCriterionOpen] = useState(false)
  const [addCriterionError, setAddCriterionError] = useState<string | null>(null)
  const [newCriterionText, setNewCriterionText] = useState('')
  const [confirmState, setConfirmState] = useState<ConfirmState | null>(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [nowMs, setNowMs] = useState(() => Date.now())

  // A goal can cross the stale line while the card sits open; a minute clock is plenty for it.
  useViewedInterval(() => setNowMs(Date.now()), 60_000, goal.status !== 'done')

  const isBusy = Boolean(pendingAction)

  const handleAction = useCallback(
    async (
      action: SessionControlAction,
      args?: SessionControlActionArgs,
      onFailure?: (message: string) => void
    ): Promise<boolean> => {
      onFeedback(null, null)

      try {
        const dispatch = await runSessionControlAction(sessionId, action, args)

        if (dispatch.type === 'send') {
          if (!dispatch.message || !onSubmit) {
            onFeedback(ctrl.continuationFailed, null)
            onFailure?.(ctrl.continuationFailed)

            return false
          }

          // The backend has already resumed the goal; if a turn is running the
          // kickoff must queue (same as a typed `/goal resume`, slash.ts), not
          // read as a failure.
          const queued = queueKickoffIfSessionBusy({
            displayText: dispatch.display ?? undefined,
            sessionId,
            text: dispatch.message
          })

          if (queued !== 'idle') {
            const copy = queued === 'queued' ? ctrl.continuationQueued : ctrl.continuationBusy
            onFeedback(queued === 'queued' ? null : copy, queued === 'queued' ? copy : null)

            return queued === 'queued'
          }

          const submitted = await onSubmit(dispatch.message, {
            displayKind: 'hidden',
            sessionId
          })

          if (!submitted) {
            onFeedback(ctrl.continuationFailed, null)
            onFailure?.(ctrl.continuationFailed)

            return false
          }
        }

        onFeedback(null, ctrl.actionSucceeded)

        return true
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        const failure = ctrl.actionFailed(msg)
        onFeedback(failure, null)
        onFailure?.(failure)

        return false
      }
    },
    [sessionId, onSubmit, onFeedback, ctrl]
  )

  const copyCriterionText = useCallback(
    async (text: string) => {
      try {
        await writeClipboardText(text)
        onFeedback(null, ctrl.copySuccess)
      } catch {
        onFeedback(ctrl.copyFailure, null)
      }
    },
    [onFeedback, ctrl]
  )

  const displayState = goalDisplayState(goal)
  const visibleState = goalActionState(displayState)
  const idleMs = goalIdleMs(goal, sessionBusy, nowMs)
  const dismissable = goalIsDismissable(goal, idleMs)
  // A stale goal is not "active" in any sense the user cares about: drop the live colour.
  const iconClass = dismissable ? GOAL_STATE_ICON_CLASS.done : GOAL_STATE_ICON_CLASS[displayState]
  const stateLabel = s[GOAL_STATE_LABEL_KEY[displayState]]

  const turnsLabel =
    visibleState === 'done'
      ? `${stateLabel} · ${ctrl.goalDoneTurns(goal.turns_used)}`
      : goal.max_turns > 0
        ? `${stateLabel} · ${ctrl.goalActiveTurns(goal.turns_used, goal.max_turns)}`
        : goal.turns_used > 0
          ? `${stateLabel} · ${ctrl.goalTurn(goal.turns_used)}`
          : stateLabel

  const headerLabel =
    dismissable && visibleState !== 'done' && idleMs !== null
      ? `${turnsLabel} · ${goalIdleLabel(idleMs, ctrl)}`
      : turnsLabel

  const dismissGoal = () => void handleAction('goal.clear')
  const resumeLabel = goalResumeLabel(goal, ctrl)

  const confirmClearGoal = () => {
    setConfirmState({
      title: ctrl.clearGoalConfirmTitle,
      description: ctrl.clearGoalConfirmBody,
      destructive: true,
      confirmLabel: ctrl.clearGoal,
      onConfirm: async () => {
        await handleAction('goal.clear')
      }
    })
  }

  const confirmRemoveCriterion = (index: number) => {
    setConfirmState({
      title: ctrl.removeCriterionConfirmTitle(index),
      description: ctrl.removeCriterionConfirmBody(index),
      destructive: true,
      confirmLabel: ctrl.removeCriterion(index),
      onConfirm: async () => {
        await handleAction('subgoal.remove', { index })
      }
    })
  }

  const confirmClearCriteria = () => {
    setConfirmState({
      title: ctrl.clearCriteriaConfirmTitle,
      description: ctrl.clearCriteriaConfirmBody,
      destructive: true,
      confirmLabel: ctrl.clearCriteria,
      onConfirm: async () => {
        await handleAction('subgoal.clear')
      }
    })
  }

  const openAddCriterion = () => {
    setAddCriterionError(null)
    setAddCriterionOpen(true)
  }

  const renderMenuItems = (isContext = false) => {
    const Item = isContext ? ContextMenuItem : DropdownMenuItem
    const Sep = isContext ? ContextMenuSeparator : DropdownMenuSeparator

    return (
      <>
        {hasDetails && (
          <Item disabled={isBusy} onSelect={() => setDetailsOpen(true)}>
            <Codicon name="eye" size="0.8rem" />
            <span>{ctrl.viewDetails}</span>
          </Item>
        )}
        {visibleState !== 'done' && (
          <Item disabled={isBusy} onSelect={openAddCriterion}>
            <Codicon name="add" size="0.8rem" />
            <span>{ctrl.addCriterion}</span>
          </Item>
        )}
        {(hasDetails || visibleState !== 'done') && <Sep />}
        {visibleState === 'active' && (
          <Item disabled={isBusy} onSelect={() => void handleAction('goal.pause')}>
            <Codicon name="debug-pause" size="0.8rem" />
            <span>{ctrl.pauseGoal}</span>
          </Item>
        )}
        {visibleState === 'paused' && (
          <Item disabled={isBusy} onSelect={() => void handleAction('goal.resume')}>
            <Codicon name="play" size="0.8rem" />
            <span>{resumeLabel}</span>
          </Item>
        )}
        {visibleState === 'waiting' && (
          <>
            <Item disabled={isBusy} onSelect={() => void handleAction('goal.unwait')}>
              <Codicon name="play" size="0.8rem" />
              <span>{ctrl.resumeNow}</span>
            </Item>
            <Item disabled={isBusy} onSelect={() => void handleAction('goal.pause')}>
              <Codicon name="debug-pause" size="0.8rem" />
              <span>{ctrl.pauseGoal}</span>
            </Item>
          </>
        )}
        {dismissable ? (
          <Item disabled={isBusy} onSelect={dismissGoal}>
            <Codicon name="close" size="0.8rem" />
            <span>{ctrl.dismissGoal}</span>
          </Item>
        ) : (
          <Item disabled={isBusy} onSelect={confirmClearGoal} variant="destructive">
            <Codicon name="trash" size="0.8rem" />
            <span>{ctrl.clearGoal}</span>
          </Item>
        )}
      </>
    )
  }

  const hasDetails = Boolean(
    goal.contract.outcome ||
    goal.contract.verification ||
    goal.contract.constraints ||
    goal.contract.boundaries ||
    goal.contract.stop_when ||
    goal.wait_barrier ||
    goal.gates.length > 0
  )

  return (
    <>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <div data-slot="session-control-goal">
            <StatusSection
              accessory={
                <span className="inline-flex items-center">
                  <GoalContinueButton
                    disabled={isBusy}
                    goal={goal}
                    label={resumeLabel}
                    onContinue={() => void handleAction('goal.resume')}
                  />
                  {dismissable && (
                    <Tip label={ctrl.dismissGoal}>
                      <Button
                        aria-label={ctrl.dismissGoal}
                        className="size-6 rounded-md text-muted-foreground/70 hover:text-foreground/90"
                        data-slot="goal-dismiss"
                        disabled={isBusy}
                        onClick={dismissGoal}
                        size="icon-xs"
                        type="button"
                        variant="ghost"
                      >
                        <Codicon name="close" size="0.8rem" />
                      </Button>
                    </Tip>
                  )}
                  <DropdownMenu onOpenChange={setMenuOpen} open={menuOpen}>
                    <span className="inline-flex">
                      <DropdownMenuTrigger asChild>
                        <Button
                          aria-haspopup="menu"
                          aria-label={ctrl.goalActions}
                          className="size-6 rounded-md text-muted-foreground/70 hover:text-foreground/90"
                          disabled={isBusy}
                          onClick={event => {
                            // Radix opens pointer interactions from pointerdown. Keyboard,
                            // assistive-tech, and programmatic clicks have no pointer sequence.
                            if (event.detail === 0) {
                              setMenuOpen(true)
                            }
                          }}
                          onKeyDown={e => {
                            if (e.key === 'F10' && e.shiftKey) {
                              e.preventDefault()
                              setMenuOpen(true)
                            }
                          }}
                          size="icon-xs"
                          type="button"
                          variant="ghost"
                        >
                          <Codicon name="ellipsis" size="0.8rem" />
                        </Button>
                      </DropdownMenuTrigger>
                    </span>
                    <DropdownMenuContent align="end" className="w-44">
                      {renderMenuItems(false)}
                    </DropdownMenuContent>
                  </DropdownMenu>
                </span>
              }
              icon={<Codicon className={iconClass} name="target" size="0.8rem" />}
              label={headerLabel}
            >
              <div>
                <StatusControlRow className="text-[0.73rem] leading-4 text-foreground/92 break-words" icon="flag">
                  {goal.title}
                </StatusControlRow>
                {!detailsOpen && goal.wait_barrier && (
                  <StatusControlRow>
                    {goal.wait_barrier.reason
                      ? `${ctrl.waitBarrierTitle}: ${goal.wait_barrier.reason}`
                      : ctrl.waitBarrierTitle}
                  </StatusControlRow>
                )}
                {!goal.wait_barrier && goal.paused_reason && <StatusControlRow>{goal.paused_reason}</StatusControlRow>}

                {!goal.wait_barrier && !goal.paused_reason && goal.last_reason && (
                  <StatusControlRow>{goal.last_reason}</StatusControlRow>
                )}
                {hasDetails && (
                  <StatusControlRow icon="eye">
                    <Button
                      className="text-[0.7rem] text-muted-foreground/75 hover:text-foreground/90"
                      onClick={() => setDetailsOpen(true)}
                      size="inline"
                      type="button"
                      variant="text"
                    >
                      {ctrl.viewDetails}
                    </Button>
                  </StatusControlRow>
                )}

                {/* Criteria subsection */}
                <div className="mt-1.5 border-t border-(--ui-stroke-tertiary)/40 pt-1.5">
                  <StatusRow
                    className="text-[0.68rem] font-medium text-muted-foreground/75"
                    leading={
                      <span
                        aria-hidden="true"
                        className="inline-flex text-muted-foreground/70"
                        data-slot="criteria-state-marker"
                      >
                        <Codicon name="checklist" size="0.8rem" />
                      </span>
                    }
                    trailing={
                      <div className="flex items-center gap-1">
                        <Button
                          className="text-[0.68rem] text-muted-foreground/75 hover:text-foreground/90"
                          disabled={isBusy}
                          onClick={openAddCriterion}
                          size="micro"
                          type="button"
                          variant="text"
                        >
                          {ctrl.addCriterion}
                        </Button>
                        {goal.subgoals.length > 0 && (
                          <Button
                            className="text-[0.68rem] text-muted-foreground/60 hover:text-destructive"
                            disabled={isBusy}
                            onClick={confirmClearCriteria}
                            size="micro"
                            type="button"
                            variant="text"
                          >
                            {ctrl.clearCriteria}
                          </Button>
                        )}
                      </div>
                    }
                    trailingVisible
                  >
                    {ctrl.criteriaHeader(goal.subgoals.length)}
                  </StatusRow>

                  {goal.subgoals.length > 0 ? (
                    <div>
                      {goal.subgoals.map((subgoal, idx) => {
                        const index = idx + 1

                        return (
                          <StatusRow
                            className="text-xs leading-4 text-foreground/85"
                            depth={1}
                            key={`${index}-${subgoal}`}
                            leading={<StatusPendingIcon />}
                            trailing={
                              <div className="flex shrink-0 items-center gap-0.5">
                                <Tip label={ctrl.copyCriterion(index)}>
                                  <Button
                                    aria-label={ctrl.copyCriterion(index)}
                                    className="size-6 rounded text-muted-foreground/60 hover:text-foreground/90"
                                    onClick={() => void copyCriterionText(subgoal)}
                                    size="icon-xs"
                                    type="button"
                                    variant="ghost"
                                  >
                                    <Codicon name="copy" size="0.7rem" />
                                  </Button>
                                </Tip>
                                <Button
                                  aria-label={ctrl.removeCriterion(index)}
                                  className="size-6 rounded text-muted-foreground/60 hover:text-destructive"
                                  disabled={isBusy}
                                  onClick={() => confirmRemoveCriterion(index)}
                                  size="icon-xs"
                                  type="button"
                                  variant="ghost"
                                >
                                  <Codicon name="close" size="0.7rem" />
                                </Button>
                              </div>
                            }
                          >
                            <span className="sr-only">{index}.</span>
                            <span className="break-words">{subgoal}</span>
                          </StatusRow>
                        )
                      })}
                    </div>
                  ) : null}
                </div>
              </div>
            </StatusSection>
          </div>
        </ContextMenuTrigger>
        <ContextMenuContent className="w-44">{renderMenuItems(true)}</ContextMenuContent>
      </ContextMenu>

      {/* Add Criterion Dialog */}
      <Dialog
        onOpenChange={open => {
          if (!open) {
            setAddCriterionOpen(false)
            setAddCriterionError(null)
          }
        }}
        open={addCriterionOpen}
      >
        <DialogContent className="max-w-md">
          <form
            onSubmit={async e => {
              e.preventDefault()
              const text = newCriterionText.trim()

              if (!text || isBusy) {
                return
              }

              setAddCriterionError(null)
              const ok = await handleAction('subgoal.add', { text }, setAddCriterionError)

              if (ok) {
                setNewCriterionText('')
                setAddCriterionOpen(false)
              }
            }}
          >
            <DialogHeader>
              <DialogTitle>{ctrl.addCriterionDialogTitle}</DialogTitle>
              <DialogDescription>{ctrl.addCriterionPlaceholder}</DialogDescription>
            </DialogHeader>
            <div className="py-2">
              <textarea
                aria-label={ctrl.criterionLabel}
                autoFocus
                className="w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent p-2 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-hidden focus:ring-1 focus:ring-primary"
                disabled={isBusy}
                onChange={e => setNewCriterionText(e.target.value)}
                placeholder={ctrl.addCriterionPlaceholder}
                rows={3}
                value={newCriterionText}
              />
            </div>
            {addCriterionError && (
              <div className="text-xs text-destructive" role="alert">
                {addCriterionError}
              </div>
            )}
            <DialogFooter>
              <Button disabled={isBusy} onClick={() => setAddCriterionOpen(false)} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button disabled={isBusy || !newCriterionText.trim()} type="submit">
                {ctrl.add}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <GoalDetailsDialog goal={goal} onClose={() => setDetailsOpen(false)} open={detailsOpen} />

      {/* Confirmation Dialog */}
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

/** Out of turns, resuming starts a fresh round of the goal's budget, so it is named as that. */
function goalResumeLabel(
  goal: SessionControlGoal,
  ctrl: { continueGoal: (turns: number) => string; resumeGoal: string }
): string {
  return goalBudgetSpent(goal) ? ctrl.continueGoal(goal.max_turns) : ctrl.resumeGoal
}

/** In the header, not the body: the card starts collapsed, and an out-of-turns goal otherwise
 *  shows only "Goal paused · 50/50" with the way forward hidden in the actions menu. */
function GoalContinueButton({
  disabled,
  goal,
  label,
  onContinue
}: {
  disabled: boolean
  goal: SessionControlGoal
  label: string
  onContinue: () => void
}) {
  if (!goalBudgetSpent(goal)) {
    return null
  }

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="h-6 gap-1 rounded-md px-1.5 text-[0.7rem] text-muted-foreground/80 hover:text-foreground/90"
        data-slot="goal-continue"
        disabled={disabled}
        onClick={onContinue}
        size="xs"
        type="button"
        variant="ghost"
      >
        <Codicon name="play" size="0.8rem" />
        <span aria-hidden="true">+{goal.max_turns}</span>
      </Button>
    </Tip>
  )
}

const HOUR_MS = 60 * 60 * 1000

function goalIdleLabel(
  idleMs: number,
  ctrl: { goalIdleDays: (days: number) => string; goalIdleHours: (hours: number) => string }
): string {
  const hours = Math.floor(idleMs / HOUR_MS)

  return hours >= 24 ? ctrl.goalIdleDays(Math.floor(hours / 24)) : ctrl.goalIdleHours(hours)
}
