import { useStore } from '@nanostores/react'
import { memo, useCallback, useLayoutEffect, useRef, useState } from 'react'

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
import { CopyButton } from '@/components/ui/copy-button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Tip } from '@/components/ui/tooltip'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import { writeClipboardText } from '@/lib/clipboard'
import {
  $goalDialogDrafts,
  type GoalEditDraft,
  setGoalCriterionDraft,
  setGoalEditDraft
} from '@/store/goal-editor-drafts'
import { $gatewayState } from '@/store/session'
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
  /** Stable per chat (stored session id): the open Edit goal / Add criterion dialogs live under it. */
  draftKey: string
  goal: SessionControlGoal
  sessionId: string | null
  disabled: boolean
  /** A turn is running in this session: the goal is being worked, so it is never stale. */
  sessionBusy: boolean
  onSubmit?: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  onFeedback: (error: string | null, success: string | null) => void
}

type GoalStrings = ReturnType<typeof useI18n>['t']['statusStack']

function goalHeader(goal: SessionControlGoal, sessionBusy: boolean, nowMs: number, s: GoalStrings) {
  const ctrl = s.control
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

  return { visibleState, dismissable, iconClass, headerLabel }
}

function goalActions(
  goal: SessionControlGoal,
  visibleState: ReturnType<typeof goalActionState>,
  ctrl: GoalStrings['control'],
  edit: () => void,
  handleAction: (action: SessionControlAction) => void
) {
  const actions: { icon: string; label: string; run: () => void; extraTurns?: number }[] = []

  if (goal.status !== 'done') {
    actions.push({ icon: 'edit', label: ctrl.editGoal, run: edit })
  }
  if (visibleState === 'waiting') {
    actions.push({ icon: 'play', label: ctrl.resumeNow, run: () => void handleAction('goal.unwait') })
  }
  if (visibleState === 'active' || visibleState === 'waiting') {
    actions.push({ icon: 'debug-pause', label: ctrl.pauseGoal, run: () => void handleAction('goal.pause') })
  } else if (visibleState === 'paused') {
    actions.push({
      icon: 'play',
      label: goalResumeLabel(goal, ctrl),
      run: () => void handleAction('goal.resume'),
      extraTurns: goalBudgetSpent(goal) ? goal.max_turns : undefined
    })
  }

  return actions
}

function goalHasDetails(goal: SessionControlGoal) {
  return Boolean(
    goal.contract.outcome ||
    goal.contract.verification ||
    goal.contract.constraints ||
    goal.contract.boundaries ||
    goal.contract.stop_when ||
    goal.wait_barrier ||
    goal.gates.length > 0
  )
}

function goalStopAction(dismissable: boolean, ctrl: GoalStrings['control'], dismiss: () => void, clear: () => void) {
  return dismissable
    ? { label: ctrl.dismissGoal, menuLabel: ctrl.dismissGoal, icon: 'close', menuIcon: 'close', run: dismiss }
    : { label: ctrl.stopGoal, menuLabel: ctrl.clearGoal, icon: 'debug-stop', menuIcon: 'trash', run: clear }
}

export const SessionControlGoalSection = memo(function SessionControlGoalSection({
  draftKey,
  goal,
  sessionId,
  disabled: isBusy,
  sessionBusy,
  onSubmit,
  onFeedback
}: GoalSectionProps) {
  const { t } = useI18n()
  const s = t.statusStack
  const ctrl = s.control

  const [detailsOpen, setDetailsOpen] = useState(false)
  // The open dialogs and their unsaved text live outside this card: a reconnect can unmount it
  // (the chat's runtime is rebound) and must not close the dialog or drop what was typed.
  const drafts = useStore($goalDialogDrafts)[draftKey]
  const editDraft = drafts?.edit
  const criterionDraft = drafts?.criterion
  const addCriterionOpen = Boolean(criterionDraft)
  const newCriterionText = criterionDraft?.text ?? ''
  const setNewCriterionText = (text: string) => setGoalCriterionDraft(draftKey, { text })
  const setAddCriterionOpen = (open: boolean) =>
    setGoalCriterionDraft(draftKey, open ? (criterionDraft ?? { text: '' }) : null)
  const [addCriterionError, setAddCriterionError] = useState<string | null>(null)
  const [confirmState, setConfirmState] = useState<ConfirmState | null>(null)
  const offline = useStore($gatewayState) !== 'open'
  const [nowMs, setNowMs] = useState(() => Date.now())

  // A goal can cross the stale line while the card sits open; a minute clock is plenty for it.
  useViewedInterval(() => setNowMs(Date.now()), 60_000, goal.status !== 'done')

  const handleAction = useCallback(
    async (
      action: SessionControlAction,
      args?: SessionControlActionArgs,
      onFailure?: (message: string) => void
    ): Promise<boolean> => {
      if (!sessionId) {
        return false
      }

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
            goalResume: dispatch.goalResume,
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
            ...(dispatch.goalResume && { goalResume: dispatch.goalResume, attachments: [] }),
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

  const { visibleState, dismissable, iconClass, headerLabel } = goalHeader(goal, sessionBusy, nowMs, s)
  const dismissGoal = () => void handleAction('goal.clear')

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

  const startEditing = () =>
    setGoalEditDraft(draftKey, {
      originalTitle: goal.title,
      text: goal.title,
      selectionStart: goal.title.length,
      selectionEnd: goal.title.length
    })

  const actions = goalActions(goal, visibleState, ctrl, startEditing, handleAction)
  const hasDetails = goalHasDetails(goal)
  const stop = goalStopAction(dismissable, ctrl, dismissGoal, confirmClearGoal)

  return (
    <>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <div data-slot="session-control-goal">
            <StatusSection
              accessory={
                <span aria-label={ctrl.goalActions} className="inline-flex items-center" role="group">
                  {actions.map(({ icon, label, run, extraTurns }) => (
                    <Tip key={label} label={label}>
                      <Button
                        aria-label={label}
                        className={
                          extraTurns
                            ? 'h-6 gap-1 rounded-md px-1.5 text-[0.7rem] text-muted-foreground/80 hover:text-foreground/90'
                            : 'size-6 rounded-md text-muted-foreground/70 hover:text-foreground/90'
                        }
                        data-slot={extraTurns ? 'goal-continue' : undefined}
                        disabled={isBusy}
                        onClick={run}
                        size={extraTurns ? 'xs' : 'icon-xs'}
                        type="button"
                        variant="ghost"
                      >
                        <Codicon name={icon} size="0.8rem" />
                        {extraTurns ? <span aria-hidden="true">+{extraTurns}</span> : null}
                      </Button>
                    </Tip>
                  ))}
                  <Tip label={stop.label}>
                    <Button
                      aria-label={stop.label}
                      className="size-6 rounded-md text-muted-foreground/70 hover:text-destructive"
                      data-slot={dismissable ? 'goal-dismiss' : 'goal-stop'}
                      disabled={isBusy}
                      onClick={stop.run}
                      size="icon-xs"
                      type="button"
                      variant="ghost"
                    >
                      <Codicon name={stop.icon} size="0.8rem" />
                    </Button>
                  </Tip>
                </span>
              }
              icon={<Codicon className={iconClass} name="target" size="0.8rem" />}
              label={headerLabel}
            >
              <div>
                <StatusRow
                  className="status-control-row text-[0.73rem] leading-4 text-foreground/92 whitespace-pre-wrap [overflow-wrap:anywhere]"
                  leading={<Codicon className="text-muted-foreground/70" name="flag" size="0.8rem" />}
                  trailing={
                    <CopyButton
                      appearance="icon"
                      buttonSize="icon-xs"
                      className="size-6 text-muted-foreground/70"
                      label={ctrl.copyGoal}
                      text={goal.title}
                    />
                  }
                  trailingVisible
                >
                  {goal.title}
                </StatusRow>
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
        <ContextMenuContent className="w-44">
          {hasDetails && (
            <ContextMenuItem disabled={isBusy} onSelect={() => setDetailsOpen(true)}>
              <Codicon name="eye" size="0.8rem" />
              <span>{ctrl.viewDetails}</span>
            </ContextMenuItem>
          )}
          {visibleState !== 'done' && (
            <ContextMenuItem disabled={isBusy} onSelect={openAddCriterion}>
              <Codicon name="add" size="0.8rem" />
              <span>{ctrl.addCriterion}</span>
            </ContextMenuItem>
          )}
          {(hasDetails || visibleState !== 'done') && <ContextMenuSeparator />}
          {actions.map(({ icon, label, run }) => (
            <ContextMenuItem disabled={isBusy} key={label} onSelect={run}>
              <Codicon name={icon} size="0.8rem" />
              <span>{label}</span>
            </ContextMenuItem>
          ))}
          <ContextMenuItem disabled={isBusy} onSelect={stop.run} variant={dismissable ? 'default' : 'destructive'}>
            <Codicon name={stop.menuIcon} size="0.8rem" />
            <span>{stop.menuLabel}</span>
          </ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>

      {editDraft && goal.status !== 'done' && (
        <GoalEditor
          busy={isBusy}
          draft={editDraft}
          offline={offline}
          onClose={() => setGoalEditDraft(draftKey, null)}
          onDraftChange={next => setGoalEditDraft(draftKey, next)}
          onSave={(text, originalTitle, onFailure) =>
            handleAction('goal.edit', { text, expected_title: originalTitle }, onFailure)
          }
        />
      )}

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
              <Button disabled={isBusy || offline || !newCriterionText.trim()} type="submit">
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

function GoalEditor({
  busy,
  draft,
  offline,
  onClose,
  onDraftChange,
  onSave
}: {
  busy: boolean
  draft: GoalEditDraft
  /** The gateway is unreachable: keep editing, but saving waits until it is back. */
  offline: boolean
  onClose: () => void
  onDraftChange: (draft: GoalEditDraft) => void
  onSave: (text: string, originalTitle: string, onFailure: (message: string) => void) => Promise<boolean>
}) {
  const { t } = useI18n()
  const ctrl = t.statusStack.control
  const [error, setError] = useState<string | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  // The edit is based on the title captured when it opened; a snapshot refresh never rebases it.
  const { originalTitle } = draft
  const text = draft.text.trim()
  const canSave = !busy && !offline && text !== '' && text !== originalTitle.trim()

  // Reopened after a remount: put the caret and selection back where the user left them.
  useLayoutEffect(() => {
    const node = textareaRef.current

    if (node) {
      node.focus()
      node.setSelectionRange(draft.selectionStart, draft.selectionEnd)
    }
    // Only on mount: later selection changes are the textarea's own.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const track = (node: HTMLTextAreaElement) =>
    onDraftChange({
      originalTitle,
      text: node.value,
      selectionStart: node.selectionStart,
      selectionEnd: node.selectionEnd
    })

  return (
    <Dialog onOpenChange={open => !open && !busy && onClose()} open>
      <DialogContent aria-describedby={undefined} className="max-w-lg">
        <form
          onSubmit={async event => {
            event.preventDefault()
            if (!canSave) {
              return
            }
            setError(null)
            if (await onSave(text, originalTitle, setError)) {
              onClose()
            }
          }}
        >
          <DialogHeader>
            <DialogTitle>{ctrl.editGoal}</DialogTitle>
          </DialogHeader>
          <textarea
            aria-label={ctrl.objectiveLabel}
            className="my-3 w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent p-2 text-sm text-foreground focus:outline-hidden focus:ring-1 focus:ring-primary"
            disabled={busy}
            onChange={event => track(event.currentTarget)}
            onSelect={event => track(event.currentTarget)}
            ref={textareaRef}
            rows={6}
            value={draft.text}
          />
          {offline && (
            <div className="text-xs text-muted-foreground" data-slot="goal-editor-offline" role="status">
              {t.desktop.chatUpdatesPaused}
            </div>
          )}
          {error && (
            <div className="text-xs text-destructive" role="alert">
              {error}
            </div>
          )}
          <DialogFooter>
            <Button disabled={busy} onClick={onClose} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={!canSave} type="submit">
              {t.common.save}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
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
