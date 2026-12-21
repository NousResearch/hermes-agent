import { useStore } from '@nanostores/react'
import { type FormEvent, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { sessionOwnerKey } from '@/app/chat/sidebar/simplified-session-identity'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import {
  type GoalCriterionDraft,
  type GoalEditDraft,
  setGoalCriterionDraft,
  setGoalEditDraft,
  useGoalDialogDrafts
} from '@/store/goal-editor-drafts'
import { type MachineState, useMachineState } from '@/store/machine-status'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessionControlBySession, runSessionControlAction, type SessionControlEntry } from '@/store/session-control'

import { useSessionValue } from './session-control-utils'

type Ctrl = ReturnType<typeof useI18n>['t']['statusStack']['control']

interface GoalDialogsHostProps {
  /** The chat's live runtime, null while a reconnect or cold resume has it unbound. */
  runtimeId: null | string
  /** The selected chat's stored id: stable across that gap. */
  storedSessionId: null | string
}

/**
 * Who owns the goal dialogs of this surface's chat: `sessionOwnerKey` of (machine, profile, stored
 * id), read from the surface's own composer scope (a tile names its owner; the main pane is the
 * window's machine and profile). It never waits on a runtime or a sessions list, so it holds still
 * through a reconnect, and a same-id chat on another machine or profile gets a different key.
 */
export function useGoalDialogOwner(storedSessionId: null | string, runtimeId: null | string) {
  const scope = useComposerScope()
  const activeProfile = useStore($activeGatewayProfile)
  const id = storedSessionId ?? runtimeId
  const connectionId = scope.connectionId ?? null

  const ownerKey = id
    ? sessionOwnerKey({
        connection_id: connectionId ?? undefined,
        id,
        profile: scope.profile ?? activeProfile
      })
    : null

  return { connectionId, ownerKey }
}

/** Why Save waits, or null when the owning machine holds the very goal this dialog was opened against. */
function saveBlocker(
  machine: MachineState,
  runtimeId: null | string,
  entry: SessionControlEntry | undefined,
  title: string,
  paused: string,
  changed: string
): null | string {
  const goal = entry?.snapshot?.goal

  if (machine !== 'open' || !runtimeId || !entry || entry.loading || !goal) {
    return paused
  }

  return goal.status === 'done' || goal.title !== title ? changed : null
}

/**
 * The goal card's Edit goal and Add criterion dialogs, mounted above the transient goal card. The
 * card disappears whenever the chat's runtime is unbound (a dropped connection, a cold resume) and
 * returns under a new runtime id; these dialogs stay mounted, focused and editable the whole time,
 * and only an explicit Save on the reconnected owner, against the same goal, writes anything.
 */
export function GoalDialogsHost({ runtimeId, storedSessionId }: GoalDialogsHostProps) {
  const { t } = useI18n()
  const { connectionId, ownerKey } = useGoalDialogOwner(storedSessionId, runtimeId)
  const ctrl = t.statusStack.control
  const drafts = useGoalDialogDrafts(ownerKey)
  const entry = useSessionValue($sessionControlBySession, runtimeId)
  const machine = useMachineState(connectionId)
  const pending = Boolean(entry?.pendingAction)

  const blocker = (title: string) =>
    saveBlocker(machine, runtimeId, entry, title, t.desktop.chatUpdatesPaused, ctrl.goalChangedReopen)

  const run = (action: 'goal.edit' | 'subgoal.add', text: string, expected: string) =>
    runSessionControlAction(runtimeId ?? '', action, { text, expected_title: expected })

  return (
    <>
      {drafts.edit && (
        <GoalEditor
          blocker={blocker(drafts.edit.originalTitle)}
          busy={pending}
          ctrl={ctrl}
          draft={drafts.edit}
          onChange={next => setGoalEditDraft(ownerKey, next)}
          onSave={text => run('goal.edit', text, drafts.edit?.originalTitle ?? '')}
        />
      )}
      {drafts.criterion && (
        <CriterionDialog
          blocker={blocker(drafts.criterion.goalTitle)}
          busy={pending}
          ctrl={ctrl}
          draft={drafts.criterion}
          onChange={next => setGoalCriterionDraft(ownerKey, next)}
          onSave={text => run('subgoal.add', text, drafts.criterion?.goalTitle ?? '')}
        />
      )}
    </>
  )
}

/** Shared submit: an explicit click only, and a failure keeps the dialog and its text. */
function useSubmit(ctrl: Ctrl, onSave: (text: string) => Promise<unknown>, onDone: () => void) {
  const [error, setError] = useState<null | string>(null)

  const submit = async (event: FormEvent, text: string, allowed: boolean) => {
    event.preventDefault()

    if (!allowed) {
      return
    }

    setError(null)

    try {
      await onSave(text)
      onDone()
    } catch (err) {
      setError(ctrl.actionFailed(err instanceof Error ? err.message : String(err)))
    }
  }

  return { error, submit }
}

function DialogNotes({ blocker, error }: { blocker: null | string; error: null | string }) {
  return (
    <>
      {blocker && (
        <div className="text-xs text-muted-foreground" data-slot="goal-dialog-waiting" role="status">
          {blocker}
        </div>
      )}
      {error && (
        <div className="text-xs text-destructive" role="alert">
          {error}
        </div>
      )}
    </>
  )
}

interface DialogProps<D> {
  /** Why Save waits; editing never does. */
  blocker: null | string
  busy: boolean
  ctrl: Ctrl
  draft: D
  onChange: (draft: D | null) => void
  onSave: (text: string) => Promise<unknown>
}

function GoalEditor({ blocker, busy, ctrl, draft, onChange, onSave }: DialogProps<GoalEditDraft>) {
  const { t } = useI18n()
  const textarea = useRef<HTMLTextAreaElement | null>(null)
  const { error, submit } = useSubmit(ctrl, onSave, () => onChange(null))
  const text = draft.text.trim()
  const canSave = !busy && !blocker && text !== '' && text !== draft.originalTitle.trim()

  const track = (node: HTMLTextAreaElement) =>
    onChange({ ...draft, text: node.value, selectionStart: node.selectionStart, selectionEnd: node.selectionEnd })

  return (
    <Dialog onOpenChange={open => !open && !busy && onChange(null)} open>
      <DialogContent
        aria-describedby={undefined}
        className="max-w-lg"
        data-slot="goal-editor"
        // Radix mounts the portal after this component's effects, so the caret is put back when it
        // takes focus: a remounted editor resumes exactly where the user left it.
        onOpenAutoFocus={event => {
          const node = textarea.current

          if (node) {
            event.preventDefault()
            node.focus()
            node.setSelectionRange(draft.selectionStart, draft.selectionEnd)
          }
        }}
      >
        <form onSubmit={event => void submit(event, text, canSave)}>
          <DialogHeader>
            <DialogTitle>{ctrl.editGoal}</DialogTitle>
          </DialogHeader>
          <textarea
            aria-label={ctrl.objectiveLabel}
            className="my-3 w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent p-2 text-sm text-foreground focus:outline-hidden focus:ring-1 focus:ring-primary"
            onChange={event => track(event.currentTarget)}
            onSelect={event => track(event.currentTarget)}
            readOnly={busy}
            ref={textarea}
            rows={6}
            value={draft.text}
          />
          <DialogNotes blocker={blocker} error={error} />
          <DialogFooter>
            <Button disabled={busy} onClick={() => onChange(null)} type="button" variant="ghost">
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

function CriterionDialog({ blocker, busy, ctrl, draft, onChange, onSave }: DialogProps<GoalCriterionDraft>) {
  const { t } = useI18n()
  const { error, submit } = useSubmit(ctrl, onSave, () => onChange(null))
  const text = draft.text.trim()
  const canSave = !busy && !blocker && text !== ''

  return (
    <Dialog onOpenChange={open => !open && onChange(null)} open>
      <DialogContent className="max-w-md" data-slot="goal-criterion-dialog">
        <form onSubmit={event => void submit(event, text, canSave)}>
          <DialogHeader>
            <DialogTitle>{ctrl.addCriterionDialogTitle}</DialogTitle>
            <DialogDescription>{ctrl.addCriterionPlaceholder}</DialogDescription>
          </DialogHeader>
          <div className="py-2">
            <textarea
              aria-label={ctrl.criterionLabel}
              autoFocus
              className="w-full rounded-md border border-(--ui-stroke-secondary) bg-transparent p-2 text-xs text-foreground placeholder:text-muted-foreground/60 focus:outline-hidden focus:ring-1 focus:ring-primary"
              onChange={event => onChange({ ...draft, text: event.target.value })}
              placeholder={ctrl.addCriterionPlaceholder}
              readOnly={busy}
              rows={3}
              value={draft.text}
            />
          </div>
          <DialogNotes blocker={blocker} error={error} />
          <DialogFooter>
            <Button disabled={busy} onClick={() => onChange(null)} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={!canSave} type="submit">
              {ctrl.add}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
