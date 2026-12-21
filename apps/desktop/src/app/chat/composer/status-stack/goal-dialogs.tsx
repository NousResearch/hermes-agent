import { useStore } from '@nanostores/react'
import { type FormEvent, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { sessionOwnerKey, useAmbientOwnerConnectionId } from '@/app/chat/sidebar/simplified-session-identity'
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
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $goalDialogDrafts,
  $goalDialogPresenters,
  claimGoalDialogPresenter,
  finishGoalDialogDraft,
  type GoalCriterionDraft,
  goalDialogDraftById,
  type GoalDialogDrafts,
  type GoalDialogSlot,
  type GoalEditDraft,
  type GoalRound,
  moveGoalDialogDrafts,
  releaseGoalDialogPresenter,
  setGoalCriterionDraft,
  setGoalEditDraft
} from '@/store/goal-editor-drafts'
import { useMachineLinkOpen } from '@/store/machine-status'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessions, idsShareLineage, resolveComposerSessionKey } from '@/store/session'
import {
  $sessionControlBySession,
  readFreshSessionControl,
  runSessionControlAction,
  type SessionControlGoal
} from '@/store/session-control'
import type { SessionInfo } from '@/types/hermes'

import { useSessionValue } from './session-control-utils'

type Ctrl = ReturnType<typeof useI18n>['t']['statusStack']['control']

interface GoalDialogsHostProps {
  /** The chat's live runtime, null while a reconnect or cold resume has it unbound. */
  runtimeId: null | string
  /** The selected chat's stored id: stable across that gap. */
  storedSessionId: null | string
}

interface GoalDialogOwner {
  connectionId: null | string
  /** `sessionOwnerKey` of (machine, profile) with an empty id: which sessions rows are this owner's. */
  ownerScope: string
  /** The conversation's durable id (lineage root once known for THIS machine and profile). */
  id: null | string
  ownerKey: null | string
  profile: string
}

/** Lineage roots learned per (machine, profile, stored id): an evicted sessions row keeps its root. */
const learnedRoots = new Map<string, string>()

/** Only this owner's rows: in All profiles (or a merged list) another machine or profile can hold a
 *  chat with the same stored id but another lineage, and must never decide this chat's key. */
function ownerRows(sessions: readonly SessionInfo[], scope: string): SessionInfo[] {
  return sessions.filter(row => sessionOwnerKey(row, '') === scope)
}

/**
 * Who owns the goal dialogs of this surface's chat: `sessionOwnerKey` of (machine, profile, durable
 * conversation id), read from the surface's own composer scope (a tile names its owner; the main pane
 * is the window's ambient machine and profile, so a switch to another backend is another owner). It
 * never waits on a runtime, so it holds still through a reconnect. The lineage root resolves from this
 * owner's rows only, and a root once learned stays, so a row leaving the list moves nothing.
 */
export function useGoalDialogOwner(storedSessionId: null | string, runtimeId: null | string): GoalDialogOwner {
  const scope = useComposerScope()
  const activeProfile = useStore($activeGatewayProfile)
  useAmbientOwnerConnectionId() // re-key when the window's machine changes
  const connectionId = scope.connectionId ?? null
  const profile = scope.profile ?? activeProfile
  const ownerScope = sessionOwnerKey({ connection_id: connectionId ?? undefined, id: '', profile }, '')

  const resolved = useStoreSelector($sessions, sessions =>
    resolveComposerSessionKey(storedSessionId, ownerRows(sessions, ownerScope))
  )

  const memo = `${ownerScope}\u0000${storedSessionId ?? ''}`

  if (storedSessionId && resolved && resolved !== storedSessionId) {
    learnedRoots.set(memo, resolved)
  }

  const id = (storedSessionId && learnedRoots.get(memo)) || resolved || runtimeId
  const ownerKey = id ? sessionOwnerKey({ connection_id: connectionId ?? undefined, id, profile }) : null

  return { connectionId, id, ownerKey, ownerScope, profile }
}

/**
 * This chat's open dialogs, narrowly subscribed, and whether THIS host presents them: one owner may be
 * shown by several hosts (the same chat in two panes); only the first mounted one portals the dialog.
 * When the owner key moves to another id of the SAME conversation (a compression tip's lineage root),
 * the dialogs keep rendering from the old key for that one render and move before paint.
 */
function useOwnedDrafts(owner: GoalDialogOwner): { drafts?: GoalDialogDrafts; presenting: boolean } {
  const host = useId()
  const { ownerKey } = owner
  const own = useStoreSelector($goalDialogDrafts, drafts => (ownerKey ? drafts[ownerKey] : undefined))
  const holder = useStoreSelector($goalDialogPresenters, presenters => (ownerKey ? presenters[ownerKey] : undefined))
  const previous = useRef(owner)
  const prev = previous.current
  const rekeyed = Boolean(prev.ownerKey && ownerKey && prev.ownerKey !== ownerKey)

  const sameConversation =
    rekeyed &&
    prev.ownerScope === owner.ownerScope &&
    Boolean(prev.id && owner.id && idsShareLineage(prev.id, owner.id, ownerRows($sessions.get(), owner.ownerScope)))

  const heldBefore = Boolean(prev.ownerKey && $goalDialogPresenters.get()[prev.ownerKey] === host)
  const carried = !own && sameConversation && prev.ownerKey ? $goalDialogDrafts.get()[prev.ownerKey] : undefined

  useLayoutEffect(() => {
    if (sameConversation && carried && prev.ownerKey && ownerKey) {
      moveGoalDialogDrafts(prev.ownerKey, ownerKey)
    }

    if (rekeyed && prev.ownerKey) {
      releaseGoalDialogPresenter(prev.ownerKey, host)
    }

    previous.current = owner
  })

  // Claim whenever nobody presents this owner (first mount, or the presenter went away); let go
  // only when this host stops showing the owner.
  useLayoutEffect(() => {
    if (ownerKey && !holder) {
      claimGoalDialogPresenter(ownerKey, host)
    }
  }, [holder, host, ownerKey])

  useLayoutEffect(() => (ownerKey ? () => releaseGoalDialogPresenter(ownerKey, host) : undefined), [host, ownerKey])

  return { drafts: own ?? carried, presenting: holder === host || (!holder && heldBefore) }
}

/** What the owner said when this host last read it, fresh, over the live link. */
interface OwnerRead {
  runtimeId: string
  goal: null | SessionControlGoal
  failed: boolean
}

/**
 * A fresh, successful read of the owner, redone every time the link to the owning machine (re)opens
 * or the runtime changes, even for an unchanged runtime id (a warm reconnect). A cached snapshot is
 * never trusted to enable Save; a failed read keeps Save waiting.
 */
function useFreshOwnerRead(linkOpen: boolean, runtimeId: null | string, active: boolean): null | OwnerRead {
  const [read, setRead] = useState<null | OwnerRead>(null)

  useEffect(() => {
    setRead(null)

    if (!linkOpen || !runtimeId || !active) {
      return
    }

    let live = true

    readFreshSessionControl(runtimeId).then(
      snapshot => live && setRead({ failed: false, goal: snapshot.goal ?? null, runtimeId }),
      () => live && setRead({ failed: true, goal: null, runtimeId })
    )

    return () => {
      live = false
    }
  }, [active, linkOpen, runtimeId])

  return read
}

/** A goal is the round a dialog was opened against: same text AND same creation (a same-text
 *  replacement is another round). An old gateway without `created_at` falls back to the text. */
export function isSameGoalRound(goal: null | SessionControlGoal | undefined, round: GoalRound): boolean {
  if (!goal || goal.status === 'done' || goal.title !== round.title) {
    return false
  }

  return round.createdAt === null || goal.created_at === undefined || goal.created_at === round.createdAt
}

interface Readiness {
  linkOpen: boolean
  read: null | OwnerRead
  runtimeId: null | string
  live: null | SessionControlGoal | undefined
}

/** Why Save waits, or null when a fresh read of the live owner holds this very goal round. */
function saveBlocker({ linkOpen, live, read, runtimeId }: Readiness, round: GoalRound, ctrl: Ctrl, paused: string) {
  if (!linkOpen || !runtimeId) {
    return paused
  }

  // The live entry tracks events after the read: a goal replaced since then is caught here too.
  if (live !== undefined && !isSameGoalRound(live, round)) {
    return ctrl.goalChangedReopen
  }

  if (!read || read.failed || read.runtimeId !== runtimeId) {
    return paused
  }

  return isSameGoalRound(read.goal, round) ? null : ctrl.goalChangedReopen
}

/** A bare `invalid_params` (no detail) is how a gateway predating `expected_title` on `subgoal.add`
 *  refuses the key; a replaced goal on a current gateway always carries a detail. */
function refusedUnknownParam(error: unknown): boolean {
  if (!(error instanceof Error) || error.cause) {
    return false
  }

  const reason = (error as { data?: { reason?: unknown } }).data?.reason

  return reason === 'invalid_params' || error.message === 'invalid_params'
}

interface Commit {
  action: 'goal.edit' | 'subgoal.add'
  draftId: string
  round: GoalRound
  slot: GoalDialogSlot
  text: string
}

/**
 * Explicit save: re-read the owner (must succeed), check the goal round and that the draft is still
 * the one being sent, then send with `expected_title`. Only when an older gateway refuses that one
 * parameter is Add criterion re-validated the same way and sent once without it. Finishing removes
 * exactly this draft, never a newer one.
 */
async function commitGoalDialog(runtimeId: string, owner: () => null | string, ownerAtClick: null | string, c: Commit) {
  const validate = async () => {
    const snapshot = await readFreshSessionControl(runtimeId)
    const draft = goalDialogDraftById(c.slot, c.draftId)

    if (owner() !== ownerAtClick || draft?.text.trim() !== c.text) {
      throw new Error('This dialog changed while saving. Review it and save again.')
    }

    if (!isSameGoalRound(snapshot.goal, c.round)) {
      throw new Error('Goal changed. Reopen the editor to see the current goal.')
    }
  }

  await validate()

  try {
    await runSessionControlAction(runtimeId, c.action, { text: c.text, expected_title: c.round.title })
  } catch (error) {
    if (c.action !== 'subgoal.add' || !refusedUnknownParam(error)) {
      throw error
    }

    await validate()
    await runSessionControlAction(runtimeId, c.action, { text: c.text })
  }

  finishGoalDialogDraft(c.slot, c.draftId)
}

/**
 * The goal card's Edit goal and Add criterion dialogs, mounted above the transient goal card. The
 * card disappears whenever the chat's runtime is unbound (a dropped connection, a cold resume) and
 * returns under a new runtime id; these dialogs stay mounted, focused and editable the whole time,
 * and only an explicit Save, after a fresh read of the reconnected owner shows the same goal round,
 * writes anything. A fresh read showing the goal cleared or finished takes its dialogs with it.
 */
export function GoalDialogsHost({ runtimeId, storedSessionId }: GoalDialogsHostProps) {
  const { t } = useI18n()
  const owner = useGoalDialogOwner(storedSessionId, runtimeId)
  const ownerRef = useRef(owner.ownerKey)
  ownerRef.current = owner.ownerKey
  const { ownerKey } = owner
  const ctrl = t.statusStack.control
  const { drafts, presenting } = useOwnedDrafts(owner)
  const entry = useSessionValue($sessionControlBySession, runtimeId)
  const linkOpen = useMachineLinkOpen(owner.connectionId)
  const read = useFreshOwnerRead(linkOpen, runtimeId, presenting && Boolean(drafts))
  const pending = Boolean(entry?.pendingAction)
  const edit = drafts?.edit
  const criterion = drafts?.criterion
  const ended = presenting && read !== null && !read.failed && (!read.goal || read.goal.status === 'done')

  useEffect(() => {
    if (ended) {
      edit && finishGoalDialogDraft('edit', edit.id)
      criterion && finishGoalDialogDraft('criterion', criterion.id)
    }
  }, [criterion, edit, ended])

  if (!presenting) {
    return null
  }

  const readiness: Readiness = { linkOpen, live: entry?.snapshot?.goal, read, runtimeId }
  const blocker = (round: GoalRound) => saveBlocker(readiness, round, ctrl, t.desktop.chatUpdatesPaused)

  const save =
    (slot: GoalDialogSlot, action: Commit['action'], draft: { id: string; round: GoalRound }) => (text: string) =>
      commitGoalDialog(runtimeId ?? '', () => ownerRef.current, ownerKey, {
        action,
        draftId: draft.id,
        round: draft.round,
        slot,
        text
      })

  return (
    <>
      {edit && (
        <GoalEditor
          blocker={blocker(edit.round)}
          busy={pending}
          ctrl={ctrl}
          draft={edit}
          onCancel={() => finishGoalDialogDraft('edit', edit.id)}
          onChange={next => setGoalEditDraft(ownerKey, next)}
          onSave={save('edit', 'goal.edit', edit)}
        />
      )}
      {criterion && (
        <CriterionDialog
          blocker={blocker(criterion.round)}
          busy={pending}
          ctrl={ctrl}
          draft={criterion}
          onCancel={() => finishGoalDialogDraft('criterion', criterion.id)}
          onChange={next => setGoalCriterionDraft(ownerKey, next)}
          onSave={save('criterion', 'subgoal.add', criterion)}
        />
      )}
    </>
  )
}

/** Shared submit: an explicit click only; a failure keeps the dialog and its text. */
function useSubmit(ctrl: Ctrl, onSave: (text: string) => Promise<unknown>) {
  const [error, setError] = useState<null | string>(null)
  const [saving, setSaving] = useState(false)

  const submit = async (event: FormEvent, text: string, allowed: boolean) => {
    event.preventDefault()

    if (!allowed || saving) {
      return
    }

    setError(null)
    setSaving(true)

    try {
      await onSave(text)
    } catch (err) {
      setError(ctrl.actionFailed(err instanceof Error ? err.message : String(err)))
    } finally {
      setSaving(false)
    }
  }

  return { error, saving, submit }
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
  onCancel: () => void
  onChange: (draft: D) => void
  onSave: (text: string) => Promise<unknown>
}

function GoalEditor({ blocker, busy: pending, ctrl, draft, onCancel, onChange, onSave }: DialogProps<GoalEditDraft>) {
  const { t } = useI18n()
  const textarea = useRef<HTMLTextAreaElement | null>(null)
  const { error, saving, submit } = useSubmit(ctrl, onSave)
  const busy = pending || saving
  const text = draft.text.trim()
  const canSave = !busy && !blocker && text !== '' && text !== draft.round.title.trim()

  const track = (node: HTMLTextAreaElement) =>
    onChange({ ...draft, text: node.value, selectionStart: node.selectionStart, selectionEnd: node.selectionEnd })

  return (
    <Dialog onOpenChange={open => !open && !busy && onCancel()} open>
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
            <Button disabled={busy} onClick={onCancel} type="button" variant="ghost">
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

function CriterionDialog({
  blocker,
  busy: pending,
  ctrl,
  draft,
  onCancel,
  onChange,
  onSave
}: DialogProps<GoalCriterionDraft>) {
  const { t } = useI18n()
  const { error, saving, submit } = useSubmit(ctrl, onSave)
  const busy = pending || saving
  const text = draft.text.trim()
  const canSave = !busy && !blocker && text !== ''

  return (
    <Dialog onOpenChange={open => !open && !busy && onCancel()} open>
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
            <Button disabled={busy} onClick={onCancel} type="button" variant="ghost">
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
