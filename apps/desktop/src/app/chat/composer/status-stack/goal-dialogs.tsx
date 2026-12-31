import { JsonRpcGatewayError } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type FormEvent, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'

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
import { gatewayFailureText } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessions, idsShareLineage, resolveComposerSessionKey } from '@/store/session'
import {
  $sessionControlBySession,
  readFreshSessionControl,
  runSessionControlAction,
  type SessionControlActionArgs,
  type SessionControlGoal
} from '@/store/session-control'
import type { SessionInfo } from '@/types/hermes'

import { useSessionValue } from './session-control-utils'

type Ctrl = ReturnType<typeof useI18n>['t']['statusStack']['control']

interface GoalDialogsHostProps {
  /** `useStatusBinding().ownerRouteKey`: the routed owner of this pane's chat. */
  ownerRouteKey?: string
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
export function useGoalDialogOwner(
  storedSessionId: null | string,
  runtimeId: null | string,
  ownerRouteKey = ''
): GoalDialogOwner {
  const scope = useComposerScope()
  const activeProfile = useStore($activeGatewayProfile)
  useAmbientOwnerConnectionId() // re-key when the window's machine changes
  // The chat's routed owner (a pop-out visit's explicit profile, not the window pin) when the route
  // names one; else the surface's scope, else the window's own machine and profile.
  const [routeConnection, routeProfile] = ownerRouteKey ? (JSON.parse(ownerRouteKey) as [string, string]) : []
  const connectionId = routeConnection ?? scope.connectionId ?? null
  const profile = routeProfile ?? scope.profile ?? activeProfile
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

/** A new binding even on a warm reconnect with the same ids. */
interface GoalBinding {
  ownerKey: string
  runtimeId: string
  missing: boolean
  title?: string
  createdAt?: number
  done: boolean
}

/** What the owner said when this host last read it, fresh, over the live link. */
type OwnerRead = null | SessionControlGoal

/** Automatic re-reads after a failed one (1 s, 2 s, 4 s); the dialog's Retry is the manual path. */
const OWNER_READ_RETRIES = 3

/**
 * A fresh, successful read of the owner, redone every time the link to the owning machine (re)opens
 * or the runtime changes, even for an unchanged runtime id (a warm reconnect). A cached snapshot is
 * never trusted to enable Save; a failed read keeps Save waiting, and is retried: a few times on its
 * own and on demand. A shared refresh showing a goal can bring the next scheduled probe forward,
 * never restart its budget or invalidate a matching read.
 */
function useFreshOwnerRead(epoch: GoalBinding | null, revision?: string) {
  // Undefined means awaiting the first read. Null means unavailable, not a confirmed clear.
  const [read, setRead] = useState<{ epoch: typeof epoch; goal: OwnerRead }>()
  const [request, setRequest] = useState<{ epoch: typeof epoch; delayed: boolean }>()
  const scheduled = useRef<(() => void) | null>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a one-shot timer callback, not an atom mirror
  useEffect(() => {
    if (!epoch) {
      return
    }

    const { runtimeId } = epoch
    let live = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const schedule = (n: number) => {
      if (n >= OWNER_READ_RETRIES) {
        return
      }
      const run = () => {
        clearTimeout(timer)
        scheduled.current = null
        void refresh(n + 1)
      }
      scheduled.current = run
      timer = setTimeout(run, 1000 * 2 ** n)
    }
    const refresh = async (n: number) => {
      const goal = await readFreshSessionControl(runtimeId).then(
        snapshot => snapshot.goal ?? null,
        () => null
      )
      if (!live) {
        return
      }

      setRead({ epoch, goal })
      if (!goal) {
        schedule(n)
      }
    }

    if (request?.epoch === epoch && request.delayed) {
      schedule(0)
    } else {
      void refresh(0)
    }

    return () => {
      live = false
      scheduled.current = null
      clearTimeout(timer)
    }
  }, [epoch, request])

  useEffect(() => {
    if (revision && epoch && !epoch.missing) {
      scheduled.current?.()
    }
  }, [epoch, revision])

  return {
    read: read?.epoch === epoch ? read.goal : undefined,
    retry: () => setRequest({ epoch, delayed: false }),
    // Never retry the mutation. A missing pre-write read starts the same bounded read-only recovery.
    reportPrewrite: (goal: OwnerRead) => {
      setRead({ epoch, goal })
      if (!goal) {
        setRequest({ epoch, delayed: true })
      }
    }
  }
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
  read: OwnerRead | undefined
  runtimeId: null | string
  live: null | SessionControlGoal | undefined
}

/** Why Save waits, or null when a fresh read of the live owner holds this very goal round. */
function saveBlocker({ linkOpen, live, read, runtimeId }: Readiness, round: GoalRound, ctrl: Ctrl, paused: string) {
  if (!linkOpen || !runtimeId) {
    return paused
  }

  // The live entry tracks events after the read: a goal replaced since then is caught here too.
  if (live && !isSameGoalRound(live, round)) {
    return ctrl.goalChangedReopen
  }

  if (!read) {
    return paused
  }

  return isSameGoalRound(read, round) ? null : ctrl.goalChangedReopen
}

type GuardField = 'expected_created_at' | 'expected_title'

/**
 * True only when a gateway predating the guard *field* refused exactly that key before touching the
 * goal: the TUI gateway's admission (`registry.py::validate_params`, 4000 naming `args.<field>`), the
 * canonical dispatcher's contract check (`invalid_params` whose `fields` are exactly that key), or
 * the older canonical handler that refuses either extra guard before dispatch with a bare 4001
 * `invalid_params`. Anything else (a replaced goal carries a detail) is final.
 */
function refusedGuardField(error: unknown, field: GuardField): boolean {
  if (!(error instanceof JsonRpcGatewayError)) {
    return false
  }

  const data = (error.data ?? {}) as { detail?: unknown; fields?: unknown; reason?: unknown }

  if (error.code === 4000) {
    return error.message.includes(`invalid params for session.control: args.${field}:`)
  }

  if (data.reason !== 'invalid_params' || data.detail) {
    return false
  }

  if (Array.isArray(data.fields)) {
    return data.fields.length === 1 && data.fields[0] === `args.${field}`
  }

  return error.code === 4001 && error.message === 'invalid_params' && Object.keys(data).length === 1
}

interface Commit {
  reportPrewrite: (goal: OwnerRead) => void
  action: 'goal.edit' | 'subgoal.add'
  draftId: string
  /** The draft's exact text when Save was clicked: finishing never removes newer typing. */
  raw: string
  round: GoalRound
  slot: GoalDialogSlot
  text: string
}

/** The guards to send, strongest first. A weaker form is sent only after a refusal of exactly the
 *  key it drops (`drops`), so nothing is ever sent twice for an ambiguous error. */
function guardLadder(c: Commit): { args: SessionControlActionArgs; drops?: GuardField }[] {
  const { createdAt, title } = c.round
  const ladder: { args: SessionControlActionArgs; drops?: GuardField }[] = []

  if (createdAt !== null) {
    ladder.push({ args: { expected_created_at: createdAt, expected_title: title, text: c.text } })
  }

  ladder.push({
    args: { expected_title: title, text: c.text },
    drops: createdAt !== null ? 'expected_created_at' : undefined
  })

  if (c.action === 'subgoal.add') {
    ladder.push({ args: { text: c.text }, drops: 'expected_title' })
  }

  return ladder
}

/**
 * Explicit save: re-read the owner (must succeed), check the goal round and that the draft is still
 * the one being sent, then send with the round's guards (`expected_title`, `expected_created_at`).
 * Only when an older gateway refuses a guard key itself (nothing applied) is the same check redone
 * and the next weaker form sent, once each. Finishing removes exactly this draft, and only while it
 * still holds the submitted text: typing after Save (in another pane, after a handoff) is kept.
 */
async function commitGoalDialog(runtimeId: string, stillBound: () => boolean, c: Commit) {
  const [first, ...weaker] = guardLadder(c)
  let args = first.args

  for (;;) {
    if (!stillBound()) {
      throw new Error('This dialog changed while saving. Review it and save again.')
    }

    const snapshot = await readFreshSessionControl(runtimeId)
    const draft = goalDialogDraftById(c.slot, c.draftId)

    if (!stillBound() || draft?.text.trim() !== c.text) {
      throw new Error('This dialog changed while saving. Review it and save again.')
    }

    if (!isSameGoalRound(snapshot.goal, c.round)) {
      c.reportPrewrite(snapshot.goal ?? null)
      if (!snapshot.goal || snapshot.goal.status === 'done') {
        return
      }

      throw new Error('Goal changed. Reopen the editor to see the current goal.')
    }

    try {
      await runSessionControlAction(runtimeId, c.action, args)

      break
    } catch (error) {
      const next = weaker.shift()

      if (!next?.drops || !refusedGuardField(error, next.drops)) {
        throw error
      }

      args = next.args
    }
  }

  finishGoalDialogDraft(c.slot, c.draftId, c.raw)
}

/**
 * The goal card's Edit goal and Add criterion dialogs, mounted above the transient goal card. The
 * card disappears whenever the chat's runtime is unbound (a dropped connection, a cold resume) and
 * returns under a new runtime id; these dialogs stay mounted, focused and editable the whole time,
 * and only an explicit Save, after a fresh read of the reconnected owner shows the same goal round,
 * writes anything. Only an explicit terminal state ends a dialog: a cleared goal and a compression
 * tip whose goal hasn't arrived yet both read as null.
 */
export function GoalDialogsHost({ ownerRouteKey, runtimeId, storedSessionId }: GoalDialogsHostProps) {
  const { t } = useI18n()
  const owner = useGoalDialogOwner(storedSessionId, runtimeId, ownerRouteKey)
  const { ownerKey } = owner
  const ctrl = t.statusStack.control
  const { drafts, presenting } = useOwnedDrafts(owner)
  const entry = useSessionValue($sessionControlBySession, runtimeId)
  const linkOpen = useMachineLinkOpen(owner.connectionId)
  const active = presenting && Boolean(drafts) && linkOpen
  // Only the owner and goal round invalidate a pending Save. A revision can change for
  // every turn, heartbeat or loop tick without the goal being replaced.
  const live = entry?.snapshot?.goal
  const missing = live === null
  const title = live?.title
  const createdAt = live?.created_at
  const done = live?.status === 'done'
  const binding = useMemo(
    () => (active && ownerKey && runtimeId ? { ownerKey, runtimeId, missing, title, createdAt, done } : null),
    [active, ownerKey, runtimeId, missing, title, createdAt, done]
  )
  const current = useRef(binding)
  useLayoutEffect(() => {
    current.current = binding

    return () => {
      current.current = null
    }
  }, [binding])
  const { read, retry, reportPrewrite } = useFreshOwnerRead(binding, entry?.snapshot?.revision)
  const pending = Boolean(entry?.pendingAction)
  const edit = drafts?.edit
  const criterion = drafts?.criterion
  const ended = presenting && read?.status === 'done'

  useEffect(() => {
    if (ended) {
      edit && finishGoalDialogDraft('edit', edit.id)
      criterion && finishGoalDialogDraft('criterion', criterion.id)
    }
  }, [criterion, edit, ended])

  if (!presenting) {
    return null
  }

  const readiness: Readiness = { linkOpen, live, read, runtimeId }
  const blocker = (round: GoalRound) => saveBlocker(readiness, round, ctrl, t.desktop.chatUpdatesPaused)
  // The manual path: a read that failed (and is not being retried on its own any more) can be redone.
  const onRetry = linkOpen && read === null ? retry : undefined

  const save =
    (slot: GoalDialogSlot, action: Commit['action'], draft: { id: string; round: GoalRound }) => (text: string) =>
      commitGoalDialog(runtimeId ?? '', () => binding !== null && current.current === binding, {
        action,
        reportPrewrite,
        draftId: draft.id,
        raw: goalDialogDraftById(slot, draft.id)?.text ?? text,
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
          onRetry={onRetry}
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
          onRetry={onRetry}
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
      setError(gatewayFailureText(err) ?? ctrl.actionFailed(err instanceof Error ? err.message : String(err)))
    } finally {
      setSaving(false)
    }
  }

  return { error, saving, submit }
}

function DialogNotes({
  blocker,
  error,
  onRetry
}: {
  blocker: null | string
  error: null | string
  onRetry?: () => void
}) {
  const { t } = useI18n()

  return (
    <>
      {blocker && (
        <div className="text-xs text-muted-foreground" data-slot="goal-dialog-waiting" role="status">
          {blocker}
          {onRetry && (
            <Button className="ml-2 h-auto p-0 text-xs" onClick={onRetry} type="button" variant="link">
              {t.common.retry}
            </Button>
          )}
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
  /** Re-read the owner after a failed read; Save stays disabled until a read succeeds. */
  onRetry?: () => void
  onSave: (text: string) => Promise<unknown>
}

function GoalEditor({
  blocker,
  busy: pending,
  ctrl,
  draft,
  onCancel,
  onChange,
  onRetry,
  onSave
}: DialogProps<GoalEditDraft>) {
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
          <DialogNotes blocker={blocker} error={error} onRetry={onRetry} />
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
  onRetry,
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
          <DialogNotes blocker={blocker} error={error} onRetry={onRetry} />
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
