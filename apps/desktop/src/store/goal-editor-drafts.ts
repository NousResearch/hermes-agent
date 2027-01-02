import { atom } from 'nanostores'

/**
 * Open goal-card dialogs (Edit goal, Add criterion) with their unsaved text, owned by the chat and
 * not by the goal card.
 *
 * A dropped connection or a cold resume unbinds the chat's runtime for a while: the status stack has
 * no session-control entry, the goal card unmounts, and it comes back under a new runtime id. The
 * dialogs render from this store in a host that stays mounted while the chat is selected, so they
 * stay open and editable through that gap. Entries are keyed by the chat's OWNER key
 * (`sessionOwnerKey`: machine, profile, durable id), so two machines or profiles holding chats with
 * the same stored id and the same goal title never share a dialog.
 *
 * Each draft carries its own id and the goal ROUND it was opened against (title + created_at):
 * saving re-reads the owner and refuses a different round, and finishing a save or a cancel removes
 * exactly that draft, never a newer one. Nothing here is ever sent on its own.
 */
export interface GoalRound {
  title: string
  /** The goal's `created_at`: a goal replaced with the very same text is another round. */
  createdAt: null | number
}

interface DraftBase {
  /** Identity of this open dialog: a save or cancel finishes only the draft it started from. */
  id: string
  round: GoalRound
  text: string
}

export interface GoalEditDraft extends DraftBase {
  selectionStart: number
  selectionEnd: number
}

export type GoalCriterionDraft = DraftBase

export interface GoalDialogDrafts {
  edit?: GoalEditDraft
  criterion?: GoalCriterionDraft
}

export type GoalDialogSlot = keyof GoalDialogDrafts

export const $goalDialogDrafts = atom<Readonly<Record<string, GoalDialogDrafts>>>({})

/** Which mounted host presents each owner's dialogs: two panes of one chat must not portal it twice. */
export const $goalDialogPresenters = atom<Readonly<Record<string, string>>>({})

const NO_DRAFTS: GoalDialogDrafts = Object.freeze({})
let draftSerial = 0

export function newGoalDraftId(): string {
  draftSerial += 1

  return `goal-draft-${Date.now().toString(36)}-${draftSerial}`
}

function update(key: null | string | undefined, slot: GoalDialogSlot, value: GoalDialogDrafts[GoalDialogSlot]) {
  if (!key) {
    return
  }

  const { [key]: current = NO_DRAFTS, ...rest } = $goalDialogDrafts.get()
  const next: GoalDialogDrafts = { ...current, [slot]: value }

  if (!value) {
    delete next[slot]
  }

  $goalDialogDrafts.set(next.edit || next.criterion ? { ...rest, [key]: next } : rest)
}

export function setGoalEditDraft(key: null | string | undefined, draft: GoalEditDraft): void {
  update(key, 'edit', draft)
}

export function setGoalCriterionDraft(key: null | string | undefined, draft: GoalCriterionDraft): void {
  update(key, 'criterion', draft)
}

/** Ends one open dialog wherever its owner key moved to. A newer draft (another id, or text typed
 *  after the save was sent) is left alone. */
export function finishGoalDialogDraft(slot: GoalDialogSlot, id: string, text?: string): void {
  for (const [key, drafts] of Object.entries($goalDialogDrafts.get())) {
    const draft = drafts[slot]

    if (draft?.id === id && (text === undefined || draft.text === text)) {
      update(key, slot, undefined)
    }
  }
}

/** The current draft with this id, wherever its owner key moved to. */
export function goalDialogDraftById(slot: GoalDialogSlot, id: string): DraftBase | undefined {
  for (const drafts of Object.values($goalDialogDrafts.get())) {
    if (drafts[slot]?.id === id) {
      return drafts[slot]
    }
  }

  return undefined
}

/** Moves one chat's open dialogs to the key its conversation now answers to (compression tip → lineage root). */
export function moveGoalDialogDrafts(from: string, to: string): void {
  const { [from]: moved, ...rest } = $goalDialogDrafts.get()

  if (moved && from !== to && !rest[to]) {
    $goalDialogDrafts.set({ ...rest, [to]: moved })
  }
}

/** *host* presents *key*'s dialogs unless another mounted host already does. */
export function claimGoalDialogPresenter(key: string, host: string): void {
  const presenters = $goalDialogPresenters.get()

  if (!presenters[key]) {
    $goalDialogPresenters.set({ ...presenters, [key]: host })
  }
}

export function releaseGoalDialogPresenter(key: string, host: string): void {
  const { [key]: holder, ...rest } = $goalDialogPresenters.get()

  if (holder === host) {
    $goalDialogPresenters.set(rest)
  }
}
