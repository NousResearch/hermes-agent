import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

/**
 * Open goal-card dialogs (Edit goal, Add criterion) with their unsaved text, owned by the chat and
 * not by the goal card.
 *
 * A dropped connection or a cold resume unbinds the chat's runtime for a while: the status stack has
 * no session-control entry, the goal card unmounts, and it comes back under a new runtime id. The
 * dialogs render from this store in a host that stays mounted while the chat is selected, so they
 * stay open and editable through that gap. Entries are keyed by the chat's OWNER key
 * (`sessionOwnerKey`: machine, profile, stored id), so two machines or profiles holding chats with
 * the same stored id and the same goal title never share a dialog.
 *
 * Nothing here is ever sent on its own: saving stays an explicit click, and each dialog carries the
 * goal title it was opened against so a replaced goal is refused instead of edited.
 */
export interface GoalEditDraft {
  /** The goal title this edit started from; sent as `expected_title`. */
  originalTitle: string
  text: string
  selectionStart: number
  selectionEnd: number
}

export interface GoalCriterionDraft {
  /** The goal title the criterion was written for; sent as `expected_title`. */
  goalTitle: string
  text: string
}

export interface GoalDialogDrafts {
  edit?: GoalEditDraft
  criterion?: GoalCriterionDraft
}

export const $goalDialogDrafts = atom<Readonly<Record<string, GoalDialogDrafts>>>({})

const NO_DRAFTS: GoalDialogDrafts = Object.freeze({})

function update(key: null | string | undefined, slot: keyof GoalDialogDrafts, value: GoalDialogDrafts[typeof slot]) {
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

export function setGoalEditDraft(key: null | string | undefined, draft: GoalEditDraft | null): void {
  update(key, 'edit', draft ?? undefined)
}

export function setGoalCriterionDraft(key: null | string | undefined, draft: GoalCriterionDraft | null): void {
  update(key, 'criterion', draft ?? undefined)
}

/** One chat's open goal dialogs. */
export function useGoalDialogDrafts(key: null | string): GoalDialogDrafts {
  return useStore($goalDialogDrafts)[key ?? ''] ?? NO_DRAFTS
}
