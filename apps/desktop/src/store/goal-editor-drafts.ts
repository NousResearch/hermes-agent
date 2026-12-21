import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

/**
 * Open goal-card dialogs (Edit goal, Add criterion) with their unsaved text, kept outside the card.
 *
 * A dropped or recovering connection can unmount the goal card: the chat's runtime is unbound while
 * the session re-resumes, so the status stack has no control entry for a moment and comes back
 * keyed by a fresh runtime id. Component state dies with that unmount, which closed the editor and
 * threw the user's text away. Entries here are keyed by the chat's stored session id, so the card
 * that mounts again for the same chat reopens the same dialog with the same text and caret.
 * Nothing here is ever sent on its own: saving stays an explicit click.
 */
export interface GoalEditDraft {
  /** The goal title this edit started from; sent as `expected_title` so a changed goal is refused. */
  originalTitle: string
  text: string
  selectionStart: number
  selectionEnd: number
}

export interface GoalCriterionDraft {
  text: string
}

export interface GoalDialogDrafts {
  edit?: GoalEditDraft
  criterion?: GoalCriterionDraft
}

export const $goalDialogDrafts = atom<Readonly<Record<string, GoalDialogDrafts>>>({})

export function goalDialogDrafts(key: string | null | undefined): GoalDialogDrafts | undefined {
  return key ? $goalDialogDrafts.get()[key] : undefined
}

function update(key: string, next: GoalDialogDrafts): void {
  const { [key]: _previous, ...rest } = $goalDialogDrafts.get()

  $goalDialogDrafts.set(next.edit || next.criterion ? { ...rest, [key]: next } : rest)
}

export function setGoalEditDraft(key: string | null | undefined, draft: GoalEditDraft | null): void {
  if (!key) {
    return
  }

  const { edit: _edit, ...current } = goalDialogDrafts(key) ?? {}
  update(key, draft ? { ...current, edit: draft } : current)
}

export function setGoalCriterionDraft(key: string | null | undefined, draft: GoalCriterionDraft | null): void {
  if (!key) {
    return
  }

  const { criterion: _criterion, ...current } = goalDialogDrafts(key) ?? {}
  update(key, draft ? { ...current, criterion: draft } : current)
}

/** One chat's open goal dialogs, with setters bound to it (the goal card's view of this store). */
export function useGoalDialogDrafts(key: string) {
  const drafts = useStore($goalDialogDrafts)[key]
  const criterion = drafts?.criterion

  return {
    editDraft: drafts?.edit,
    criterionOpen: Boolean(criterion),
    criterionText: criterion?.text ?? '',
    setCriterionText: (text: string) => setGoalCriterionDraft(key, { text }),
    setCriterionOpen: (open: boolean) => setGoalCriterionDraft(key, open ? (criterion ?? { text: '' }) : null),
    setEditDraft: (draft: GoalEditDraft | null) => setGoalEditDraft(key, draft)
  }
}
