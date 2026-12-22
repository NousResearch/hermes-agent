import { type ComposerEffortPick, launchEffort } from './composer-scope'
import { getNewChatModelSelection, setComposerEffortPick } from './session'

/** The level a new chat is pinned to; '' leaves it to the backend. `$currentReasoningEffort` cannot answer
 *  this: it also mirrors whichever chat is open. */
export const getComposerEffort = (): string => launchEffort(getNewChatModelSelection())

export const getComposerEffortPick = (): ComposerEffortPick | null => getNewChatModelSelection().effortPick ?? null

/** Remember a level the user chose, for new chats on the same model. A choice made in an open chat that
 *  runs another model says nothing about the model new chats launch on. */
export const pickComposerEffort = (model: string, effort: string): void => {
  const effortPick = { effort, model }

  if (launchEffort({ ...getNewChatModelSelection(), effortPick, source: 'manual' })) {
    setComposerEffortPick(effortPick)
  }
}

/** Undo a choice the backend refused, unless a newer one replaced it. */
export const restoreComposerEffortPick = (refused: string, previous: ComposerEffortPick | null): void => {
  if (getComposerEffortPick()?.effort === refused) {
    setComposerEffortPick(previous)
  }
}
