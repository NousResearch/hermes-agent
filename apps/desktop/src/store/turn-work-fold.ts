import { atom } from 'nanostores'

import { persistStore } from '@/lib/persist-store'
import { chosenBoolean, persistBoolean } from '@/lib/storage'

const TURN_WORK_FOLD_STORAGE_KEY = 'hermes.desktop.turnWorkFold.v1'

/** Desktop-local presentation preference: whether a finished turn's work log folds into one
 *  "Worked for" line at all. On (the shipped default) a settled turn collapses its work — the tool
 *  rows and everything the agent said between them — into that one line, which the reader can open.
 *  Off keeps the work rows and the narration between them in the transcript, exactly as the live turn
 *  showed them. Only a finished turn is affected: work is row-per-step while the turn runs, and
 *  nothing folds while tool activity itself is off (`display.tool_progress`, see `$showToolActivity`).
 *  Sibling: `reasoning-disclosure.ts` (the same choice, about a live thought). The fold is a summary
 *  of the work; some people read the work, and a summary is exactly what takes that reading away. */
const $turnWorkFoldPref = atom(chosenBoolean(TURN_WORK_FOLD_STORAGE_KEY, true))

persistStore($turnWorkFoldPref, (value, options) => persistBoolean(TURN_WORK_FOLD_STORAGE_KEY, value, options), true)

export const $turnWorkFold = $turnWorkFoldPref

export function setTurnWorkFold(value: boolean): void {
  $turnWorkFoldPref.set(value)
}
