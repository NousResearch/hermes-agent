import { Codecs, persistentAtom } from '@/lib/persisted'

/** Registered in `lib/ui-preferences/keys.ts` as a shared key, which is what makes
 *  `persistentAtom` follow this preference live across windows instead of at reload. */
const TURN_WORK_FOLD_STORAGE_KEY = 'hermes.desktop.turnWorkFold.v1'

/**
 * Whether a finished turn's work folds into a "Worked for" line at all.
 *
 * On (the shipped default) a settled turn collapses into that line, which the reader can open.
 * Off leaves every thought row, tool row and note exactly where the live turn put them — the
 * transcript reads the same after the turn as while it ran. Only finished turns are affected:
 * a running turn is always row-per-step, and with tool activity off (`display.tool_progress`)
 * nothing folds in the first place.
 *
 * This is not the sibling of "Collapse thinking by default". That one decides how a *live*
 * thought renders; the fold decides what a *settled* turn keeps, and it takes thought rows with
 * the tool rows. A reader who turned collapse-thinking off and still cannot find the reasoning
 * is hitting the fold, not the thinking setting — which is why this is a separate switch.
 *
 * The fold is a summary of the work. Some readers read the work rather than a summary of it, and
 * for them the summary is exactly what removes the thing they came to read.
 */
export const $turnWorkFold = persistentAtom<boolean>(
  TURN_WORK_FOLD_STORAGE_KEY,
  true,
  Codecs.json<boolean>(value => (typeof value === 'boolean' ? value : true))
)

export function setTurnWorkFold(value: boolean): void {
  $turnWorkFold.set(value)
}
