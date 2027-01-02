import { atom } from 'nanostores'

export interface InputSelection {
  /** Whether the focused input can move one visual row in `dir` (false at visual boundary or when vertical arrows are ignored). */
  canMoveVisualRow?: (dir: -1 | 1) => boolean
  clear: () => void
  collapseToEnd: () => void
  copy: () => void
  /** Where the caret is: the moving end of a selection, unlike `start`/`end`. */
  cursor: number
  cut: () => void
  /** Last non-Up-climb edit/navigation cursor on this input (preserved while climbing Up toward history). */
  editCursor?: number
  end: number
  start: number
  value: string
}

export const $inputSelection = atom<InputSelection | null>(null)

export const setInputSelection = (next: InputSelection | null) => $inputSelection.set(next)

export const getInputSelection = () => $inputSelection.get()

// A cursor the composer's owner wants with the next value it sets (Ctrl+P
// opening or folding a paste, or returning from history to a draft); the
// input otherwise puts an outside value's cursor at the end of the draft.
let placed: null | { cursor: number; value: string } = null

/** Monotonic nonce bumped on every `placeInputCursor` call so a focused input
 *  can consume a same-value placement even when its `value` prop did not change. */
export const $cursorPlacementSeq = atom(0)

export const placeInputCursor = (value: string, cursor: number) => {
  placed = { cursor, value }
  $cursorPlacementSeq.set($cursorPlacementSeq.get() + 1)
}

/** The placed cursor if `value` is the value it was placed for (consumed either way). */
export const takeInputCursor = (value: string) => {
  const hit = placed?.value === value ? placed.cursor : undefined
  placed = null

  return hit
}

/** The placed cursor only if `value` matches; leaves a non-matching placement for a pending value change. */
export const takeMatchingInputCursor = (value: string) => {
  if (placed?.value !== value) {
    return undefined
  }

  const hit = placed.cursor
  placed = null

  return hit
}
