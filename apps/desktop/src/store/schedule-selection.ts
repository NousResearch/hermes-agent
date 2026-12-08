import { atom } from 'nanostores'

/** What a batched schedule card needs to name its selection. */
export interface ScheduleSelectionTarget {
  jobs?: readonly { index: number }[]
  requestId?: string
  sessionId?: null | string
}

/**
 * Which jobs of a batched schedule card are kept, keyed by the card's request, never by the
 * component that paints it: a card that remounts (a new approval event, a stack refresh, a second
 * copy of the same request) shows the same ticks, and every way of allowing it (the card's button,
 * Enter, a native notification's Allow) sends the selection the screen shows. Absent = every job.
 */
// An atom replaced on every change (not a map mutated in place), so a subscribed card always repaints.
export const $scheduleSelections = atom<Readonly<Record<string, readonly number[]>>>({})

const keyOf = ({ requestId, sessionId }: ScheduleSelectionTarget) => `${sessionId ?? ''}\u0000${requestId ?? ''}`

/** The 1-based jobs the card keeps, in card order; every job until the user unticks one. `selections`
 *  is a snapshot of the store: a component passes the value it subscribed to, so a memoizing compiler
 *  sees the dependency. */
export function scheduleSelection(
  target: ScheduleSelectionTarget,
  selections: Readonly<Record<string, readonly number[]>> = $scheduleSelections.get()
): number[] {
  const all = (target.jobs ?? []).map(job => job.index)
  const kept = selections[keyOf(target)]

  return kept ? all.filter(index => kept.includes(index)) : all
}

export function toggleScheduleJob(target: ScheduleSelectionTarget, index: number): void {
  const kept = new Set(scheduleSelection(target))

  if (!kept.delete(index)) {
    kept.add(index)
  }

  $scheduleSelections.set({ ...$scheduleSelections.get(), [keyOf(target)]: [...kept] })
}

export function clearScheduleSelection(target: ScheduleSelectionTarget): void {
  const { [keyOf(target)]: _answered, ...rest } = $scheduleSelections.get()
  $scheduleSelections.set(rest)
}
