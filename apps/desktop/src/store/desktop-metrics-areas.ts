/** When each area was opened, for the `quick_close` signal (an area closed within 5 s of opening).
 *  In this window's memory only. */

const QUICK_CLOSE_MS = 5000

const openedAt = new Map<string, number>()
let restoring = false

/** Run a change that brings a whole arrangement back (Show right sidebar, a layout pick). The panes
 *  it opens were not asked for one by one, so hiding them again says nothing about any of them. */
export function asPanelRestore(run: () => void): void {
  const outer = restoring
  restoring = true

  try {
    run()
  } finally {
    restoring = outer
  }
}

export function markAreaOpened(area: string, now: number): void {
  if (!restoring) {
    openedAt.set(area, now)
  }
}

/** Forget the area's opening; true when it closed soon enough after it to count. */
export function closedQuickly(area: string, now: number): boolean {
  const at = openedAt.get(area)

  openedAt.delete(area)

  return at !== undefined && now - at < QUICK_CLOSE_MS
}

export const forgetOpenedAreas = (): void => openedAt.clear()
