/** Whose a pane's spot is in the redesign: the sidebar's column, or one of the user's own. The sidebar's
 *  owner (app/redesign/developer-tool-panel.ts) answers; the pane tree only asks, so a side toggle folds
 *  the whole sidebar, a Browser in it included, and leaves the user's columns on screen. */
export type SpotOwner = 'sidebar' | 'user' | null

let ownerOf: (paneId: string) => SpotOwner = () => null

export function provideSpotOwner(answer: (paneId: string) => SpotOwner): void {
  ownerOf = answer
}

/** Which side of the main surfaces the column holding `paneId` stands on; null among them, for a pane in
 *  no column, and for a right-hand column of the user's own. */
export function sideOfColumn(
  columns: readonly (readonly string[])[],
  paneId: string,
  isMain: (paneId: string) => boolean
): 'left' | 'right' | null {
  const index = columns.findIndex(ids => ids.includes(paneId))
  const main = columns.flatMap((ids, i) => (ids.some(id => isMain(id) && ownerOf(id) !== 'sidebar') ? [i] : []))

  if (index < 0 || main.length === 0) {
    return null
  }

  if (index < main[0]!) {
    return 'left'
  }

  return index > main.at(-1)! && !columns[index]!.some(id => ownerOf(id) === 'user') ? 'right' : null
}
