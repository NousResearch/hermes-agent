/** Whose a pane's spot is in the redesign: the sidebar's column, or one of the user's own. The sidebar's
 *  owner (app/redesign/developer-tool-panel.ts) answers; the pane tree only asks, so a side toggle folds
 *  the whole sidebar, a Browser in it included, and leaves the user's columns on screen. */
export type SpotOwner = 'sidebar' | 'user' | null

let ownerOf: (paneId: string) => SpotOwner = () => null

export function provideSpotOwner(answer: (paneId: string) => SpotOwner): void {
  ownerOf = answer
}

let staysOpen = (_side: 'left' | 'right'): boolean => false

/** Whether `side` stays open as Files closes, for what else the chat shows there. Not in classic: the side is Files' own. */
export function provideSideStays(answer: (side: 'left' | 'right') => boolean): void {
  staysOpen = answer
}

export const sideStays = (side: 'left' | 'right'): boolean => staysOpen(side)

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
