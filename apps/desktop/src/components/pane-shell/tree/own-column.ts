/** Columns the user built from tabs dragged out of the redesign's side panel. The panel's owner
 *  (app/redesign/developer-tool-panel.ts) answers; the pane tree only asks, so a side toggle folds
 *  the panel's side and leaves such a column on screen. */
let isOwnColumn: (paneIds: readonly string[]) => boolean = () => false

export function provideOwnColumn(answer: (paneIds: readonly string[]) => boolean): void {
  isOwnColumn = answer
}

/** Which side of the main surfaces the column holding `paneId` stands on; null among them, for a pane in
 *  no column, and for a right-hand column of the user's own. */
export function sideOfColumn(
  columns: readonly (readonly string[])[],
  paneId: string,
  isMain: (paneId: string) => boolean
): 'left' | 'right' | null {
  const index = columns.findIndex(ids => ids.includes(paneId))
  const main = columns.flatMap((ids, i) => (ids.some(isMain) ? [i] : []))

  if (index < 0 || main.length === 0) {
    return null
  }

  if (index < main[0]!) {
    return 'left'
  }

  return index > main.at(-1)! && !isOwnColumn(columns[index]!) ? 'right' : null
}
