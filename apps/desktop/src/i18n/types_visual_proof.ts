/** Review pane: visual comparison proof bound to the reviewed checkout. */
export interface VisualProofCopy {
  /** Section label above the receipts. */
  title: string
  /** Verdict chips: the capture matches the approved baseline, differs from it, or could not be judged. */
  match: string
  changed: string
  inconclusive: string
  /** Shown instead of the verdict once the code moved on after the capture. */
  staleCommit: string
  staleWorktree: string
  /** Collapsed badge text once every receipt is out of date. */
  allStale: string
  regions: (count: number) => string
  masked: (count: number) => string
  /** Accessible name of the drawn viewport map with the changed regions. */
  regionMap: (step: string) => string
}
