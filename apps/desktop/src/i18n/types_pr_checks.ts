/** Review pane: the branch PR's CI checks row above the commit bar. */
export interface PrChecksCopy {
  /** Accessible name of the row's PR link, e.g. `PR #42`. */
  pr: (n: number) => string
  passing: (total: number) => string
  incomplete: string
  counts: (passed: number, skipped: number) => string
  failing: (failed: number, total: number) => string
  pending: (pending: number, total: number) => string
  none: string
  /** gh could not answer (signed out, offline): the state of the checks is not known. */
  unknown: string
  /** The PR's head on GitHub is not the local HEAD, so its checks describe another commit. */
  outdated: (sha: string) => string
  refresh: string
  /** Accessible name / tooltip of a failing check's log link. */
  openLog: (name: string) => string
  /** "+N more" after the listed failing checks. */
  moreFailed: (n: number) => string
}
