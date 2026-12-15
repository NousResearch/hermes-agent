/** Review pane: pinned comparisons (one past turn, or the work since a chosen base). */
export interface ReviewCompareCopy {
  /** The compare menu's button label. */
  menu: string
  pastTurns: string
  noTurns: string
  /** A past turn whose snapshots were not recorded (not a repository, too many untracked files). */
  turnNotRecorded: (prompt: string) => string
  untitledTurn: string
  chooseBase: string
  refLabel: string
  refPlaceholder: string
  modeMergeBase: string
  modeCommit: string
  compare: string
  cancel: string
  errorInvalid: string
  errorUnknown: (ref: string) => string
  errorUnrelated: (ref: string) => string
  /** Banner line naming a pinned turn. */
  pinnedTurn: (prompt: string) => string
  /** Banner line naming a pinned base: the ref and the short id it resolved to. */
  pinnedTarget: (ref: string, sha: string) => string
  /** The immutable ends, short ids. */
  range: (base: string, head: string) => string
  readOnly: string
  committedDuringTurn: string
  changedBeforeTurn: string
  movedSameBase: (ref: string, target: string) => string
  movedNewBase: (ref: string, sha: string) => string
  refGone: (ref: string) => string
  useNewBase: string
  unavailable: string
  clear: string
  askReview: string
  /** The read-only review request prefilled into the composer; the user adds criteria and sends. */
  askReviewPrompt: (repo: string, base: string, head: string, what: string) => string
}
