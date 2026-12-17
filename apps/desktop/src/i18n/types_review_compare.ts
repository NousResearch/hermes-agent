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
  /** The ref stayed put but this branch's merge base with it moved (HEAD merged or rebased). */
  baseMoved: (ref: string, sha: string) => string
  /** HEAD gained commits past the pinned tip; the comparison still ends at the pinned one. */
  tipMoved: (head: string) => string
  refGone: (ref: string) => string
  useNewBase: string
  /** Re-pin the same base up to the current HEAD. */
  useNewTip: string
  unavailable: string
  clear: string
  askReview: string
  /** The read-only review request prefilled into the composer; the user adds criteria and sends. */
  /** `command`: the exact read-only git command (reviewReadCommand); `snapshot`: it reads Hermes
   *  turn snapshots through the private store, so the prompt says what that setting is for. */
  askReviewPrompt: (repo: string, what: string, command: string, snapshot: boolean) => string
}
