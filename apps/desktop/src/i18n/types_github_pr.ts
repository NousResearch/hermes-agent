/** Chat GitHub pull-request links and their hover card. */
export interface GithubPrLinkCopy {
  /** Short state labels: quiet text beside a shortened `PR #N` link, and the card's status pill. */
  stateMerged: string
  stateOpen: string
  stateDraft: string
  stateClosed: string
  /** Accessible name of the branch glyph that leads the card's `head → base` row. */
  branch: string
  /** Accessible name of the lock beside a private repository. */
  privateRepo: string
}
