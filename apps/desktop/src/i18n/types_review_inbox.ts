/** The Review pane's pull-request inbox: open PRs sorted by why they are yours. */
export interface ReviewInboxCopy {
  /** Section heading in the Review pane. */
  title: string
  refresh: string
  filterAll: string
  filterPersonal: string
  filterTeam: string
  filterAssigned: string
  filterAuthored: string
  filterPinned: string
  pin: string
  unpin: string
  draft: string
  empty: string
  /** gh missing, signed out, no GitHub remote, or a repo on another machine. */
  unavailable: string
}
