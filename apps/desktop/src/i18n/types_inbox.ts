/** Inbox page: finished scheduled-job results, plus their new-result alerts. */
export interface InboxCopy {
  title: string
  /** Badge aria-label on the sidebar row. */
  unreadCount: (count: number) => string
  loading: string
  /** First list failed; shown above a Retry button. */
  loadFailed: string
  emptyTitle: string
  emptyDesc: string
  /** Chip on a run the scheduler is still executing. */
  running: string
  unread: string
  /** Stand-in when a run finished without response text. */
  noPreview: string
  refresh: string
  refreshing: string
  markReadFailed: string
  /** Alert title when several results landed at once. */
  newResultsTitle: (count: number) => string
  newResultsBody: string
  /** Chip on a finished result nobody has marked reviewed yet (reading it does not). */
  needsReview: string
  /** Row action: record the review decision. */
  markReviewed: string
  /** Row action on a reviewed result: back to Needs review. */
  reopen: string
  reviewFailed: string
  /** Chip on a result whose run was archived; it stays in the Inbox. */
  archived: string
  /** Button under the list that loads the next page of older results. */
  older: string
  olderFailed: string
  /** Counts over every result the Inbox keeps, not only the loaded rows. */
  summary: (unread: number, needsReview: number, kept: number) => string
  /** Toast title when a single-result alert click could not open its exact result. */
  alertNotOpenedTitle: string
  /** The alert's result is gone (deleted); the Inbox opened instead. */
  alertResultRemoved: string
  /** The alert's result belongs to another agent than the one on screen. */
  alertOtherOwner: (profile: string) => string
  /** The owner's Inbox could not be read at click time. */
  alertUnavailable: string
}
