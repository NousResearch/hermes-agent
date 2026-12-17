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
  /** Section of results issued since local midnight; they leave it the next day. */
  today: string
  /** Section of older results (the runs themselves stay listed). */
  earlier: string
  saveAsChat: string
  /** Opens the chat an earlier Save made from this result. */
  openSaved: string
  askFollowUp: string
  /** Opens the follow-up chat already made from this result. */
  openFollowUp: string
  keepFailed: string
  /** Toast after Save as chat made (or found) the chat. */
  savedNotice: string
}
