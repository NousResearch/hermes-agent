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
  /** Header toggle between the default sidebar layout (the results beside a reading pane, in the
   *  chat sidebar on the Portal shell) and the table. */
  sidebarLayout: string
  /** Accessible name of the sidebar layout's result list. */
  results: string
  /** Reading pane before any result is picked. */
  selectPrompt: string
  /** Reading pane action: open the finished result in its chat. */
  openChat: string
  /** Reading pane action for a run still executing: its chat opens view-only. */
  viewRun: string
  runningNote: string
  searchResults: string
  searchPlaceholder: string
  /** Sidebar list toggle: hide results already read. */
  unreadOnly: string
  noMatches: string
  clearSearch: string
  noUnread: string
  /** Portal chat sidebar showing Inbox results: put the chat list back. */
  backToChats: string
  /** Portal chat sidebar showing Inbox results: leave for the Inbox page's table. */
  openTable: string
}
