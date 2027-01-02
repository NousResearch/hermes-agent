/** Inbox page: finished scheduled-job results, plus their new-result alerts. */
export interface InboxCopy {
  title: string
  /** Badge aria-label on the sidebar row. */
  unreadCount: (count: number) => string
  loading: string
  /** First list failed; shown above a Retry button. */
  loadFailed: string
  /** Under `loadFailed` when no visible agent's Hermes offers the Inbox, whatever its version. */
  unsupported: string
  emptyTitle: string
  emptyDesc: string
  /** Chip on a run the scheduler is still executing. */
  running: string
  /** The list's two tabs: every result, or only `unread` ones. */
  all: string
  unread: string
  /** The Unread tab with nothing left in it, and the button back to every result. */
  caughtUp: string
  showAll: string
  /** The line under a routine's newest result: how many older ones are folded below it, */
  earlierResults: (count: number) => string
  /** and how many of those failed or still run (`unreadCount` says how many are unread). */
  failedCount: (count: number) => string
  runningCount: (count: number) => string
  /** Stand-in when a run finished without response text. */
  noPreview: string
  /** Names a row's menu and its button. */
  rowActions: (name: string) => string
  refresh: string
  refreshing: string
  markReadFailed: string
  /** Mark all as read left some (or all) results unread. */
  markAllReadFailed: string
  /** Alert title when several results landed at once. */
  newResultsTitle: (count: number) => string
  newResultsBody: string
  /** An alert's result was deleted before the alert was clicked. */
  resultGone: string
  /** What needs the user's answer, above the results. */
  waiting: InboxWaitingCopy
}

export interface InboxWaitingCopy {
  title: string
  /** Badge aria-label on the sidebar row. */
  count: (count: number) => string
  kinds: Record<'approval' | 'card' | 'lost_turn' | 'question', string>
  /** What the item holds up; the count is the messages or cards behind it. */
  blocks: Record<'chat' | 'nothing' | 'queue' | 'task' | 'turn', (held: number) => string>
  /** An approval's and an interrupted turn's buttons. */
  choices: Record<string, string>
  /** Stand-in for a chat with no title. */
  untitled: string
  answerLabel: string
  openChat: string
  /** Drops a question without answering it. */
  dismiss: string
  alreadyAnswered: (answer: string) => string
  /** The person wrote in its chat since, which closed the question. */
  inChat: string
  /** On an approval whose details only its card in the chat shows; the row offers Deny and Open chat. */
  seeChat: string
  gone: string
  answerFailed: string
}
