import type { InboxCopy } from './types_inbox'

export const enInbox: InboxCopy = {
  title: 'Inbox',
  unreadCount: (count: number) => `${count} unread`,
  loading: 'Loading inbox…',
  loadFailed: "Couldn't load the inbox",
  unsupported:
    'The Hermes this app is connected to does not offer the Inbox. If it is an older version, update it, then try again.',
  emptyTitle: 'No results yet',
  emptyDesc:
    "This Inbox shows results that scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs.",
  running: 'Running',
  all: 'All',
  unread: 'Unread',
  caughtUp: "You're all caught up",
  showAll: 'Show all results',
  earlierResults: (count: number) => `${count} earlier ${count === 1 ? 'result' : 'results'}`,
  failedCount: (count: number) => `${count} failed`,
  runningCount: (count: number) => `${count} running`,
  noPreview: 'Finished without a response.',
  rowActions: (name: string) => `Actions for ${name}`,
  refresh: 'Refresh',
  refreshing: 'Refreshing…',
  markReadFailed: 'Could not mark the result as read',
  markAllReadFailed: 'Could not mark all results as read',
  newResultsTitle: (count: number) => `${count} new scheduled job results`,
  newResultsBody: 'Open the Inbox to read them.',
  resultGone: 'This result is no longer in the Inbox.'
}
