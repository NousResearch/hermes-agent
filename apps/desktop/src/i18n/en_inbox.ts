import type { InboxCopy } from './types_inbox'

export const enInbox: InboxCopy = {
  title: 'Inbox',
  unreadCount: (count: number) => `${count} unread`,
  loading: 'Loading inbox…',
  loadFailed: "Couldn't load the inbox",
  unsupported:
    'The Hermes this app is connected to is too old for the Inbox. Update Hermes where it runs, then try again.',
  emptyTitle: 'No results yet',
  emptyDesc:
    "This Inbox shows results that scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs.",
  running: 'Running',
  unread: 'Unread',
  noPreview: 'Finished without a response.',
  refresh: 'Refresh',
  refreshing: 'Refreshing…',
  markReadFailed: 'Could not mark the result as read',
  newResultsTitle: (count: number) => `${count} new scheduled job results`,
  newResultsBody: 'Open the Inbox to read them.'
}
