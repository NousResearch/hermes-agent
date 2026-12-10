import type { InboxCopy } from './types_inbox'

export const enInbox: InboxCopy = {
  fromChat: 'In your chat',
  messageGone: 'That message is no longer in the chat. It may have been deleted or summarized.',
  openFailed: "Couldn't open that chat",
  hermesEntry: 'Hermes',
  hermesEntryHint: 'Your ongoing chat',
  title: 'Inbox',
  unreadCount: (count: number) => `${count} unread`,
  loading: 'Loading inbox…',
  loadFailed: "Couldn't load the inbox",
  emptyTitle: 'No results yet',
  emptyDesc:
    "Messages from Hermes and your bots, and results your scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs.",
  running: 'Running',
  unread: 'Unread',
  noPreview: 'Finished without a response.',
  refresh: 'Refresh',
  refreshing: 'Refreshing…',
  markReadFailed: 'Could not mark the result as read',
  newResultsTitle: (count: number) => `${count} new scheduled job results`,
  newResultsBody: 'Open the Inbox to read them.'
}
