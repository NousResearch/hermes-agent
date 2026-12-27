import type { InboxCopy } from './types_inbox'

export const enInbox: InboxCopy = {
  title: 'Inbox',
  unreadCount: (count: number) => `${count} unread`,
  loading: 'Loading inbox…',
  loadFailed: "Couldn't load the inbox",
  emptyTitle: 'No results yet',
  emptyDesc:
    "This Inbox shows results that this profile's scheduled jobs send here. Check a job's delivery settings and recent runs in Scheduled jobs.",
  running: 'Running',
  unread: 'Unread',
  noPreview: 'Finished without a response.',
  refresh: 'Refresh',
  refreshing: 'Refreshing…',
  markReadFailed: 'Could not mark the result as read',
  newResultsTitle: (count: number) => `${count} new scheduled job results`,
  newResultsBody: 'Open the Inbox to read them.',
  sidebarLayout: 'Sidebar layout',
  results: 'Inbox results',
  selectPrompt: 'Select a result to read it.',
  openChat: 'Open chat',
  viewRun: 'View run',
  runningNote: 'Still running. You can watch it, and reply once it finishes.',
  searchResults: 'Search results',
  searchPlaceholder: 'Search results',
  unreadOnly: 'Unread only',
  noMatches: 'No results match your search.',
  clearSearch: 'Clear search',
  noUnread: 'No unread results.',
  backToChats: 'Back to chats',
  openTable: 'Open Inbox table'
}
