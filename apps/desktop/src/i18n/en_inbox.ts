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
  needsReview: 'Needs review',
  markReviewed: 'Mark reviewed',
  reopen: 'Reopen',
  reviewFailed: "Couldn't save the review",
  archived: 'Archived',
  older: 'Show older results',
  olderFailed: "Couldn't load older results",
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} unread · ${needsReview} need review · ${kept} kept`
}
