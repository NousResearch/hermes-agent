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
  resultGone: 'This result is no longer in the Inbox.',
  waiting: {
    title: 'Waiting for you',
    count: (count: number) => `${count} waiting for you`,
    kinds: {
      approval: 'Approval',
      card: 'Blocked card',
      lost_turn: 'Interrupted turn',
      question: 'Question'
    },
    blocks: {
      chat: () => 'This chat waits for your answer',
      nothing: () => 'The chat went on with other work',
      queue: (held: number) => `This chat is stopped. Messages waiting behind it: ${held}`,
      task: (held: number) => `The card is stopped. Cards waiting behind it: ${held}`,
      turn: () => 'The running turn waits for your answer'
    },
    choices: {
      once: 'Allow once',
      session: 'Allow for this chat',
      deny: 'Deny',
      discard: 'Let go of it'
    },
    untitled: 'Untitled chat',
    answerLabel: 'Your answer',
    openChat: 'Open chat',
    dismiss: 'Drop question',
    alreadyAnswered: (answer: string) => `Already answered: ${answer}`,
    inChat: 'You have written in this chat since, so the question is closed. Answer there if it still matters.',
    seeChat: 'This request has details that do not fit here. Open the chat to allow it.',
    gone: 'This no longer waits for you: it was answered, it expired or its chat is gone.',
    answerFailed: 'Could not send the answer'
  }
}
