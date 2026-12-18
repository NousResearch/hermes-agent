import type { RelatedChatsCopy } from './types_related_chats'

export const enRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Related chats · ${goalTitle} (${count})`,
  thisChat: 'This chat',
  untitled: 'Untitled chat',
  unavailable: 'Unavailable',
  unavailableHint: 'This chat was removed. The link is kept, but no other chat is opened in its place.',
  open: title => `Open ${title}`,
  loadFailed: "Couldn't load related chats",
  briefings: {
    label: (goalTitle, count) => `Briefings · ${goalTitle} (${count})`,
    resume: report => `Resume ${report}`,
    openNext: 'Open next briefing',
    open: report => `Open ${report}`,
    read: 'Read',
    unread: 'Not read yet',
    unavailable: 'Unavailable',
    openFailed: "Couldn't open the briefing",
    confirmFailed: "Shown, but couldn't record it as read.",
    notMarked: reason => `${reason} Nothing was marked as read.`,
    fellThrough: goalTitle => `The briefing you asked for is gone, so the next one for ${goalTitle} opened.`,
    viewerHint: goalTitle => `Briefing for ${goalTitle}`
  }
}
