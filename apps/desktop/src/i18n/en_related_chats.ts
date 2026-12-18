import type { RelatedChatsCopy } from './types_related_chats'

export const enRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Related chats · ${goalTitle} (${count})`,
  thisChat: 'This chat',
  untitled: 'Untitled chat',
  unavailable: 'Unavailable',
  unavailableHint: 'This chat was removed. The link is kept, but no other chat is opened in its place.',
  open: title => `Open ${title}`,
  loadFailed: "Couldn't load related chats",
  priorityLabel: groupTitle => `Priority · ${groupTitle}`,
  priorityTopLevel: 'Top-level goals',
  priorityHint: 'Drag, or press Alt+Up / Alt+Down, to rank goals',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}, ${rank} of ${count}`,
  priorityReloaded: 'The order changed elsewhere, so it was reloaded. Try the move again.',
  priorityFailed: "Couldn't save the new order; showing the saved one."
}
