/** Composer status stack: other chats linked to the same tracked goal (`hermes goals link`). */
export interface RelatedChatsCopy {
  /** Section header: the tracked goal's title and how many other chats it links. */
  label: (goalTitle: string, count: number) => string
  /** Marks the chat on screen in its own goal's list. */
  thisChat: string
  /** A linked chat whose stored row has no title yet. */
  untitled: string
  /** A link whose chat was removed; it is never swapped for another chat by title. */
  unavailable: string
  unavailableHint: string
  /** Row action label (screen readers / tooltip). */
  open: (chatTitle: string) => string
  /** The goals.related read failed. */
  loadFailed: string
  /** Priority section header: the goal the ranked siblings belong to (or `priorityTopLevel`). */
  priorityLabel: (groupTitle: string) => string
  priorityTopLevel: string
  /** List label: how to move rows from the keyboard. */
  priorityHint: string
  /** Row label for screen readers: title, rank and group size. */
  priorityRow: (goalTitle: string, rank: number, count: number) => string
  /** The order was changed elsewhere; the new move was not saved and the list reloaded. */
  priorityReloaded: string
  /** Saving the new order failed; the list shows the stored order. */
  priorityFailed: string
}
