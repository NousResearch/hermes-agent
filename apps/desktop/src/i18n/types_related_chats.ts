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
}
