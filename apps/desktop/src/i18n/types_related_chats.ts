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
  /** Briefings (reports linked to the goal) and resuming the last one read. */
  briefings: GoalBriefingsCopy
}

export interface GoalBriefingsCopy {
  /** Section header: the goal's title and how many reports it links. */
  label: (goalTitle: string, count: number) => string
  /** Reopen the report last read for this goal (the next readable one if it is gone). */
  resume: (reportLabel: string) => string
  /** No report read yet: open the next one in order. */
  openNext: string
  open: (reportLabel: string) => string
  read: string
  unread: string
  unavailable: string
  openFailed: string
  /** The briefing was shown but recording it as read failed; it stays unread. */
  confirmFailed: string
  /** An open failed; the reason, and that nothing was marked as read. */
  notMarked: (reason: string) => string
  /** The requested report was missing, so the next readable one opened. */
  fellThrough: (goalTitle: string) => string
  viewerHint: (goalTitle: string) => string
}
