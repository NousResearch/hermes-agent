import type { ChatMessage } from '@/lib/chat-messages'
import { setMessages } from '@/store/session'

// A reaction replaces a message to trigger rendering, but doesn't edit its
// text. Identify only that exact publication: a new wrapper or shared parts
// alone can't rule out an in-place edit. Deferred notifications revalidate.
let active: { before: ChatMessage[]; after: ChatMessage[] } | undefined

export function isReactionWrite(next: readonly ChatMessage[], previous?: readonly ChatMessage[]): boolean {
  return active?.after === next && active.before === previous
}

export function updateMessageReactions(update: (messages: ChatMessage[]) => ChatMessage[]) {
  const outer = active
  try {
    setMessages(before => {
      const after = update(before)
      active = { before, after }
      return after
    })
  } finally {
    active = outer
  }
}
