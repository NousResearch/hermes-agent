import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'

/**
 * The transcript as read-aloud sees it: a mid-turn steer/redirect bubble is not a turn
 * boundary. It never gains a durable row while the turn runs, so as an owning user row it
 * would keep every later reply deferred (`turn:pending:<n>`) until the turn ended; without it
 * the reply stays in the original turn, whose owner is durable and whose text runs on.
 */
export function speechMessages(messages: ChatMessage[]): ChatMessage[] {
  // The hook runs on every snapshot, even with read-aloud off: pass anything else through untouched.
  if (!Array.isArray(messages)) {
    return messages
  }

  const copies = copiedReplyIndexes(messages)

  if (!copies.size && !messages.some((message, index) => message.correction || isRepeatedUserRow(messages, index))) {
    return messages
  }

  return messages.filter(
    (message, index) => !message.correction && !isRepeatedUserRow(messages, index) && !copies.has(index)
  )
}

/**
 * An assistant row whose timestamp AND text an earlier assistant row already carries is a copy the
 * session store wrote twice, not a second reply; read under a newer user row it would be spoken
 * again. A genuine repeat is written at a different time and is kept.
 */
function copiedReplyIndexes(messages: readonly ChatMessage[]): Set<number> {
  const seen = new Set<string>()
  const copies = new Set<number>()

  messages.forEach((message, index) => {
    if (message.role !== 'assistant' || typeof message.timestamp !== 'number') {
      return
    }

    const text = chatMessageText(message).trim()

    if (!text) {
      return
    }

    const key = `${message.timestamp}\u0000${text}`

    if (seen.has(key)) {
      copies.add(index)
    } else {
      seen.add(key)
    }
  })

  return copies
}

/**
 * A user row whose `messageUid` an earlier user row already carries is a copy, not a turn. The store
 * can hold a block of rows twice; as a turn boundary the copy would split one turn in two and its
 * reply would be read twice.
 */
function isRepeatedUserRow(messages: readonly ChatMessage[], index: number): boolean {
  const { messageUid, role } = messages[index]

  return (
    role === 'user' &&
    typeof messageUid === 'string' &&
    messages.slice(0, index).some(earlier => earlier.role === 'user' && earlier.messageUid === messageUid)
  )
}
