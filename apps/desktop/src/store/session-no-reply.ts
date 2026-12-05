import { chatMessageText } from '@/lib/chat-messages/parts'
import type { ChatMessage } from '@/lib/chat-messages/types'
import type { ErrorSurface } from '@/lib/error-surface'

// Raised only after the backend confirmed the turn is over and no reply reached
// this window, so Retry cannot run the prompt twice.
const NO_REPLY_SURFACE: ErrorSurface = { code: 'no_reply', layer: 'runtime', retryable: true }
const NO_REPLY_ERROR = 'Hermes ended this turn without a reply.'

/** A bubble this window stamped as the turn's missing reply. The notice is a
 *  placeholder, never history: a real reply, live or hydrated, replaces it. */
export function isNoReplyNotice(message: ChatMessage): boolean {
  return message.errorSurface?.code === 'no_reply' || message.error === NO_REPLY_ERROR
}

/** The same bubble with the no-reply notice taken back off it. */
export function withoutNoReplyNotice(message: ChatMessage): ChatMessage {
  if (!isNoReplyNotice(message)) {
    return message
  }

  const { error: _error, errorSurface: _errorSurface, ...rest } = message

  return rest
}

export function turnHasReply(messages: ChatMessage[]): boolean {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]

    if (message.hidden) {
      continue
    }

    if (message.role === 'user') {
      return false
    }

    if (message.role === 'assistant' && (message.error || chatMessageText(message).trim())) {
      return true
    }
  }

  return false
}

export function withNoReplyNotice(messages: ChatMessage[]): ChatMessage[] {
  const last = messages.findLast(message => !message.hidden)

  // A turn that ran tools but never wrote text carries the notice on its own bubble.
  if (last?.role === 'assistant') {
    return messages.map(message =>
      message === last ? { ...message, error: NO_REPLY_ERROR, errorSurface: NO_REPLY_SURFACE } : message
    )
  }

  const occurredAt = Date.now() / 1000

  return [
    ...messages,
    {
      completedAt: occurredAt,
      error: NO_REPLY_ERROR,
      errorSurface: NO_REPLY_SURFACE,
      id: `assistant-no-reply-${Date.now()}`,
      parts: [],
      pending: false,
      role: 'assistant',
      timestamp: occurredAt
    }
  ]
}
