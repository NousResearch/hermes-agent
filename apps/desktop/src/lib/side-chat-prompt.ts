import type { ChatMessage } from '@/lib/chat-messages'
import { chatMessageText } from '@/lib/chat-messages'

/**
 * SIDE CHAT — one-way context handoff.
 *
 * A side chat is its own session: it can see the main conversation, the main
 * conversation never sees it. The handoff is a SNAPSHOT taken when the side
 * chat starts (later main turns are not mirrored — a thread that keeps growing
 * under the model's feet would quietly invalidate its own answers).
 *
 * The snapshot is bounded on both axes because it rides the first user message
 * of a real session: a long transcript would cost a full turn of context and
 * bury the question. Newest messages win; the cut is announced so the model
 * knows it is reading a window, not the whole conversation.
 */
export const SIDE_CHAT_MESSAGE_LIMIT = 24
export const SIDE_CHAT_CHAR_LIMIT = 12_000

const ROLE_LABEL: Partial<Record<ChatMessage['role'], string>> = {
  assistant: 'Assistant',
  system: 'System',
  user: 'User'
}

/** The transcript as `Role: text` blocks, newest-first budget, oldest dropped. */
export function sideChatTranscript(messages: readonly ChatMessage[]): string {
  const lines: string[] = []
  let used = 0
  let dropped = 0

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]

    if (!message || message.hidden) {
      continue
    }

    const label = ROLE_LABEL[message.role]

    if (!label) {
      continue
    }

    const text = chatMessageText(message).trim()

    if (!text) {
      continue
    }

    const line = `${label}: ${text}`

    if (lines.length > 0 && used + line.length > SIDE_CHAT_CHAR_LIMIT) {
      dropped = index + 1

      break
    }

    lines.push(line)
    used += line.length + 1

    if (lines.length >= SIDE_CHAT_MESSAGE_LIMIT) {
      dropped = index

      break
    }
  }

  if (lines.length === 0) {
    return ''
  }

  const body = lines.reverse().join('\n\n')

  return dropped > 0 ? `(${dropped} earlier message${dropped === 1 ? '' : 's'} omitted)\n\n${body}` : body
}

/**
 * The prompt that starts a side chat. Without a transcript (empty conversation,
 * or the user turned sharing off) it is just the question — the side chat then
 * behaves like any other new chat.
 */
export function buildSideChatPrompt(question: string, messages: readonly ChatMessage[] = []): string {
  const trimmed = question.trim()
  const transcript = sideChatTranscript(messages)

  if (!transcript) {
    return trimmed
  }

  return [
    'You are answering in a side chat beside the main conversation. The transcript below is',
    'the main conversation so far — read it as context, but do not reply to it. The main',
    'conversation cannot see this thread, so answer here and for me only.',
    '',
    '<main-conversation>',
    transcript,
    '</main-conversation>',
    '',
    trimmed
  ].join('\n')
}
