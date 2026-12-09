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

/** One speakable line of the transcript, already filtered and trimmed. */
interface TranscriptLine {
  label: string
  text: string
}

/** The messages worth quoting: visible, with a role label and non-empty text. */
function transcriptLines(messages: readonly ChatMessage[]): TranscriptLine[] {
  const lines: TranscriptLine[] = []

  for (const message of messages) {
    if (!message || message.hidden) {
      continue
    }

    const label = ROLE_LABEL[message.role]

    if (!label) {
      continue
    }

    const text = chatMessageText(message).trim()

    if (text) {
      lines.push({ label, text })
    }
  }

  return lines
}

/**
 * The transcript as `Role: text` blocks, newest-first budget, oldest dropped.
 * The newest message is always kept even when it alone exceeds the character
 * budget: a context window that drops the thing being asked about is worse than
 * one that is a message too long. The cut is announced with the number of
 * messages actually left out.
 */
export function sideChatTranscript(messages: readonly ChatMessage[]): string {
  const lines = transcriptLines(messages)
  let first = lines.length
  let used = 0

  while (first > 0) {
    const line = lines[first - 1]
    const cost = line.label.length + line.text.length + 2
    const kept = lines.length - first + 1

    if (kept > SIDE_CHAT_MESSAGE_LIMIT || (used > 0 && used + cost > SIDE_CHAT_CHAR_LIMIT)) {
      break
    }

    used += cost
    first -= 1
  }

  if (first === lines.length) {
    return ''
  }

  const body = lines
    .slice(first)
    .map(line => `${line.label}: ${line.text}`)
    .join('\n\n')
  const omitted = first

  return omitted > 0 ? `(${omitted} earlier message${omitted === 1 ? '' : 's'} omitted)\n\n${body}` : body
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
