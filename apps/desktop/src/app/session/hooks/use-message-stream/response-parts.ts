import { type ChatMessage, type ChatMessagePart, mergeFinalAssistantText } from '@/lib/chat-messages'

/** One live bubble may hold several model responses when an equal interim
 * callback is suppressed. The last tool round, not the bubble, bounds the
 * response that an interim/final frame is allowed to replace. */
export function currentResponseParts(parts: ChatMessagePart[]): ChatMessagePart[] {
  return parts.slice(parts.findLastIndex(part => part.type === 'tool-call') + 1)
}

export function mergeCurrentResponseText(parts: ChatMessagePart[], text: string, timestamp: number): ChatMessagePart[] {
  const boundary = parts.findLastIndex(part => part.type === 'tool-call') + 1

  return [...parts.slice(0, boundary), ...mergeFinalAssistantText(parts.slice(boundary), text, timestamp)]
}

/** A failed round drops only its own text: prose before the last tool call is
 * an earlier, already-stored response. */
export function stripCurrentResponseText(parts: ChatMessagePart[]): ChatMessagePart[] {
  const boundary = parts.findLastIndex(part => part.type === 'tool-call') + 1

  return [...parts.slice(0, boundary), ...parts.slice(boundary).filter(part => part.type !== 'text')]
}

/** A rewritten final (response_previewed / response_transformed) whose
 * receipt names a stored row settles onto the display-only interim that row
 * streamed as (#124128). Without a rewrite flag the interim is its own row. */
export function settlesPersistedRow(message: ChatMessage, finalRowId: unknown, rewrittenFinal: boolean): boolean {
  return (
    rewrittenFinal &&
    message.interim === true &&
    message.rowId === undefined &&
    typeof finalRowId === 'number' &&
    Number.isSafeInteger(finalRowId) &&
    finalRowId > 0
  )
}
