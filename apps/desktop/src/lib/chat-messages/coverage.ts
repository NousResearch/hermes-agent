import { normalizeWs as normalizedText } from './parts'
import type { ChatMessage, ChatMessagePart } from './types'

function sameOccurrencePart(stored: ChatMessagePart, local: ChatMessagePart): boolean {
  if (stored.type === 'tool-call' && local.type === 'tool-call') {
    return Boolean(stored.toolCallId) && stored.toolCallId === local.toolCallId
  }

  if ((stored.type === 'text' || stored.type === 'reasoning') && local.type === stored.type) {
    return normalizedText(stored.text) === normalizedText(local.text)
  }

  return false
}

/** Subtract an ordered, tool-anchored prefix within an already matched user
 * interval. Hydration can fold several live bubbles into one durable row;
 * bubble ordinals and equal text alone cannot establish that coverage. */
export function withoutCoveredAssistantPrefix(stored: ChatMessage[], local: ChatMessage[]): ChatMessage[] {
  const parts = stored.flatMap(message => (message.role === 'assistant' ? message.parts : []))
  let cursor = 0
  let anchored = false
  let stopped = false
  const remaining: ChatMessage[] = []

  for (const message of local) {
    if (stopped || message.role !== 'assistant' || message.error) {
      stopped = true
      remaining.push(message)

      continue
    }

    let consumed = 0

    for (const part of message.parts) {
      if (!parts[cursor] || !sameOccurrencePart(parts[cursor], part)) {
        break
      }

      anchored ||= part.type === 'tool-call'
      cursor += 1
      consumed += 1
    }

    if (consumed < message.parts.length) {
      stopped = true
      remaining.push(consumed ? { ...message, parts: message.parts.slice(consumed) } : message)
    }
  }

  // A coincidentally equal paragraph, without the same tool occurrence after
  // it, is insufficient evidence to remove anything.
  return anchored ? remaining : local
}

function sameToolCall(stored: ChatMessagePart, local: ChatMessagePart): boolean {
  return (
    stored.type === 'tool-call' &&
    local.type === 'tool-call' &&
    Boolean(stored.toolCallId) &&
    stored.toolCallId === local.toolCallId &&
    (!stored.toolName || !local.toolName || stored.toolName === local.toolName)
  )
}

function storedTailCoversPart(storedTail: ChatMessagePart[], part: ChatMessagePart): boolean {
  if (part.type === 'text') {
    const text = normalizedText(part.text)

    return (
      Boolean(text) &&
      storedTail.some(candidate => candidate.type === 'text' && normalizedText(candidate.text).startsWith(text))
    )
  }

  if (part.type === 'reasoning') {
    const text = normalizedText(part.text)

    return (
      Boolean(text) &&
      storedTail.some(candidate => candidate.type === 'reasoning' && normalizedText(candidate.text) === text)
    )
  }

  return false
}

function trimLeadingCoveredNonToolParts(messages: ChatMessage[], storedTail: ChatMessagePart[]): ChatMessage[] {
  const remaining: ChatMessage[] = []
  let stopped = false

  for (const message of messages) {
    if (stopped || message.role !== 'assistant' || message.error) {
      stopped = true
      remaining.push(message)

      continue
    }

    let consumed = 0

    for (const part of message.parts) {
      if (!storedTailCoversPart(storedTail, part)) {
        break
      }

      consumed += 1
    }

    if (consumed < message.parts.length) {
      stopped = true
      remaining.push(consumed ? { ...message, parts: message.parts.slice(consumed) } : message)
    }
  }

  return remaining
}

export function withoutPageTruncatedCoveredPrefix(stored: ChatMessage[], local: ChatMessage[]): ChatMessage[] | null {
  const storedParts = stored.flatMap(message => (message.role === 'assistant' ? message.parts : []))
  const storedTools = new Map<string, { index: number; part: ChatMessagePart }>()

  storedParts.forEach((part, index) => {
    if (part.type === 'tool-call' && part.toolCallId) {
      storedTools.set(part.toolCallId, { index, part })
    }
  })

  if (storedTools.size === 0) {
    return null
  }

  let match: { messageIndex: number; partIndex: number; storedIndex: number } | null = null

  local.forEach((message, messageIndex) => {
    if (message.role !== 'assistant' || message.error) {
      return
    }

    message.parts.forEach((part, partIndex) => {
      if (part.type !== 'tool-call' || !part.toolCallId) {
        return
      }

      const candidate = storedTools.get(part.toolCallId)

      if (candidate && sameToolCall(candidate.part, part)) {
        match = { messageIndex, partIndex, storedIndex: candidate.index }
      }
    })
  })

  if (!match) {
    return null
  }

  const { messageIndex, partIndex, storedIndex } = match as {
    messageIndex: number
    partIndex: number
    storedIndex: number
  }
  const matchedMessage = local[messageIndex]
  const trailingParts = matchedMessage.parts.slice(partIndex + 1)
  const remainder = [
    ...(trailingParts.length ? [{ ...matchedMessage, parts: trailingParts }] : []),
    ...local.slice(messageIndex + 1)
  ]

  return trimLeadingCoveredNonToolParts(remainder, storedParts.slice(storedIndex + 1))
}
