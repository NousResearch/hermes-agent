import type { SessionMessage } from '@/types/hermes'

import type { ChatMessagePart } from './types'

/** Decode `display_metadata` (object or legacy JSON string) into a plain record, or null. */
export function parseDisplayMetadata(metadata: SessionMessage['display_metadata']): null | Record<string, unknown> {
  let parsed: unknown = metadata

  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed)
    } catch {
      return null
    }
  }

  return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null
}

/** The text of a value that should have been a string: a string as it is, null/undefined as '',
 *  a list as its items joined, an object as its nested text or else its JSON. */
export function textFromUnknown(value: unknown, depth = 0): string {
  if (typeof value === 'string') {
    return value
  }

  if (value === null || value === undefined) {
    return ''
  }

  if (depth > 2) {
    return ''
  }

  if (Array.isArray(value)) {
    return value.map(item => textFromUnknown(item, depth + 1)).join('')
  }

  if (typeof value === 'object') {
    const row = value as Record<string, unknown>
    const textValue = row.text ?? row.output_text ?? row.content ?? row.message
    const nestedText = textFromUnknown(textValue, depth + 1)

    if (nestedText) {
      return nestedText
    }

    try {
      return JSON.stringify(value)
    } catch {
      return ''
    }
  }

  return String(value)
}

/**
 * Parts whose text and reasoning `text` are all strings. `text` is typed string, but a stale or
 * corrupt payload can carry anything, and every reader calls string methods on it. Applied once
 * where parts enter the chat (stored rows, the cached transcript, a reply being settled), so the
 * rows in the store are text and nothing downstream converts them again. Well-formed parts keep
 * their array, and a well-formed part beside a malformed one keeps its object.
 */
export function withStringText(parts: ChatMessagePart[]): ChatMessagePart[] {
  const textOf = (part: ChatMessagePart): unknown =>
    part.type === 'text' || part.type === 'reasoning' ? part.text : ''

  return parts.every(part => typeof textOf(part) === 'string')
    ? parts
    : parts.map(part =>
        typeof textOf(part) === 'string' ? part : ({ ...part, text: textFromUnknown(textOf(part)) } as ChatMessagePart)
      )
}
