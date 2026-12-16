import type { SessionMessage } from '@/types/hermes'

import { toChatMessages } from './hydration'
import { chatMessageText } from './parts'

export interface PublicTurn {
  id: string
  role: 'assistant' | 'user'
  text: string
}

/** The user and assistant turns a stored transcript shows, as text: the same projection the chat
 *  renders (hidden/model-only rows skipped, `display_content` preferred, Responses replies read). */
export function publicTranscriptTurns(rows: SessionMessage[]): PublicTurn[] {
  return toChatMessages(rows).flatMap(message => {
    const text = chatMessageText(message).trim()

    return message.hidden || !text || (message.role !== 'user' && message.role !== 'assistant')
      ? []
      : [{ id: message.id, role: message.role, text }]
  })
}
