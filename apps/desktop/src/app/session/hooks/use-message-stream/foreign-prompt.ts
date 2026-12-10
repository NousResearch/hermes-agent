import { type ChatMessage, type GatewayEventPayload, textPart } from '@/lib/chat-messages'

/** Draw the prompt a messaging platform's turn names on `message.start` when no prompt row leads the turn. */
export function withForeignPrompt(
  messages: ChatMessage[],
  start: GatewayEventPayload | undefined,
  timestamp: number
): ChatMessage[] {
  const prompt = typeof start?.prompt === 'string' ? start.prompt : ''

  if (!prompt.trim() || messages.findLast(message => !message.hidden)?.role === 'user') {
    return messages
  }

  const turn = start?.turn_id || String(timestamp)

  return [...messages, { id: `user-turn-${turn}`, role: 'user', parts: [textPart(prompt)], timestamp }]
}
