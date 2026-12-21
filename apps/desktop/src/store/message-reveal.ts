/**
 * Reveal one message in a chat: the Inbox asks for (session, message row), the
 * thread that shows that session scrolls to it and highlights it briefly
 * (`components/assistant-ui/thread/use-message-reveal.ts`). A request with no
 * row (the message is gone: deleted, or compressed away) opens the chat at its
 * newest message with one line saying so. Consumed once.
 */
import { atom } from 'nanostores'

export interface MessageRevealRequest {
  /** The chat's stored session id (its live tip). */
  sessionId: string
  /** The message's row id there; null when it is gone. */
  rowId: null | number
  token: number
}

let token = 0

export const $messageReveal = atom<MessageRevealRequest | null>(null)

export function requestMessageReveal(sessionId: string, rowId: null | number): void {
  token += 1
  $messageReveal.set({ rowId, sessionId, token })
}

/** Take the request for `sessionId` (null when there is none for it). */
export function takeMessageReveal(sessionId: null | string): MessageRevealRequest | null {
  const request = $messageReveal.get()

  if (!request || !sessionId || request.sessionId !== sessionId) {
    return null
  }

  $messageReveal.set(null)

  return request
}
