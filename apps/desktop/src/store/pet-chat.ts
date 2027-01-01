import { atom } from 'nanostores'

/**
 * Per-session companion chat history for the pet chatbox (G1).
 *
 * In-memory by design: threads survive session switches within the app run;
 * durable persistence lands with the Conversations page in G3. The isolation
 * contract is the feature — a session's thread never sees another session's
 * messages, and the chatbox always shows the FOCUSED session's thread.
 *
 * Writes: the chatbox appends the user message at send time; the gateway-event
 * handler appends the pet answer when a noted `btw.complete` lands (the same
 * consumption that echoes the answer into the speech bubble).
 */

export interface PetChatMessage {
  id: string
  role: 'user' | 'pet'
  text: string
  at: number
  /** The btw task id, on pet answers — links the thread row to its question. */
  taskId?: string
}

/** Bounded per session: a chatbox thread is a log, not an archive; oldest evicted. */
export const PET_CHAT_MAX_PER_SESSION = 200

export const $petChatBySession = atom<Record<string, PetChatMessage[]>>({})

/**
 * The session the companion panel is showing — overlay-window mirror of the
 * pushed `chatSessionId` (the main renderer derives it from the focused chat;
 * this atom exists so the puppet panel can read "its" thread).
 */
export const $petChatFocus = atom('')

let seq = 0

export function appendPetChat(sessionId: string, msg: Omit<PetChatMessage, 'id' | 'at'>): void {
  const key = sessionId.trim()

  if (!key || !msg.text?.trim()) {
    return
  }

  const current = $petChatBySession.get()
  const thread = [...(current[key] ?? []), { ...msg, id: `pc${++seq}`, at: Date.now() }]
  $petChatBySession.set({ ...current, [key]: thread.slice(-PET_CHAT_MAX_PER_SESSION) })
}

export function clearPetChat(sessionId: string): void {
  const key = sessionId.trim()
  const current = $petChatBySession.get()

  if (!(key in current)) {
    return
  }

  const next = { ...current }
  delete next[key]
  $petChatBySession.set(next)
}

/**
 * Overlay window: adopt the focused session's thread verbatim from a state
 * push. The main renderer owns writes; the puppet only mirrors.
 */
export function mirrorPetChatThread(sessionId: string, messages: PetChatMessage[]): void {
  $petChatFocus.set(sessionId)
  $petChatBySession.set({ ...$petChatBySession.get(), [sessionId]: messages })
}

/** Test seam: drop every thread. */
export function resetPetChat(): void {
  $petChatFocus.set('')
  $petChatBySession.set({})
}