import { textPart } from '@/lib/chat-messages'

import type { ClientSessionState } from '../../../types'

/** Submits the first prompt into a just-created session; null means not accepted. */
export type NewSessionSubmit = (created: {
  runtimeSessionId: string
  storedSessionId: string
}) => Promise<null | { runtimeSessionId: string }>

interface FirstPromptOptions {
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  runtimeSessionId: string
  storedSessionId: string
  /** A caller with attachments hands the first prompt to the full submit
   *  pipeline, which stages the files on this session, seeds the bubble and
   *  submits. It targets the created ids explicitly, so the send stays
   *  route-neutral until the caller navigates. */
  submit?: NewSessionSubmit
  text: string
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
}

/**
 * Send the first prompt of a session `submitTextToNewSession` just created
 * (Quick Entry's new-session target). Resolves the runtime id that accepted
 * it; throws when the prompt was refused, leaving no turn behind.
 */
export async function submitNewSessionFirstPrompt({
  requestGateway,
  runtimeSessionId,
  storedSessionId,
  submit,
  text,
  updateSessionState
}: FirstPromptOptions): Promise<string> {
  if (submit) {
    const accepted = await submit({ runtimeSessionId, storedSessionId })

    if (!accepted) {
      throw new Error('The prompt was not accepted.')
    }

    return accepted.runtimeSessionId
  }

  // The route's warm resume paints this cached state as-is, so the first
  // user message has to be in it, as a composer send seeds it.
  const firstMessageId = `user-${runtimeSessionId}`
  updateSessionState(
    runtimeSessionId,
    state => ({
      ...state,
      messages: [
        ...state.messages,
        {
          id: firstMessageId,
          role: 'user',
          parts: [textPart(text.trim())],
          timestamp: Date.now() / 1000
        }
      ],
      awaitingResponse: true,
      busy: true,
      turnStartedAt: state.turnStartedAt ?? Date.now()
    }),
    storedSessionId
  )

  // Submit the exact runtime id returned by session.create so this
  // atomic path cannot fall back to a route token (#85590).
  try {
    await requestGateway('prompt.submit', { session_id: runtimeSessionId, text })
  } catch (error) {
    // A refused prompt leaves no turn behind, so its bubble and spinner go too.
    updateSessionState(
      runtimeSessionId,
      state => ({
        ...state,
        messages: state.messages.filter(message => message.id !== firstMessageId),
        awaitingResponse: false,
        busy: false,
        turnStartedAt: null
      }),
      storedSessionId
    )

    throw error
  }

  return runtimeSessionId
}
