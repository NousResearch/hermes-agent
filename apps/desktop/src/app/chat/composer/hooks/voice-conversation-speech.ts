import type { RefObject } from 'react'

import type { SpeechStreamSession } from '@/lib/voice-playback'

export interface PendingVoiceResponse {
  id: string
  pending: boolean
  text: string
}

/**
 * The reply a speech session is bound to, as it reads now; null once it is gone (consumed).
 * The post-turn hydrate re-keys a live row (`assistant-stream-*`) under its durable id, and a
 * quick answer is often re-keyed before its speech fed a word (the acknowledgement still
 * playing). A reply that continues the text already fed is the same reply: matching on the id
 * alone read the re-key as "reply vanished" and closed the speech before it said anything.
 */
export function boundVoiceResponse(
  pendingResponse: () => PendingVoiceResponse | null,
  responseId: string,
  fedText: string
): PendingVoiceResponse | null {
  const response = pendingResponse()

  return response && (response.id === responseId || response.text.startsWith(fedText)) ? response : null
}

/** Push any new reply text into the live session; finish when complete. */
export function feedVoiceConversationSpeech(
  speechSession: RefObject<SpeechStreamSession | null>,
  activeResponseId: RefObject<string | null>,
  responseId: string,
  pendingResponse: () => PendingVoiceResponse | null,
  spokenSource: RefObject<string>,
  busy: RefObject<boolean>
) {
  const session = speechSession.current

  if (!session || activeResponseId.current !== responseId) {
    return
  }

  const response = boundVoiceResponse(pendingResponse, responseId, spokenSource.current)

  if (response) {
    // A long reply is cut where speech stops (lib/voice-reply-length.ts); text already fed stays fed.
    if (response.text.length > spokenSource.current.length) {
      session.append(response.text.slice(spokenSource.current.length))
      spokenSource.current = response.text
    }

    if (!response.pending) {
      // A sealed interim is a committed boundary even while its tool runs.
      // Keep the session open for the next bubble, but speak this tail now.
      if (busy.current) {
        session.flush?.()
      } else {
        session.finish()
      }
    }
  } else if (!busy.current) {
    // Reply consumed/vanished while we were speaking — close out the turn.
    session.finish()
  }
}
