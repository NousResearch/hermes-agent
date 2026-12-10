import { type MutableRefObject, useCallback, useRef } from 'react'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'

interface VoiceLiveChatGuardOptions<R> {
  haltRun: () => R
  onSubmit: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  sessionIdRef: MutableRefObject<string | null | undefined>
}

/**
 * A live-voice delegation's Stop must reach only the chat its turn was
 * submitted in: if the user has since switched chats, `haltRun` would stop
 * some other turn, so the cancel is dropped instead. A turn accepted after the
 * user left its chat is reported as not accepted: the composer now shows
 * another chat, whose replies must never answer this call.
 */
export function useVoiceLiveChatGuard<R>({ haltRun, onSubmit, sessionIdRef }: VoiceLiveChatGuardOptions<R>) {
  const liveTurnChatRef = useRef<{ sessionId: string | null | undefined } | null>(null)

  const submitFromVoice = useCallback(
    async (value: string, options?: SubmitTextOptions) => {
      if (options?.surface !== 'voice-live') {
        liveTurnChatRef.current = null

        return onSubmit(value, options)
      }

      const turn = { sessionId: sessionIdRef.current }
      liveTurnChatRef.current = turn
      const accepted = await onSubmit(value, options)

      if (!accepted || liveTurnChatRef.current !== turn) {
        return accepted
      }

      // Only a fresh chat gets its id on acceptance; a chat that already had
      // one and is no longer the composer's chat is stale.
      if (turn.sessionId == null) {
        turn.sessionId = sessionIdRef.current

        return true
      }

      return sessionIdRef.current === turn.sessionId
    },
    [onSubmit, sessionIdRef]
  )

  const interruptFromVoice = useCallback(() => {
    const turn = liveTurnChatRef.current

    return turn && turn.sessionId !== sessionIdRef.current ? undefined : haltRun()
  }, [haltRun, sessionIdRef])

  return { interruptFromVoice, submitFromVoice }
}
