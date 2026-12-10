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
 * some other turn, so the cancel is dropped instead.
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

      // A fresh chat only gets its id once the turn is accepted.
      if (accepted && liveTurnChatRef.current === turn) {
        turn.sessionId = sessionIdRef.current
      }

      return accepted
    },
    [onSubmit, sessionIdRef]
  )

  const interruptFromVoice = useCallback(() => {
    const turn = liveTurnChatRef.current

    return turn && turn.sessionId !== sessionIdRef.current ? undefined : haltRun()
  }, [haltRun, sessionIdRef])

  return { interruptFromVoice, submitFromVoice }
}
