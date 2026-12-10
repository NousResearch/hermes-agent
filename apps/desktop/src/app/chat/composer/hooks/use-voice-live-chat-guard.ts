import { type MutableRefObject, useCallback, useRef } from 'react'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'

interface VoiceLiveChatGuardOptions<R> {
  haltRun: () => R
  onSubmit: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  sessionIdRef: MutableRefObject<string | null | undefined>
}

interface LiveTurnChat {
  /** Every id the turn is known by: the chat it started in plus the identity the gateway admitted it into. */
  ids: Set<string>
  startedUnallocated: boolean
  stale: boolean
}

/**
 * A live-voice delegation's Stop must reach only the chat its turn was
 * submitted in: if the user has since switched chats, `haltRun` would stop
 * some other turn, so the cancel is dropped instead. Ownership is bound to the
 * identity the gateway reports having admitted the prompt into
 * (`onAccepted`), never to whichever chat the composer happens to show after
 * the await: a turn accepted while the composer shows any other chat is
 * reported as not accepted, so that chat's replies never answer this call.
 */
export function useVoiceLiveChatGuard<R>({ haltRun, onSubmit, sessionIdRef }: VoiceLiveChatGuardOptions<R>) {
  const liveTurnChatRef = useRef<LiveTurnChat | null>(null)

  const submitFromVoice = useCallback(
    async (value: string, options?: SubmitTextOptions) => {
      if (options?.surface !== 'voice-live') {
        liveTurnChatRef.current = null

        return onSubmit(value, options)
      }

      const started = sessionIdRef.current
      const turn: LiveTurnChat = { ids: new Set(started ? [started] : []), stale: false, startedUnallocated: !started }
      liveTurnChatRef.current = turn

      const accepted = await onSubmit(value, {
        ...options,
        onAccepted: identity => {
          turn.ids.add(identity.runtimeSessionId)

          if (identity.storedSessionId) {
            turn.ids.add(identity.storedSessionId)
          }

          options.onAccepted?.(identity)
        }
      })

      if (!accepted || liveTurnChatRef.current !== turn) {
        return accepted
      }

      const current = sessionIdRef.current

      // A fresh chat's id may not have rendered yet; any other chat is stale.
      const inChat = current ? turn.ids.has(current) : turn.startedUnallocated

      turn.stale = !inChat

      return inChat
    },
    [onSubmit, sessionIdRef]
  )

  const interruptFromVoice = useCallback(() => {
    const turn = liveTurnChatRef.current
    const current = sessionIdRef.current

    if (turn && (turn.stale || (current ? !turn.ids.has(current) : !turn.startedUnallocated))) {
      return undefined
    }

    return haltRun()
  }, [haltRun, sessionIdRef])

  return { interruptFromVoice, submitFromVoice }
}
