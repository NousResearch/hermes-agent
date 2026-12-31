import { $sessionStates } from '@/store/session-states'

const REFUSED = 'cron_session_read_only'

/** The card a scheduled job's chat ends a turn with when it will not run a message (error-surface.ts). */
export function refusalCard(runtimeId: null | string | undefined): string | undefined {
  const last = runtimeId ? $sessionStates.get()[runtimeId]?.messages.at(-1) : undefined

  return last?.errorSurface?.code === REFUSED ? last.id : undefined
}

/** Whether a scheduled job's chat ran the message just sent to it. The send itself is accepted either
 *  way: the refusal arrives as that turn's result. `before` is the card an earlier message left. */
export function jobChatRan(runtimeId: string, before: string | undefined): Promise<boolean> {
  return new Promise(resolve => {
    let stop = () => {}
    let done = false

    const look = () => {
      const state = $sessionStates.get()[runtimeId]
      const card = refusalCard(runtimeId)
      const refused = card !== undefined && card !== before

      if (!done && (refused || !state || !state.busy || state.sawAssistantPayload)) {
        done = true
        resolve(!refused)
        stop()
      }
    }

    stop = $sessionStates.listen(look)
    look()

    if (done) {
      stop()
    }
  })
}
